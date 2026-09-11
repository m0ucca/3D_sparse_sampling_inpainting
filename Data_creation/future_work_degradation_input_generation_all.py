


import microsim.schema as ms
from scipy.signal import fftconvolve
import psfmodels as psfm
import numpy as np
import h5py
import json
import argparse
from skimage.measure import block_reduce
import torch
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import torch.nn.functional as F
import SimpleITK as sitk
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
import pandas as pd
import xarray as xr
from microsim.schema.space import ShapeScaleSpace
from microsim.schema.dimensions import Axis
# ==========================================================
# FUNCTION: DEPTH-DEPENDENT OPTICAL BLUR
# ==========================================================

def apply_optical_blur(gt, psfs, depths):

    optical = np.zeros_like(gt)

    z_max = gt.shape[0]

    print("Starting depth-dependent convolution...")

    for z in range(z_max):

        # Find nearest PSF
        idx = np.argmin(np.abs(depths - z))

        psf_3d = psfs[idx]

        pz = psf_3d.shape[0]
        half_pz = pz // 2

        for dz_psf in range(pz):

            out_z = z + (dz_psf - half_pz)

            if 0 <= out_z < z_max:

                blur_contribution = fftconvolve(
                    gt[z],
                    psf_3d[dz_psf],
                    mode="same"
                )

                optical[out_z] += blur_contribution

        if (z + 1) % 10 == 0:
            print(f"  {z + 1}/{z_max}")

    print("Optical blur finished.")

    return optical




# ==========================================================
# FUNCTION: CAMERA
# ==========================================================



def apply_camera(sampled, photon_scale,camera):

    EXPOSURE_MS = 100


    measurement = camera.render(
        sampled * photon_scale,
        exposure_ms=EXPOSURE_MS,
        add_poisson=True
    )

    camera_output = np.asarray(measurement.squeeze())

    # Reverse camera math
    exposure_s = EXPOSURE_MS / 1000.0

    degraded = camera_output.astype(np.float32) - camera.offset
    degraded *= camera.adc_gain
    degraded /= (photon_scale * exposure_s)
    
    degraded = np.clip(degraded, 0, 1)

    return degraded

# ==========================================================
# PROCESS ONE CHANNEL
# ==========================================================

def simulate_channel(name, gt,camera,psfs,depths,voxel_z, voxel_xy):

    print("\n" + "=" * 60)
    print(f"SIMULATING CHANNEL: {name}")
    print("=" * 60)

    # ------------------------------------------------------
    # 1. Optical blur
    # ------------------------------------------------------

    optical = apply_optical_blur(
        gt,
        psfs,
        depths
    )
    truth_space = ShapeScaleSpace(
        shape=optical.shape,
        scale=(voxel_z, voxel_xy, voxel_xy)
    )

    optical_xr = xr.DataArray(
        optical[np.newaxis],
        dims=[Axis.C, Axis.Z, Axis.Y, Axis.X],
        coords={Axis.C: ["channel"]},
    )

    optical_xr.attrs["space"] = truth_space
    sampled = optical_xr
    # ------------------------------------------------------
    # 3. Camera noise
    # ------------------------------------------------------
    photon_scale=2000
    measurement = apply_camera(sampled,photon_scale,camera)
    degraded = np.asarray(
        measurement.squeeze()
    )


    return degraded

# ==========================================================
# Create INPUTS FUNCTIONS
# ==========================================================
def sparse_slices(volume, step=5):
    sparse = np.zeros_like(volume)
    sparse[::step] = volume[::step]
    return sparse
def downsample_volume(vol, mask, kernel=(4, 3, 4)):
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    weighted = vol_t * mask_t

    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    downsampled = weighted_avg / (mask_avg + 1e-6)
    
    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()
def interpolate_volume(vol):
    """
    Interpolates a 3D volume in Z-direction (vol.shape = [Z,Y,X])
    linearly between non-zero slices.
    """
    z, y, x = vol.shape
    interpolated = np.zeros_like(vol, dtype=np.float32)

    # Find non-zero slices
    non_zero_slices = np.where(vol.any(axis=(1,2)))[0]
    if len(non_zero_slices) == 0:
        return interpolated

    for idx in range(len(non_zero_slices)-1):
        z_start = non_zero_slices[idx]
        z_end = non_zero_slices[idx+1]

        slice_start = vol[z_start].astype(np.float32)
        slice_end = vol[z_end].astype(np.float32)

        n_interp = z_end - z_start
        # vectorized alpha
        alpha = np.linspace(0, 1, n_interp+1).reshape(-1, 1, 1)
        interpolated[z_start:z_end+1] = ((1 - alpha) * slice_start + alpha * slice_end).astype(np.float32)

    return interpolated
# =========================================================
# METRICS
# =========================================================

def psnr(gt,pred):

    mse=np.mean((gt-pred)**2)

    return 10*np.log10(
        gt.max()**2/(mse+1e-8)
    )


def ssim_3d(gt, pred):

    scores = []

    for z in range(gt.shape[0]):


        scores.append(
            ssim(
                gt[z],
                pred[z],
                data_range=1
            )
        )

    return float(np.mean(scores))


def hfen_3d(gt,pred,sigma=1.5):

    gt_log=gaussian_laplace(gt,sigma)
    pred_log=gaussian_laplace(pred,sigma)

    return np.linalg.norm(gt_log-pred_log)/(np.linalg.norm(gt_log)+1e-8)
# =========================================================
# SPLINE INTERPOLATION
# =========================================================

def bspline_reconstruct(volume, step=5):

    sparse = volume[::step]

    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [
        volume.shape[2],   # X
        volume.shape[1],   # Y
        volume.shape[0],   # Z
    ]

    reconstruction = sitk.Resample(
        sparse_img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        sparse_img.GetOrigin(),
        (1.0, 1.0, 1.0),
        sparse_img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    return np.clip(
        sitk.GetArrayFromImage(reconstruction),
        0,
        1
    )
# =====================================================
# PROCCESING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path,camera,psfs,depths,output_root,voxel_z, voxel_xy):

    # =====================================================
    # IDENTIFY VOLUME ID
    # =====================================================
    volume_id = volume_path.stem
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")
    print(f"Volume ID:{volume_id}")
    # =====================================================
    # PATH SETUP
    # =====================================================

    full_path = volume_path
    output_root = Path(output_root)

    output_degraded = output_root / "degraded"
    output_interpolated = output_root / "degraded_interpolated"
    output_downsampled = output_root / "downsampled"

    output_degraded.mkdir(parents=True, exist_ok=True)
    output_interpolated.mkdir(parents=True, exist_ok=True)
    output_downsampled.mkdir(parents=True, exist_ok=True)
    output_path_degraded = (
        output_degraded / f"{volume_id}_degraded.h5"
    )
    output_path_degraded_interpolated = (
        output_interpolated / f"{volume_id}_degraded_interpolated.h5"
    )
    output_path_degraded_sparse_downsampled = (
       output_downsampled /f"{volume_id}_degraded_sparse_downsampled.h5"
    )
    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================
    with h5py.File(full_path, "r") as f_gt:
        H = f_gt["H"][:].astype(np.float32)
        E = f_gt["E"][:].astype(np.float32)
    # ==========================================================
    # RUN H AND E
    # ==========================================================

    result_H = simulate_channel(
        "H",
        H,
        camera,
        psfs,
        depths,
        voxel_z, 
        voxel_xy
    )

    result_E = simulate_channel(
        "E",
        E,
        camera,
        psfs,
        depths,
        voxel_z, 
        voxel_xy
    )
    vol_h_sparse=sparse_slices(result_H,5)
    vol_e_sparse=sparse_slices(result_E,5)

    psnr_h_degraded = psnr(H, result_H)
    ssim_h_degraded = ssim_3d(H, result_H)
    hfen_h_degraded = hfen_3d(H, result_H)

    psnr_e_degraded = psnr(E, result_E)
    ssim_e_degraded = ssim_3d(E, result_E)
    hfen_e_degraded = hfen_3d(E, result_E)

    #BSPLINE
    pred_h = bspline_reconstruct(result_H,5)
    pred_e = bspline_reconstruct(result_E,5)
    psnr_h_bspline = psnr(H, pred_h)
    ssim_h_bspline = ssim_3d(H, pred_h)
    hfen_h_bspline = hfen_3d(H, pred_h)

    psnr_e_bspline = psnr(E, pred_e)
    ssim_e_bspline = ssim_3d(E, pred_e)
    hfen_e_bspline = hfen_3d(E, pred_e)

    mask_sparse =np.zeros(result_H.shape, dtype=np.float32)
    mask_sparse[::5, :, :] = 1
    result_H_sparse_downsampled, _ = downsample_volume(result_H, mask_sparse)
    result_E_sparse_downsampled, confidence_sparse = downsample_volume(result_E, mask_sparse)
    result_H_interpolated = interpolate_volume(vol_h_sparse)
    result_E_interpolated = interpolate_volume(vol_e_sparse)
    # ==========================================================
    # SAVE RESULTS
    # ==========================================================

    with h5py.File(output_path_degraded, "w") as f:

        f.create_dataset(
            "H",
            data=result_H,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3
        )
        f.create_dataset(
            "E",
            data=result_E,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3
        )
    with h5py.File(output_path_degraded_interpolated, "w") as f:

        f.create_dataset(
            "H",
            data=result_H_interpolated,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3
        )
        f.create_dataset(
            "E",
            data=result_E_interpolated,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3
        )
    with h5py.File(output_path_degraded_sparse_downsampled, "w") as f:

        f.create_dataset(
            "H",
            data=result_H_sparse_downsampled,
            compression="gzip",
            compression_opts=3
        )
        f.create_dataset(
            "E",
            data=result_E_sparse_downsampled,
            compression="gzip",
            compression_opts=3
        )
        f.create_dataset(
            "confidence",
            data=confidence_sparse,
            compression="gzip",
            compression_opts=3
        )   
    degraded_result = {
        "volume_id": volume_id,

        "psnr_h": psnr_h_degraded,
        "ssim_h": ssim_h_degraded,
        "hfen_h": hfen_h_degraded,

        "psnr_e": psnr_e_degraded,
        "ssim_e": ssim_e_degraded,
        "hfen_e": hfen_e_degraded,

        "psnr_mean": (psnr_h_degraded + psnr_e_degraded) / 2,
        "ssim_mean": (ssim_h_degraded + ssim_e_degraded) / 2,
        "hfen_mean": (hfen_h_degraded + hfen_e_degraded) / 2,
    }
    bspline_result = {
        "volume_id": volume_id,

        "psnr_h": psnr_h_bspline,
        "ssim_h": ssim_h_bspline,
        "hfen_h": hfen_h_bspline,

        "psnr_e": psnr_e_bspline,
        "ssim_e": ssim_e_bspline,
        "hfen_e": hfen_e_bspline,

        "psnr_mean": (psnr_h_bspline + psnr_e_bspline) / 2,
        "ssim_mean": (ssim_h_bspline + ssim_e_bspline) / 2,
        "hfen_mean": (hfen_h_bspline + hfen_e_bspline) / 2,
    }
    return degraded_result, bspline_result    
# =========================================================
# PSF
# =========================================================
def calculate_psf():
    voxel_xy = 0.896 # µm
    voxel_z  = 0.896 # µm
   # 1. PSF von PSFmodels
    import os

    psf_file = "../depth_dependent_psfs.npy"
    param_file = "../psf_params.json"
    dxy = voxel_xy
    dz = voxel_z
    nx = 60
    nz = 80

    if os.path.exists(psf_file) and os.path.exists(param_file):

        print("Loading existing PSFs...")
        
        psfs = np.load(psf_file, allow_pickle=True)

        with open(param_file, "r") as f:
            psf_params = json.load(f)

        depths = np.array(psf_params["depths"])
        return psfs,depths
    else:

        print("Calculating PSFs...")

        """
        nx (int):       XY size of output PSF in pixels, must be odd.
        dxy (float):    pixel size in sample space (microns) [default: 0.05]
        pz (float):     depth of point source relative to coverslip (in microns) [default: 0]
        ti0 (float):    working distance of the objective (microns) [default: 150.0]
        ni0 (float):    immersion medium refractive index, design value [default: 1.515]
        ni (float):     immersion medium refractive index, experimental value [default: 1.515]
        tg0 (float):    coverslip thickness, design value (microns) [default: 170.0]
        tg (float):     coverslip thickness, experimental value (microns) [default: 170.0]
        ng0 (float):    coverslip refractive index, design value [default: 1.515]
        ng (float):     coverslip refractive index, experimental value [default: 1.515]
        ns (float):     sample refractive index [default: 1.47]
        wvl (float):    emission wavelength (microns) [default: 0.6]
        NA (float):     numerical aperture [default: 1.4]
        """

        """Simlulate a total system psf with orthogonal illumination & detection.

        (e.g. SPIM)

        Parameters
        ----------
        nx : int, optional
            XY size of output PSF in pixels, must be odd. Defaults to 127.
        nz : int, optional
            Z size of output PSF in pixels, must be odd. Defaults to 127.
        dxy : float, optional
            XY Pixel size in sample space (microns). Defaults to 0.05.
        dz : float, optional
            Z step size of PSF in sample space. Defaults to 0.05
        pz : int, optional
            Depth of point source relative to coverslip in microns. Defaults to 0.
        z_offset : int, optional
            Defocus between the axial position of the excitation and the detection plane,
            with respect to the detection lens. Defaults to 0.
        x_offset : int, optional
            Mismatch between the focal point of the excitation beam and the point source,
            along the propogation direction of the excitation beam. Defaults to 0.
        ex_wvl : float, optional
            Emission wavelength in microns. Defaults to 0.488.
        em_wvl : float, optional
            Emission wavelength in microns. Defaults to 0.525.
        ex_params : dict, optional
            Microscope parameters dict for excitation. See optional keys below.
        em_params : dict, optional
            Microscope parameters dict for emission. See optional keys below.
        psf_func : str, optional
            The psf model to use.  Can be any of
            {'vectorial', 'scalar', or 'microscpsf'}.  Where 'microscpsf' uses the
            `gLXYZFocalScan` function from MicroscPSF-Py (if installed). Defaults to
            "vectorial".

        valid params (all floats unless stated, all distances in microns):
            NA:  Numerical Aperture. Defaults to 0.4 for excitation and 1.1 for emission
            ni0: Immersion medium RI design value. Defaults to 1.33 ni:  Immersion
            medium RI experimental value. Defaults to 1.33 ns:  Specimen refractive RI.
            Defaults to 1.33 tg:  Coverslip thickness experimental value. Defaults to 0
            (water immersion) tg0: Coverslip thickness design value. Defaults to 0
            (water immersion) ti0: Working distance (immersion medium thickness) design
            value.
                    Defaults to 150
            ng0: Coverslip RI design value. Defaults to 1.515 ng:  Coverslip RI
            experimental value. Defaults to 1.515

        Raises
        ------
            ImportError: If `psf_func` == 'microscpsf' and MicroscPSF-Py cannot be imported
            ValueError: If `psf_func` is not one of {'vectorial', 'scalar', or 'microscpsf'}

        Returns
        -------
            3-tuple of np.ndarrays:  ex_psf, em_psf, total_system_psf
        """
        water_lens = {
            'ni0': 1.56, # immersion medium RI design value
            'ni': 1.56,  # immersion medium RI experimental value
            'ns': 1.35,  # specimen refractive index
            'tg': 0, # microns, coverslip thickness
            'tg0': 0 # microns, coverslip thickness design value
        }
        ex_lens = {**water_lens, 'NA': 0.28}
        ex_wvl = 0.638 
        em_lens = {**water_lens, 'NA': 0.62}
        em_wvl = 0.721 

        # mismatch between the focal point of the excitation beam
        # and the point source, along the propogation direction
        # of the excitation beam
        x_offset = 0

        # mismatch between the axial position of the excitation
        # and the detection plane, with respect to the detection lens
        z_offset = 0

        # The psf model to use
        # can be any of {'vectorial', 'scalar', or 'microscpsf'}
        func = 'vectorial'

        # the main function
        depths = np.linspace(0, 1000, 150)


        # ----------------------------------------------------------
        # 1. DEFINE OVERSAMPLING PARAMETERS
        # ----------------------------------------------------------
        # The oversample factor defines how many fine sub-pixels 
        # make up one real physical pixel along one axis.
        # Must be an odd number to keep the PSF centered perfectly.
        oversample_factor = 7 

        # Calculate the fine resolution grid
        fine_dxy = voxel_xy / oversample_factor
        fine_dz  = voxel_z / oversample_factor

        # Scale up the grid dimensions correspondingly
        fine_nx = nx * oversample_factor
        fine_nz = nz * oversample_factor

        print(f"Original voxel size: Z={voxel_z:.3f}, XY={voxel_xy:.3f}")
        print(f"Fine grid voxel size: Z={fine_dz:.3f}, XY={fine_dxy:.3f}")

        # ----------------------------------------------------------
        # 2. GENERATE AND BIN PSFs
        # ----------------------------------------------------------
        psfs = []

        for depth in depths:
            
            # Step A: Compute the PSF on the highly resolved optical grid
            # This captures all fine diffraction rings without aliasing
            ex_psf, em_psf, fine_psf_depth = psfm.tot_psf(
                nx=fine_nx, 
                nz=fine_nz, 
                dxy=fine_dxy, 
                dz=fine_dz, 
                pz=depth * voxel_z,
                x_offset=x_offset, 
                z_offset=z_offset,
                ex_wvl=ex_wvl, 
                em_wvl=em_wvl,
                ex_params=ex_lens, 
                em_params=em_lens,
                psf_func=func
            )
            
            # Step B: Physical camera pixel integration (Binning)
            # We simulate the camera pixel area by summing up the fine sub-pixels
            # block_size represents the physical dimensions of one coarse camera pixel
            coarse_psf = block_reduce(
                fine_psf_depth, 
                block_size=(oversample_factor, oversample_factor, oversample_factor), 
                func=np.sum
            )
            
            # Step C: Normalize the PSF to ensure energy conservation
            # The sum of all values in the PSF must be 1 so it doesn't artificially 
            # brighten or darken the image during convolution.
            coarse_psf = coarse_psf / coarse_psf.sum()
            
            psfs.append(coarse_psf)

        # Save the final physically accurate PSFs
        np.save("depth_dependent_psfs.npy", psfs)
        print("Finished calculating and binning PSFs.")
        psf_params = {
            "dxy": dxy,
            "dz": dz,
            "voxel_xy": voxel_xy,
            "voxel_z": voxel_z,
            "NA_ex": ex_lens["NA"],
            "NA_em": em_lens["NA"],
            "ex_wvl": ex_wvl,
            "em_wvl": em_wvl,
            "depths": depths.tolist()
        }

        with open("psf_params.json", "w") as f:
            json.dump(psf_params, f, indent=4)
        return psfs,depths
# =========================================================
# WORKERS
# =========================================================
def worker(volume_list,
           psfs,
           depths,
           output_root,
           voxel_z, 
           voxel_xy):

    results_degraded = []
    results_bspline = []

 
    camera = ms.CameraCCD(
    read_noise=1.0,
    dark_current=0.01)

    for volume_path in tqdm(
            volume_list,
            total=len(volume_list),
            leave=True):
        
        degraded_result, bspline_result = process_volume(
            volume_path,
            camera,
            psfs,
            depths,
            output_root,
            voxel_z, 
            voxel_xy
        )

        results_degraded.append(degraded_result)
        results_bspline.append(bspline_result)

    return results_degraded, results_bspline
# =========================================================
# MAIN PIPELINE
# =========================================================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--volume_dir",
                        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full")
    parser.add_argument("--volume_dir_out",
                        default="/media/rishabh/Extreme SSD/Inference_experiments/only_degradation_inpainting")
    parser.add_argument("--workers", type=int, default=3 )
    

    args = parser.parse_args()

    volume_paths = sorted(
    Path(args.volume_dir).glob("*.h5"))
    #volume_paths = volume_paths[:4]

    print(f"Found {len(volume_paths)} volumes")
    voxel_xy = 0.896 # µm
    voxel_z  = 0.896     # µm
    # =====================================================
    # LOAD OR CALCULATE PSF
    # =====================================================
    psfs,depths = calculate_psf()
    # =====================================================
    # MAIN LOOP
    # =====================================================
    volume_splits = np.array_split(volume_paths, args.workers)
    results_degraded = []
    results_bspline = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:

        futures = [
            executor.submit(
                worker,
                split,
                psfs,
                depths,
                args.volume_dir_out,
                voxel_z, 
                voxel_xy
            )
            for split in volume_splits
        ]

        for future in futures:
            worker_degraded, worker_bspline = future.result()

            results_degraded.extend(worker_degraded)
            results_bspline.extend(worker_bspline)
    df_degraded = pd.DataFrame(results_degraded)
    df_bspline = pd.DataFrame(results_bspline)
    output_root = Path(args.volume_dir_out)
    output_root.mkdir(parents=True, exist_ok=True)
    df_degraded.to_parquet(
        output_root / "results_degraded.parquet",
        index=False
    )

    df_degraded.to_csv(
        output_root / "results_degraded.csv",
        index=False
    )
    df_bspline.to_parquet(
        output_root / "results_bspline.parquet",
        index=False
    )

    df_bspline.to_csv(
        output_root / "results_bspline.csv",
        index=False
    )
    print("Finished all volumes")

 

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()