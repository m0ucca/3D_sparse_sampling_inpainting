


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
from microsim.schema.space import ShapeScaleSpace, DownscaledSpace
from microsim.schema.dimensions import Axis

# ==========================================================
# FUNCTION: ANISOTROPIC SAMPLING
# ==========================================================

def apply_sampling(optical, voxel_z, voxel_xy):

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


    print("Applying sparse Z sampling: downscale=(4, 1, 1)")

    space = DownscaledSpace(
        reference=truth_space,
        downscale=(4, 1, 1)
    )

    sampled = space.rescale(optical_xr)

    sampled = sampled / 4
    return sampled



# ==========================================================
# PROCESS ONE CHANNEL
# ==========================================================

def simulate_channel(name, gt,voxel_z,voxel_xy):

    print("\n" + "=" * 60)
    print(f"SIMULATING CHANNEL: {name}")
    print("=" * 60)

    # ------------------------------------------------------
    # 2. Anisotropic sampling
    # ------------------------------------------------------

    sampled = apply_sampling(
        gt,
        voxel_z,
        voxel_xy,
    )
    sampled_np = sampled.squeeze().values


    return sampled_np

# ==========================================================
# Create INPUTS FUNCTIONS
# ==========================================================
def downsample_volume(vol, mask, kernel=(1, 3, 4)):
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    weighted = vol_t * mask_t

    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    downsampled = weighted_avg / (mask_avg + 1e-6)
    
    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()
def upscale_volume(vol, target_z):
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    
    target_shape = (target_z, vol.shape[1], vol.shape[2])
    
    upscaled = F.interpolate(
        vol_t, 
        size=target_shape, 
        mode='trilinear', 
        align_corners=False
    )
    return upscaled.squeeze().cpu().numpy()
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

def bspline_reconstruct(volume, target_shape):
    image = sitk.GetImageFromArray(volume)
    
    orig_size = image.GetSize()       # (X_size, Y_size, Z_size)
    orig_spacing = image.GetSpacing() # (X_spacing, Y_spacing, Z_spacing)
    
    target_size = (target_shape[2], target_shape[1], target_shape[0])
    
    new_spacing = [
        orig_spacing[0] * (orig_size[0] / target_size[0]),
        orig_spacing[1] * (orig_size[1] / target_size[1]),
        orig_spacing[2] * (orig_size[2] / target_size[2])
    ]
    
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    
    resampler.SetInterpolator(sitk.sitkBSpline)
    
    reconstruction = resampler.Execute(image)
    
    return np.clip(
        sitk.GetArrayFromImage(reconstruction),
        0,
        1
    ).astype(np.float32)
# =====================================================
# PROCCESING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path,output_root,voxel_z,voxel_xy):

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

    output_interpolated = output_root / "upsampled"
    output_downsampled = output_root / "downsampled"

    output_interpolated.mkdir(parents=True, exist_ok=True)
    output_downsampled.mkdir(parents=True, exist_ok=True)

    output_path_interpolated = (
        output_interpolated / f"{volume_id}_zdown_interpolated.h5"
    )
    output_path_downsampled = (
       output_downsampled /f"{volume_id}_zdown_downsampled.h5"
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
        voxel_z,
        voxel_xy
    )

    result_E = simulate_channel(
        "E",
        E,
        voxel_z,
        voxel_xy
    )

    #BSPLINE
    pred_h = bspline_reconstruct(result_H,H.shape)
    pred_e = bspline_reconstruct(result_E,E.shape)
    psnr_h_bspline = psnr(H, pred_h)
    ssim_h_bspline = ssim_3d(H, pred_h)
    hfen_h_bspline = hfen_3d(H, pred_h)

    psnr_e_bspline = psnr(E, pred_e)
    ssim_e_bspline = ssim_3d(E, pred_e)
    hfen_e_bspline = hfen_3d(E, pred_e)

    mask = np.ones(result_H.shape, dtype=np.float32)
    result_H_sparse_downsampled, _ = downsample_volume(result_H, mask)
    result_E_sparse_downsampled, confidence_sparse = downsample_volume(result_E, mask)
    result_H_interpolated = upscale_volume(result_H,H.shape[0])
    result_E_interpolated = upscale_volume(result_E,E.shape[0])
    # ==========================================================
    # SAVE RESULTS
    # ==========================================================

    with h5py.File(output_path_interpolated, "w") as f:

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
    with h5py.File(output_path_downsampled, "w") as f:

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
    return bspline_result    

# =========================================================
# WORKERS
# =========================================================
def worker(volume_list,
           output_root,
           voxel_z,
           voxel_xy):

    results_bspline = []

 
    camera = ms.CameraCCD(
    read_noise=1.0,
    dark_current=0.01)

    for volume_path in tqdm(
            volume_list,
            total=len(volume_list),
            leave=True):
        
        bspline_result = process_volume(
            volume_path,
            output_root,
            voxel_z,
            voxel_xy
        )

        results_bspline.append(bspline_result)

    return results_bspline
# =========================================================
# MAIN PIPELINE
# =========================================================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--volume_dir",
                        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full")
    parser.add_argument("--volume_dir_out",
                        default="/media/rishabh/Extreme SSD/Inference_experiments/only_downsampled_z")
    parser.add_argument("--workers", type=int, default=2 )
    

    args = parser.parse_args()

    volume_paths = sorted(
    Path(args.volume_dir).glob("*.h5"))
    #volume_paths = volume_paths[:4]

    print(f"Found {len(volume_paths)} volumes")

    # =====================================================
    # MAIN LOOP
    # =====================================================
    volume_splits = np.array_split(volume_paths, args.workers)
    results_bspline = []
    voxel_xy = 0.896 # µm
    voxel_z  = 0.896     # µm
    with ProcessPoolExecutor(max_workers=args.workers) as executor:

        futures = [
            executor.submit(
                worker,
                split,
                args.volume_dir_out,
                voxel_z,
                voxel_xy
            )
            for split in volume_splits
        ]

        for future in futures:
            worker_bspline = future.result()

            results_bspline.extend(worker_bspline)
    df_bspline = pd.DataFrame(results_bspline)
    output_root = Path(args.volume_dir_out)
    output_root.mkdir(parents=True, exist_ok=True)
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