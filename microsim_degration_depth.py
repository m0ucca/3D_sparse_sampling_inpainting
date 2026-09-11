


import microsim.schema as ms
from microsim.schema.space import ShapeScaleSpace
from scipy.signal import fftconvolve
import psfmodels as psfm
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import h5py
import xarray as xr
from microsim.schema.dimensions import Axis
import napari
import json
from microsim.schema.space import ShapeScaleSpace, DownscaledSpace
import argparse
import os
from skimage.measure import block_reduce
# ==========================================================
# COMMAND LINE ARGUMENT
# ==========================================================

parser = argparse.ArgumentParser(
    description="Microsim degradation with optional sparse Z sampling"
)

parser.add_argument(
    "--sampling",
    type=str,
    choices=["sparse", "none"],
    default="sparse",
    help="Sampling mode: 'sparse' = 4x Z downsampling, 'none' = no sampling"
)

args = parser.parse_args()

sampling_mode = args.sampling

print("=" * 60)
print(f"Sampling mode: {sampling_mode}")
print("=" * 60)
# ==========================================================
# LOAD NORMALIZED VOLUME
# ==========================================================

path = (
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/"
    "c002_B_subvol_006.h5"
)

z_size = 1000
y_size = 733
x_size = 1046
with h5py.File(path, "r") as f:

    H = f["H"][
        0:0+z_size,
        0:0+y_size,
        0:0+x_size
    ].astype(np.float32)

    E = f["E"][
        0:0+z_size,
        0:0+y_size,
        0:0+x_size
    ].astype(np.float32)


print("H shape:", H.shape)
print("H range:", H.min(), H.max())

print("E shape:", E.shape)
print("E range:", E.min(), E.max())

voxel_xy = 0.896 # µm
voxel_z  = 0.896     # µm

# 1. PSF von PSFmodels
import os

psf_file = "depth_dependent_psfs.npy"
param_file = "psf_params.json"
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
    depths = np.linspace(0, z_size, 150)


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
# ==========================================================
# VISUALIZE 3 SELECTED PSFs
# ==========================================================

plot_indices = [
    0,
    len(depths) // 2,
    len(depths) - 1
]

for plot_idx in plot_indices:

    psf = psfs[plot_idx]
    depth = depths[plot_idx]

    # depth is currently in voxel units
    depth_um = depth * voxel_z

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    # ------------------------------------------------------
    # XY
    # ------------------------------------------------------
    ax[0].imshow(
        psf[psf.shape[0] // 2],
        norm=PowerNorm(0.4),
        extent=[
            -nx // 2 * dxy,
             nx // 2 * dxy,
            -nx // 2 * dxy,
             nx // 2 * dxy
        ]
    )

    ax[0].set_title(
        f"PSF - XY | depth = {depth_um:.1f} µm"
    )
    ax[0].set_xlabel("X [µm]")
    ax[0].set_ylabel("Y [µm]")

    # ------------------------------------------------------
    # XZ
    # ------------------------------------------------------
    ax[1].imshow(
        psf[:, psf.shape[1] // 2],
        norm=PowerNorm(0.4),
        aspect="auto",
        extent=[
            -nx // 2 * dxy,
             nx // 2 * dxy,
            -nz // 2 * dz,
             nz // 2 * dz
        ]
    )

    ax[1].set_title(
        f"PSF - XZ | depth = {depth_um:.1f} µm"
    )
    ax[1].set_xlabel("X [µm]")
    ax[1].set_ylabel("Z [µm]")

    plt.tight_layout()
    plt.show()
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
# FUNCTION: ANISOTROPIC SAMPLING
# ==========================================================

def apply_sampling(optical, voxel_z, voxel_xy, sampling_mode):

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

    if sampling_mode == "none":

        print("No sparse sampling applied.")

        sampled = optical_xr

    elif sampling_mode == "sparse":

        print("Applying sparse Z sampling: downscale=(4, 1, 1)")

        space = DownscaledSpace(
            reference=truth_space,
            downscale=(4, 1, 1)
        )

        sampled = space.rescale(optical_xr)

        sampled = sampled / 4 #get back to [0,1]
    return sampled



# ==========================================================
# FUNCTION: CAMERA
# ==========================================================

camera = ms.CameraCCD(
    read_noise=1.0,
    dark_current=0.01
)

def apply_camera(sampled, photon_scale):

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

def simulate_channel(name, gt):

    print("\n" + "=" * 60)
    print(f"SIMULATING CHANNEL: {name}")
    print("=" * 60)
    print(
        f"GT       | min={gt.min():.6f} | "
        f"max={gt.max():.6f} | "
        f"mean={gt.mean():.6f}"
    )
    # ------------------------------------------------------
    # 1. Optical blur
    # ------------------------------------------------------

    optical = apply_optical_blur(
        gt,
        psfs,
        depths
    )
    print(
        f"Optical  | min={optical.min():.6f} | "
        f"max={optical.max():.6f} | "
        f"mean={optical.mean():.6f}"
    )

    # ------------------------------------------------------
    # 2. Anisotropic sampling
    # ------------------------------------------------------

    sampled = apply_sampling(
        optical,
        voxel_z,
        voxel_xy,
        sampling_mode
    )
    print(
        f"Sampled  | min={sampled.min().item():.6f} | "
        f"max={sampled.max().item():.6f} | "
        f"mean={sampled.mean().item():.6f}"
    )
    # ------------------------------------------------------
    # 3. Camera noise
    # ------------------------------------------------------
    photon_scale=2000
    measurement = apply_camera(sampled,photon_scale)
    degraded = np.asarray(
        measurement.squeeze()
    )
    print(
        f"Camera   | min={degraded.min():.6f} | "
        f"max={degraded.max():.6f} | "
        f"mean={degraded.mean():.6f}"
    )
    print(f"{name} results:")
    print("  GT:       ", gt.shape, gt.min(), gt.max())
    print("  Optical:  ", optical.shape, optical.min(), optical.max())
    print("  Sampled:  ", sampled.shape, sampled.min(), sampled.max())
    print("  Camera:   ", degraded.shape, degraded.min(), degraded.max())

    return {
        "gt": gt,
        "optical": optical,
        "sampled": sampled.squeeze().values,
        "degraded": degraded
    }
# ==========================================================
# RUN H AND E
# ==========================================================

results_H = simulate_channel(
    "H",
    H
)

results_E = simulate_channel(
    "E",
    E
)
# ==========================================================
# VISUALIZATION
# ==========================================================

stages_H = [
    ("H Ground Truth", results_H["gt"]),
    ("H Optical Blur", results_H["optical"]),
    ("H Sampling", results_H["sampled"]),
    ("H Camera", results_H["degraded"]),
]

stages_E = [
    ("E Ground Truth", results_E["gt"]),
    ("E Optical Blur", results_E["optical"]),
    ("E Sampling", results_E["sampled"]),
    ("E Camera", results_E["degraded"]),
]


fig, axes = plt.subplots(
    4,
    4,
    figsize=(18, 16)
)


for row, stages in enumerate([stages_H, stages_E]):

    for col, (title, vol) in enumerate(stages):

        z = vol.shape[0] // 2
        y = vol.shape[1] // 2

        # XY
        axes[row * 2, col].imshow(
            vol[z],
            cmap="gray"
        )

        axes[row * 2, col].set_title(title)
        axes[row * 2, col].axis("off")

        # XZ
        axes[row * 2 + 1, col].imshow(
            vol[:, y, :],
            cmap="gray",
            aspect="auto"
        )

        axes[row * 2 + 1, col].axis("off")


axes[0, 0].set_ylabel("H\nXY")
axes[1, 0].set_ylabel("H\nXZ")
axes[2, 0].set_ylabel("E\nXY")
axes[3, 0].set_ylabel("E\nXZ")

plt.tight_layout()
plt.show()
# ==========================================================
# SAVE RESULTS
# ==========================================================
if sampling_mode == "sparse":
    sampling_suffix = "sparse"
else:
    sampling_suffix = "no_sparse"

output_path = (
    f"c002_B_subvol_006_simulation_results_{sampling_suffix}.h5"
)


with h5py.File(output_path, "w") as f:

    # ------------------------------
    # H
    # ------------------------------


    f.create_dataset(
        "H",
        data=results_H["degraded"],
        compression="gzip",
        compression_opts=3
    )

    # ------------------------------
    # E
    # ------------------------------

    f.create_dataset(
        "E",
        data=results_E["degraded"],
        compression="gzip",
        compression_opts=3
    )

    # ------------------------------
    # Metadata
    # ------------------------------

    f.attrs["voxel_xy_um"] = voxel_xy
    f.attrs["voxel_z_um"] = voxel_z
    f.attrs["sampling_mode"] = sampling_mode
    f.attrs["description"] = (
        "Microsim depth-dependent degradation "
        "for H and E channels"
    )


print(f"\nSaved simulation results to: {output_path}")

