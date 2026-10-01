#!/usr/bin/env python3
"""
Simulate Optical and Camera Degradation for 3D H&E Pathology Volumes
---------------------------------------------------------------------

The script generates depth-dependent optical blur using precomputed or
simulated point spread functions (PSFs), applies camera noise, evaluates
the degraded volumes using image-quality metrics, reconstructs sparse
volumes using cubic B-spline interpolation, and creates sparse and
downsampled representations. Processing is distributed across multiple
worker processes, and the resulting metrics and volumes are stored as
HDF5, CSV, and Parquet files.

Main processing stages:
1. Load or generate depth-dependent optical point spread functions.
2. Load H and E ground-truth pathology volumes from HDF5 files.
3. Apply depth-dependent optical blur to each image channel.
4. Simulate camera acquisition, including Poisson noise and camera effects.
5. Create sparse volumes by retaining every fifth Z-slice.
6. Evaluate the directly degraded volumes using PSNR, SSIM, and HFEN.
7. Reconstruct the sparse volumes using cubic B-spline interpolation.
8. Evaluate the B-spline reconstructions using PSNR, SSIM, and HFEN.
9. Create sparse downsampled volumes using masked average pooling.
10. Create linearly interpolated sparse volumes along the Z-axis.
11. Save degraded, interpolated, and downsampled HDF5 volumes.
12. Aggregate metrics from all worker processes.
13. Save the evaluation results as CSV and Parquet files.

Input:
    HDF5 files containing:
        - H: Hematoxylin channel
        - E: Eosin channel

    The input directory is specified by the --volume_dir command-line
    argument. The volumes are expected to have dimensions (Z, Y, X)
    and normalized intensity values.

Output:
    Generated HDF5 volumes stored below the directory specified by
    --volume_dir_out:

        degraded/
            <volume_id>_degraded.h5

        degraded_interpolated/
            <volume_id>_degraded_interpolated.h5

        downsampled/
            <volume_id>_degraded_sparse_downsampled.h5

    Evaluation results:
        - results_degraded.parquet
        - results_degraded.csv
        - results_bspline.parquet
        - results_bspline.csv

    Cached PSF data:
        - depth_dependent_psfs.npy
        - psf_params.json

Usage:
    python future_work_degradation_input_generation_all.py

    Optional arguments:
        --volume_dir <PATH_TO_INPUT_DIRECTORY>
        --volume_dir_out <PATH_TO_OUTPUT_DIRECTORY>
        --workers <NUMBER_OF_WORKERS>

"""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import microsim.schema as ms
import numpy as np
import pandas as pd
import psfmodels as psfm
import SimpleITK as sitk
import torch
import torch.nn.functional as F
import xarray as xr
from microsim.schema.dimensions import Axis
from microsim.schema.space import ShapeScaleSpace
from scipy.ndimage import gaussian_laplace
from scipy.signal import fftconvolve
from skimage.measure import block_reduce
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# ==========================================================
# CHECK IF VOLUME WAS ALREADY PROCESSED
# ==========================================================

def is_volume_complete(volume_id, output_root, expected_shape):
    """
    Check whether all required output files exist and have valid shapes.

    A volume is considered complete only if the degraded, interpolated,
    and downsampled HDF5 files exist, contain the required datasets, and
    have shapes consistent with the expected input volume.

    Args:
        volume_id: Id of the current volume.
        output_root: Root directory containing the generated volumes.
        expected_shape: Expected shape of the input volume (Z, Y, X).

    Returns:
        True if the volume was completely processed, otherwise False.
    """
    output_root = Path(output_root)

    output_degraded = (
        output_root / "degraded" / f"{volume_id}_degraded.h5"
    )
    output_interpolated = (
        output_root
        / "degraded_interpolated"
        / f"{volume_id}_degraded_interpolated.h5"
    )
    output_downsampled = (
        output_root
        / "downsampled"
        / f"{volume_id}_degraded_sparse_downsampled.h5"
    )

    required_files = [
        output_degraded,
        output_interpolated,
        output_downsampled,
    ]

    if not all(path.exists() for path in required_files):
        return False

    try:
        # Check degraded volume.
        with h5py.File(output_degraded, "r") as f:
            if "H" not in f or "E" not in f:
                return False

            if f["H"].shape != expected_shape:
                return False

            if f["E"].shape != expected_shape:
                return False

        # Check interpolated volume.
        with h5py.File(output_interpolated, "r") as f:
            if "H" not in f or "E" not in f:
                return False

            if f["H"].shape != expected_shape:
                return False

            if f["E"].shape != expected_shape:
                return False

        # Check downsampled volume.
        with h5py.File(output_downsampled, "r") as f:
            if "H" not in f or "E" not in f or "confidence" not in f:
                return False

            expected_downsampled_shape = (
                expected_shape[0] // 4,
                expected_shape[1] // 3,
                expected_shape[2] // 4,
            )

            if f["H"].shape != expected_downsampled_shape:
                return False

            if f["E"].shape != expected_downsampled_shape:
                return False

            if f["confidence"].shape != expected_downsampled_shape:
                return False

    except OSError:
        return False

    return True
# ==========================================================
# DEPTH-DEPENDENT OPTICAL BLUR
# ==========================================================


def apply_optical_blur(gt, psfs, depths):
    """
    Apply depth-dependent optical blur to a 3D volume.

    For every input Z position, the PSF corresponding to the nearest
    simulated depth is selected. The individual 2D PSF slices are then
    convolved with the corresponding input image slice and accumulated
    along the Z-axis.

    Args:
        gt: Ground-truth 3D volume with dimensions (Z, Y, X).
        psfs: Array containing depth-dependent 3D point spread functions.
        depths: Depth positions associated with the available PSFs.

    Returns:
        A 3D NumPy array containing the optically blurred volume.
    """
    # Allocate the output volume and determine the Z dimension.
    optical = np.zeros_like(gt)
    z_max = gt.shape[0]

    print("Starting depth-dependent convolution...")

    # Process every input slice independently using its nearest PSF depth.
    for z in range(z_max):
        # Find the PSF corresponding to the nearest simulated depth.
        idx = np.argmin(np.abs(depths - z))
        psf_3d = psfs[idx]

        pz = psf_3d.shape[0]
        half_pz = pz // 2

        # Apply each axial PSF slice and accumulate its contribution.
        for dz_psf in range(pz):
            out_z = z + (dz_psf - half_pz)

            if 0 <= out_z < z_max:

                blur_contribution = fftconvolve(gt[z], psf_3d[dz_psf], mode="same")

                optical[out_z] += blur_contribution

        # Report progress periodically for long volumes.
        if (z + 1) % 10 == 0:
            print(f"  {z + 1}/{z_max}")

    print("Optical blur finished.")

    return optical


# ==========================================================
# CAMERA SIMULATION
# ==========================================================


def apply_camera(sampled, photon_scale, camera):
    """
    Simulate camera acquisition and invert the camera scaling.

    Args:
        sampled: Input volume represented as a camera-compatible array.
        photon_scale: Scaling factor converting normalized intensity to
            simulated photon counts.
        camera: Camera model used to simulate the measurement.

    Returns:
        A float32 NumPy array containing the normalized degraded volume.
    """
    # Define the simulated camera exposure time.
    EXPOSURE_MS = 100

    # Render the volume using the camera model and Poisson noise.
    measurement = camera.render(
        sampled * photon_scale, exposure_ms=EXPOSURE_MS, add_poisson=True
    )

    camera_output = np.asarray(measurement.squeeze())

    # Reverse the camera scaling to recover normalized intensity values.
    exposure_s = EXPOSURE_MS / 1000.0

    degraded = camera_output.astype(np.float32) - camera.offset
    degraded *= camera.adc_gain
    degraded /= photon_scale * exposure_s

    # Restrict the reconstructed intensity range to [0, 1].
    degraded = np.clip(degraded, 0, 1)

    return degraded


# ==========================================================
# PROCESS ONE CHANNEL
# ==========================================================


def simulate_channel(name, gt, camera, psfs, depths, voxel_z, voxel_xy):
    """
    Simulate optical and camera degradation for one image channel.

    Args:
        name: Name of the image channel used for progress reporting.
        gt: Ground-truth 3D channel with dimensions (Z, Y, X).
        camera: Camera model used for the acquisition simulation.
        psfs: Depth-dependent point spread functions.
        depths: Depth positions associated with the PSFs.
        voxel_z: Physical voxel size along the Z-axis in micrometers.
        voxel_xy: Physical voxel size along the Y and X axes in micrometers.

    Returns:
        A 3D NumPy array containing the simulated degraded channel.
    """
    print("\n" + "=" * 60)
    print(f"SIMULATING CHANNEL: {name}")
    print("=" * 60)

    # Apply depth-dependent optical blur to the ground-truth volume.
    optical = apply_optical_blur(gt, psfs, depths)

    # Define the physical spatial scale of the simulated volume.
    truth_space = ShapeScaleSpace(
        shape=optical.shape, scale=(voxel_z, voxel_xy, voxel_xy)
    )

    # Convert the blurred volume to the xarray representation expected
    # by the camera simulation pipeline.
    optical_xr = xr.DataArray(
        optical[np.newaxis],
        dims=[Axis.C, Axis.Z, Axis.Y, Axis.X],
        coords={Axis.C: ["channel"]},
    )

    optical_xr.attrs["space"] = truth_space
    sampled = optical_xr

    # Apply the simulated camera acquisition and photon scaling.
    photon_scale = 2000
    measurement = apply_camera(sampled, photon_scale, camera)
    degraded = np.asarray(measurement.squeeze())

    return degraded


# ==========================================================
# INPUT PREPARATION
# ==========================================================
def sparse_slices(volume, step=5):
    """
    Retain every nth Z slice and set the remaining slices to zero.

    Args:
        volume: Input 3D volume with dimensions (Z, Y, X).
        step: Sampling interval along the Z-axis.

    Returns:
        A sparse volume with the same shape as the input volume.
    """
    # Create an empty volume and retain only the selected Z slices.
    sparse = np.zeros_like(volume)
    sparse[::step] = volume[::step]

    return sparse


def downsample_volume(vol, mask, kernel=(4, 3, 4)):
    """
    Downsample a volume using masked 3D average pooling.

    Args:
        vol: Input 3D volume as a NumPy array.
        mask: Binary mask indicating valid voxels.
        kernel: 3D pooling kernel used for downsampling.

    Returns:
        A tuple containing the downsampled volume and the corresponding
        confidence map.
    """
    # Convert the volume and mask to PyTorch tensors with batch and
    # channel dimensions required by 3D average pooling.
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    # Mask invalid voxels before computing the local average.
    weighted = vol_t * mask_t

    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    # Normalize the weighted values by the local valid-voxel fraction.
    downsampled = weighted_avg / (mask_avg + 1e-6)

    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()


def interpolate_volume(vol):
    """
    Linearly interpolate a sparse 3D volume along the Z-axis.

    The input is expected to contain non-zero slices at the sampled
    Z positions. Each interval between two valid slices is filled
    using linear interpolation.

    Args:
        vol: Sparse 3D volume with dimensions (Z, Y, X).

    Returns:
        A 3D float32 NumPy array containing the interpolated volume.
    """
    # Determine the spatial dimensions and allocate the output volume.
    z, y, x = vol.shape
    interpolated = np.zeros_like(vol, dtype=np.float32)

    # Identify Z positions containing valid input slices.
    non_zero_slices = np.where(vol.any(axis=(1, 2)))[0]
    if len(non_zero_slices) == 0:
        return interpolated

    # Interpolate every interval between consecutive valid slices.
    for idx in range(len(non_zero_slices) - 1):
        z_start = non_zero_slices[idx]
        z_end = non_zero_slices[idx + 1]

        slice_start = vol[z_start].astype(np.float32)
        slice_end = vol[z_end].astype(np.float32)

        n_interp = z_end - z_start

        # Generate interpolation weights for all intermediate slices.
        alpha = np.linspace(0, 1, n_interp + 1).reshape(-1, 1, 1)

        interpolated[z_start : z_end + 1] = (
            (1 - alpha) * slice_start + alpha * slice_end
        ).astype(np.float32)

    return interpolated


# ==========================================================
# IMAGE QUALITY METRICS
# ==========================================================


def psnr(gt, pred):
    """
    Calculate the peak signal-to-noise ratio between two volumes.

    Args:
        gt: Ground-truth volume.
        pred: Predicted or degraded volume.

    Returns:
        The PSNR value in decibels.
    """
    # Compute the mean squared error between the two volumes.
    mse = np.mean((gt - pred) ** 2)

    # Convert the mean squared error to PSNR.
    return 10 * np.log10(gt.max() ** 2 / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity.

    SSIM is computed independently for every Z slice and then averaged.

    Args:
        gt: Ground-truth 3D volume.
        pred: Predicted or degraded 3D volume.

    Returns:
        The mean SSIM value across all Z slices.
    """
    # Compute SSIM independently for every axial slice.
    scores = []

    for z in range(gt.shape[0]):

        scores.append(ssim(gt[z], pred[z], data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the normalized high-frequency error norm.

    A Laplacian-of-Gaussian filter is applied to both volumes before
    computing the normalized L2 difference.

    Args:
        gt: Ground-truth 3D volume.
        pred: Predicted or degraded 3D volume.
        sigma: Standard deviation of the Gaussian component.

    Returns:
        The normalized HFEN value.
    """
    # Extract high-frequency structures using a Laplacian-of-Gaussian filter.
    gt_log = gaussian_laplace(gt, sigma)
    pred_log = gaussian_laplace(pred, sigma)

    return np.linalg.norm(gt_log - pred_log) / (np.linalg.norm(gt_log) + 1e-8)


# ==========================================================
# B-SPLINE INTERPOLATION
# ==========================================================


def bspline_reconstruct(volume, step=5):
    """
    Reconstruct a sparse volume using cubic B-spline interpolation.

    Args:
        volume: Dense 3D volume with dimensions (Z, Y, X).
        step: Z-axis sampling interval used to generate the sparse input.

    Returns:
        A reconstructed 3D volume clipped to the range [0, 1].
    """
    # Extract the sparse Z slices.
    sparse = volume[::step]

    # Convert the sparse volume to a SimpleITK image and assign its spacing.
    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    # Define the target dimensions of the original volume.
    target_size = [
        volume.shape[2],  # X
        volume.shape[1],  # Y
        volume.shape[0],  # Z
    ]

    # Resample the sparse volume to the original resolution using
    # cubic B-spline interpolation.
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

    return np.clip(sitk.GetArrayFromImage(reconstruction), 0, 1)


# =====================================================
# PROCCESING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path, camera, psfs, depths, output_root, voxel_z, voxel_xy):

    # =====================================================
    # IDENTIFY VOLUME
    # =====================================================

    volume_id = volume_path.stem
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")
    print(f"Volume ID:{volume_id}")

    # =====================================================
    # SET UP OUTPUT PATHS
    # =====================================================

    full_path = volume_path
    output_root = Path(output_root)

    output_degraded = output_root / "degraded"
    output_interpolated = output_root / "degraded_interpolated"
    output_downsampled = output_root / "downsampled"

    # Create all required output directories.
    output_degraded.mkdir(parents=True, exist_ok=True)
    output_interpolated.mkdir(parents=True, exist_ok=True)
    output_downsampled.mkdir(parents=True, exist_ok=True)

    output_path_degraded = output_degraded / f"{volume_id}_degraded.h5"
    output_path_degraded_interpolated = (
        output_interpolated / f"{volume_id}_degraded_interpolated.h5"
    )
    output_path_degraded_sparse_downsampled = (
        output_downsampled / f"{volume_id}_degraded_sparse_downsampled.h5"
    )

    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================

    # Load the H and E channels as float32 arrays.
    with h5py.File(full_path, "r") as f_gt:
        H = f_gt["H"][:].astype(np.float32)
        E = f_gt["E"][:].astype(np.float32)

    # =====================================================
    # SIMULATE H AND E CHANNELS
    # =====================================================

    result_H = simulate_channel("H", H, camera, psfs, depths, voxel_z, voxel_xy)

    result_E = simulate_channel(
        "E",
        E,
        camera,
        psfs,
        depths,
        voxel_z,
        voxel_xy,
    )

    # Create sparse representations by retaining every fifth Z slice.
    vol_h_sparse = sparse_slices(result_H, 5)
    vol_e_sparse = sparse_slices(result_E, 5)

    # =====================================================
    # EVALUATE DIRECT DEGRADATION
    # =====================================================

    psnr_h_degraded = psnr(H, result_H)
    ssim_h_degraded = ssim_3d(H, result_H)
    hfen_h_degraded = hfen_3d(H, result_H)

    psnr_e_degraded = psnr(E, result_E)
    ssim_e_degraded = ssim_3d(E, result_E)
    hfen_e_degraded = hfen_3d(E, result_E)

    # =====================================================
    # B-SPLINE RECONSTRUCTION AND EVALUATION
    # =====================================================

    # Reconstruct the degraded volumes from their sparse Z sampling.
    pred_h = bspline_reconstruct(result_H, 5)
    pred_e = bspline_reconstruct(result_E, 5)

    # Evaluate the B-spline reconstructions against the ground truth.
    psnr_h_bspline = psnr(H, pred_h)
    ssim_h_bspline = ssim_3d(H, pred_h)
    hfen_h_bspline = hfen_3d(H, pred_h)

    psnr_e_bspline = psnr(E, pred_e)
    ssim_e_bspline = ssim_3d(E, pred_e)
    hfen_e_bspline = hfen_3d(E, pred_e)

    # =====================================================
    # CREATE SPARSE DOWNSAMPLED AND INTERPOLATED DATA
    # =====================================================

    # Construct the sparse sampling mask.
    mask_sparse = np.zeros(result_H.shape, dtype=np.float32)
    mask_sparse[::5, :, :] = 1
    result_H_sparse_downsampled, _ = downsample_volume(result_H, mask_sparse)
    result_E_sparse_downsampled, confidence_sparse = downsample_volume(
        result_E, mask_sparse
    )

    # Linearly interpolate the sparse H and E channels along Z.
    result_H_interpolated = interpolate_volume(vol_h_sparse)
    result_E_interpolated = interpolate_volume(vol_e_sparse)

    # =====================================================
    # SAVE GENERATED VOLUMES
    # =====================================================

    # Save the directly degraded H and E channels.
    with h5py.File(output_path_degraded, "w") as f:
        f.create_dataset(
            "H",
            data=result_H,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3,
        )
        f.create_dataset(
            "E",
            data=result_E,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3,
        )

    # Save the linearly interpolated sparse H and E channels.
    with h5py.File(output_path_degraded_interpolated, "w") as f:
        f.create_dataset(
            "H",
            data=result_H_interpolated,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3,
        )
        f.create_dataset(
            "E",
            data=result_E_interpolated,
            chunks=(128, 128, 128),
            compression="gzip",
            compression_opts=3,
        )

    # Save the sparse downsampled channels and their confidence map.
    with h5py.File(output_path_degraded_sparse_downsampled, "w") as f:
        f.create_dataset(
            "H",
            data=result_H_sparse_downsampled,
            compression="gzip",
            compression_opts=3,
        )
        f.create_dataset(
            "E",
            data=result_E_sparse_downsampled,
            compression="gzip",
            compression_opts=3,
        )
        f.create_dataset(
            "confidence",
            data=confidence_sparse,
            compression="gzip",
            compression_opts=3,
        )

    # =====================================================
    # COLLECT METRICS
    # =====================================================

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


# ==========================================================
# PSF GENERATION AND LOADING
# ==========================================================


def calculate_psf():
    """
    Load depth-dependent PSFs or calculate them if they do not exist.

    The PSFs are generated using the vectorial PSF model with the specified
    optical parameters, oversampling factor, voxel sizes, and simulated
    depth positions. Generated PSFs and their parameters are cached to disk
    for subsequent runs.

    Args:
        None.

    Returns:
        A tuple containing the PSF array and the corresponding depth array.
    """
    # Define the physical voxel dimensions and PSF grid parameters.
    voxel_xy = 0.896
    voxel_z = 0.896

    psf_file = "../depth_dependent_psfs.npy"
    param_file = "../psf_params.json"
    dxy = voxel_xy
    dz = voxel_z
    nx = 60
    nz = 80

    # =====================================================
    # LOAD CACHED PSFS
    # =====================================================

    if os.path.exists(psf_file) and os.path.exists(param_file):
        print("Loading existing PSFs...")

        psfs = np.load(psf_file, allow_pickle=True)

        with open(param_file, "r") as f:
            psf_params = json.load(f)

        depths = np.array(psf_params["depths"])

        return psfs, depths

    # =====================================================
    # CALCULATE PSFS
    # =====================================================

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
        "ni0": 1.56,  # immersion medium RI design value
        "ni": 1.56,  # immersion medium RI experimental value
        "ns": 1.35,  # specimen refractive index
        "tg": 0,  # microns, coverslip thickness
        "tg0": 0,  # microns, coverslip thickness design value
    }
    ex_lens = {**water_lens, "NA": 0.28}
    ex_wvl = 0.638
    em_lens = {**water_lens, "NA": 0.62}
    em_wvl = 0.721

    # Define offsets between the excitation and detection focal positions.
    x_offset = 0
    z_offset = 0

    # Select the PSF model used for optical simulation.
    func = "vectorial"

    # Define the simulated depth positions.
    depths = np.linspace(0, 1000, 150)

    # ==========================================================
    # DEFINE OVERSAMPLING PARAMETERS
    # ==========================================================

    # Use an oversampled grid to capture fine optical features before
    # integrating the PSF to the physical voxel resolution.
    oversample_factor = 7

    fine_dxy = voxel_xy / oversample_factor
    fine_dz = voxel_z / oversample_factor

    fine_nx = nx * oversample_factor
    fine_nz = nz * oversample_factor

    print(f"Original voxel size: Z={voxel_z:.3f}, XY={voxel_xy:.3f}")
    print(f"Fine grid voxel size: Z={fine_dz:.3f}, XY={fine_dxy:.3f}")

    # ==========================================================
    # GENERATE AND BIN PSFS
    # ==========================================================

    psfs = []

    for depth in depths:
        # Calculate the PSF on the oversampled optical grid.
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
            psf_func=func,
        )

        # Integrate the oversampled PSF to the physical voxel resolution.
        coarse_psf = block_reduce(
            fine_psf_depth,
            block_size=(
                oversample_factor,
                oversample_factor,
                oversample_factor,
            ),
            func=np.sum,
        )

        # Normalize the PSF to conserve total optical energy.
        coarse_psf = coarse_psf / coarse_psf.sum()

        psfs.append(coarse_psf)

    # ==========================================================
    # SAVE PSFS AND PARAMETERS
    # ==========================================================

    # Cache the generated PSFs for future simulations.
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
        "depths": depths.tolist(),
    }

    # Save the parameters required to interpret the cached PSFs.
    with open("psf_params.json", "w") as f:
        json.dump(psf_params, f, indent=4)

    return psfs, depths


# ==========================================================
# WORKER PROCESSING
# ==========================================================


def worker(volume_list, psfs, depths, output_root, voxel_z, voxel_xy):
    """
    Process a subset of volumes in one worker process.

    A camera model is created for the worker and each assigned volume is
    processed sequentially. The metrics from all processed volumes are
    collected and returned to the main process.

    Args:
        volume_list: Iterable containing paths to assigned HDF5 volumes.
        psfs: Depth-dependent point spread functions.
        depths: Depth positions associated with the PSFs.
        output_root: Root directory for generated output files.
        voxel_z: Physical voxel size along the Z-axis in micrometers.
        voxel_xy: Physical voxel size along the X and Y axes in micrometers.

    Returns:
        A tuple containing lists of degradation and B-spline metric results.
    """
    # Initialize result containers for the two evaluation types.
    results_degraded = []
    results_bspline = []

    # Create the camera model used for all volumes handled by this worker.
    camera = ms.CameraCCD(
        read_noise=1.0,
        dark_current=0.01,
    )

    # Process every volume assigned to this worker.
    for volume_path in tqdm(
        volume_list,
        total=len(volume_list),
        leave=True,
    ):
        degraded_result, bspline_result = process_volume(
            volume_path,
            camera,
            psfs,
            depths,
            output_root,
            voxel_z,
            voxel_xy,
        )

        results_degraded.append(degraded_result)
        results_bspline.append(bspline_result)

    return results_degraded, results_bspline


# ==========================================================
# MAIN PIPELINE
# ==========================================================
def main():
    """
    Parse command-line arguments and execute the complete simulation pipeline.

    The function discovers input HDF5 volumes, loads or calculates the
    depth-dependent PSFs, distributes the volumes across worker processes,
    collects the resulting metrics, and writes the final metric tables.

    Args:
        None.

    Returns:
        None.
    """
    # =====================================================
    # PARSE COMMAND-LINE ARGUMENTS
    # =====================================================

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--volume_dir",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full",
    )
    parser.add_argument(
        "--volume_dir_out",
        default="/media/rishabh/Extreme SSD/Inference_experiments/only_degradation_inpainting",
    )
    parser.add_argument("--workers", type=int, default=3)

    args = parser.parse_args()

    # =====================================================
    # DISCOVER INPUT VOLUMES
    # =====================================================

    volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))

    # Report the number of volumes available for processing.
    completed_volumes = []
    remaining_volumes = []

    for volume_path in volume_paths:
        volume_id = volume_path.stem
        volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

        with h5py.File(volume_path, "r") as f:
            expected_shape = f["H"].shape

        if is_volume_complete(
            volume_id,
            args.volume_dir_out,
            expected_shape,
        ):
            completed_volumes.append(volume_path)
        else:
            remaining_volumes.append(volume_path)

    print(f"Found {len(volume_paths)} volumes")
    print(f"Already complete: {len(completed_volumes)}")
    print(f"Remaining: {len(remaining_volumes)}")

    voxel_xy = 0.896
    voxel_z = 0.896

    # =====================================================
    # LOAD OR CALCULATE PSF
    # =====================================================

    psfs, depths = calculate_psf()

    # =====================================================
    # SPLIT VOLUMES ACROSS WORKERS
    # =====================================================
    volume_splits = [split.tolist() for split in np.array_split(remaining_volumes, min(args.workers, len(remaining_volumes))) if len(split) > 0]
    results_degraded = []
    results_bspline = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:

        futures = [
            executor.submit(
                worker, split, psfs, depths, args.volume_dir_out, voxel_z, voxel_xy
            )
            for split in volume_splits
        ]

        # Collect the results returned by all worker processes.
        for future in futures:
            worker_degraded, worker_bspline = future.result()

            results_degraded.extend(worker_degraded)
            results_bspline.extend(worker_bspline)

    # =====================================================
    # CREATE AND SAVE METRIC TABLES
    # =====================================================

    # Convert the collected metric dictionaries to data frames.
    df_degraded = pd.DataFrame(results_degraded)
    df_bspline = pd.DataFrame(results_bspline)

    output_root = Path(args.volume_dir_out)
    output_root.mkdir(parents=True, exist_ok=True)
    df_degraded.to_parquet(output_root / "results_degraded.parquet", index=False)

    df_degraded.to_csv(output_root / "results_degraded.csv", index=False)
    df_bspline.to_parquet(output_root / "results_bspline.parquet", index=False)

    df_bspline.to_csv(output_root / "results_bspline.csv", index=False)
    print("Finished all volumes")


# ==========================================================
# SCRIPT ENTRY POINT
# ==========================================================
if __name__ == "__main__":
    # Use the spawn multiprocessing method before starting the pipeline.
    multiprocessing.set_start_method(
        "spawn",
        force=True,
    )
    main()
