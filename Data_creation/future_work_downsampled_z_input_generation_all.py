"""
Generate Z-Downsampled and Interpolated H&E Volumes and Evaluate B-Spline Reconstruction
-----------------------------------------------------------------------------------------

The script processes 3D H&E volumes by applying anisotropic Z-axis sampling,
creating downsampled and interpolated representations, reconstructing the
sampled volumes with cubic B-spline interpolation, calculating PSNR, SSIM,
and HFEN metrics, and saving the generated volumes and evaluation results.

Main processing stages:
1. Load H and E channels from the input HDF5 volumes.
2. Apply anisotropic Z-axis sampling using the defined physical voxel spacing.
3. Reconstruct the sampled volumes using cubic B-spline interpolation.
4. Calculate PSNR, SSIM, and HFEN reconstruction metrics.
5. Downsample the sampled volumes using masked average pooling.
6. Create trilinearly interpolated versions of the sampled volumes.
7. Save the generated H&E volumes and confidence maps as HDF5 files.
8. Aggregate B-spline evaluation metrics across all processed volumes.
9. Save the evaluation results as Parquet and CSV files.
10. Process multiple volumes in parallel using worker processes.

Input:
    HDF5 files containing:
        - H: Hematoxylin channel
        - E: Eosin channel

    The input directory is specified using the --volume_dir argument.

Output:
    Generated HDF5 volumes containing:
        - Z-axis interpolated H and E channels
        - Z-downsampled H and E channels
        - Confidence map for the downsampled volumes

    Evaluation results:
        - results_bspline.parquet
        - results_bspline.csv

    All generated files are stored in the directory specified by
    the --volume_dir_out argument.

Usage:
    python future_work_downsampled_z_input_generation_all.py

    Optional arguments:
        --volume_dir <PATH_TO_INPUT_DIRECTORY>
        --volume_dir_out <PATH_TO_OUTPUT_DIRECTORY>
        --workers <NUMBER_OF_WORKERS>
"""

import argparse
import json
import multiprocessing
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
from microsim.schema.space import DownscaledSpace, ShapeScaleSpace
from scipy.ndimage import gaussian_laplace
from scipy.signal import fftconvolve
from skimage.measure import block_reduce
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# ==========================================================
# FUNCTION: ANISOTROPIC SAMPLING
# ==========================================================


def apply_sampling(optical, voxel_z, voxel_xy):
    """
    Apply anisotropic sampling along the Z-axis.

    Args:
        optical: Input 3D optical volume.
        voxel_z: Physical voxel size along the Z-axis in micrometers.
        voxel_xy: Physical voxel size along the Y and X axes in micrometers.

    Returns:
        The volume after anisotropic Z-axis downsampling.
    """
    # Define the physical space of the input volume.
    truth_space = ShapeScaleSpace(
        shape=optical.shape, scale=(voxel_z, voxel_xy, voxel_xy)
    )

    # Convert the volume to an xarray object with an explicit channel axis.
    optical_xr = xr.DataArray(
        optical[np.newaxis],
        dims=[Axis.C, Axis.Z, Axis.Y, Axis.X],
        coords={Axis.C: ["channel"]},
    )

    # Store the physical volume space as metadata.
    optical_xr.attrs["space"] = truth_space

    print("Applying sparse Z sampling: downscale=(4, 1, 1)")

    # Define the anisotropic downsampling operation along Z.
    space = DownscaledSpace(reference=truth_space, downscale=(4, 1, 1))

    # Resample the volume using the defined physical space.
    sampled = space.rescale(optical_xr)

    # Correct the intensity scaling introduced by the downsampling operation.
    sampled = sampled / 4
    return sampled


# ==========================================================
# PROCESS ONE CHANNEL
# ==========================================================


def simulate_channel(name, gt, voxel_z, voxel_xy):
    """
    Simulate the sampling process for one image channel.

    Args:
        name: Name of the image channel.
        gt: Ground-truth 3D volume.
        voxel_z: Physical voxel size along the Z-axis in micrometers.
        voxel_xy: Physical voxel size along the Y and X axes in micrometers.

    Returns:
        The sampled 3D volume as a NumPy array.
    """

    print("\n" + "=" * 60)
    print(f"SIMULATING CHANNEL: {name}")
    print("=" * 60)

    # ------------------------------------------------------
    # 2. Anisotropic sampling
    # ------------------------------------------------------

    # Apply the defined sparse Z-axis sampling operation.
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
    """
    Downsample a 3D volume using masked average pooling.

    Args:
        vol: Input 3D volume.
        mask: Validity mask indicating which voxels contribute to the average.
        kernel: Pooling kernel and stride used for downsampling.

    Returns:
        A tuple containing the downsampled volume and confidence map.
    """
    # Convert the volume and mask to tensors with batch and channel dimensions.
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    # Apply the validity mask before calculating local averages.
    weighted = vol_t * mask_t

    # Calculate the local weighted average and corresponding valid-voxel fraction.
    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    # Normalize the weighted average by the local valid-voxel fraction.
    downsampled = weighted_avg / (mask_avg + 1e-6)

    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()


def upscale_volume(vol, target_z):
    """
    Upscale a 3D volume to a specified Z dimension using trilinear interpolation.

    Args:
        vol: Input 3D volume.
        target_z: Target number of slices along the Z-axis.

    Returns:
        The upscaled 3D volume.
    """
    # Convert the volume to a 5D tensor required by 3D interpolation.
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)

    # Preserve the original Y and X dimensions while changing Z.
    target_shape = (target_z, vol.shape[1], vol.shape[2])

    # Perform trilinear interpolation to obtain the target volume size.
    upscaled = F.interpolate(
        vol_t, size=target_shape, mode="trilinear", align_corners=False
    )
    return upscaled.squeeze().cpu().numpy()


# =========================================================
# METRICS
# =========================================================


def psnr(gt, pred):
    """
    Calculate the peak signal-to-noise ratio between two volumes.

    Args:
        gt: Ground-truth volume.
        pred: Predicted or reconstructed volume.

    Returns:
        The PSNR value in decibels.
    """
    # Calculate the mean squared error between the two volumes.
    mse = np.mean((gt - pred) ** 2)

    return 10 * np.log10(gt.max() ** 2 / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity.

    Args:
        gt: Ground-truth 3D volume.
        pred: Predicted or reconstructed 3D volume.

    Returns:
        The mean SSIM across all Z slices.
    """
    # Store the SSIM value calculated for each Z slice.
    scores = []

    # Calculate 2D SSIM independently for every Z slice.
    for z in range(gt.shape[0]):

        scores.append(ssim(gt[z], pred[z], data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the high-frequency error norm between two volumes.

    Args:
        gt: Ground-truth 3D volume.
        pred: Predicted or reconstructed 3D volume.
        sigma: Standard deviation of the Laplacian-of-Gaussian filter.

    Returns:
        The normalized HFEN value.
    """
    # Apply the Laplacian-of-Gaussian filter to both volumes.
    gt_log = gaussian_laplace(gt, sigma)
    pred_log = gaussian_laplace(pred, sigma)

    # Calculate the normalized difference between the filtered volumes.
    return np.linalg.norm(gt_log - pred_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# SPLINE INTERPOLATION
# =========================================================


def bspline_reconstruct(volume, target_shape):
    """
    Reconstruct a volume to a target shape using cubic B-spline interpolation.

    Args:
        volume: Input sampled 3D volume.
        target_shape: Target volume shape in (Z, Y, X) order.

    Returns:
        The reconstructed volume clipped to the range [0, 1].
    """
    # Convert the NumPy volume to a SimpleITK image.
    image = sitk.GetImageFromArray(volume)

    # Retrieve the original image size and physical spacing.
    orig_size = image.GetSize()  # (X_size, Y_size, Z_size)
    orig_spacing = image.GetSpacing()  # (X_spacing, Y_spacing, Z_spacing)

    # Convert the target shape from NumPy (Z, Y, X) to SimpleITK (X, Y, Z).
    target_size = (target_shape[2], target_shape[1], target_shape[0])

    # Calculate the physical spacing required for the target dimensions.
    new_spacing = [
        orig_spacing[0] * (orig_size[0] / target_size[0]),
        orig_spacing[1] * (orig_size[1] / target_size[1]),
        orig_spacing[2] * (orig_size[2] / target_size[2]),
    ]

    # Configure the SimpleITK resampling operation.
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(target_size)
    resampler.SetOutputSpacing(new_spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())

    # Use cubic B-spline interpolation for reconstruction.
    resampler.SetInterpolator(sitk.sitkBSpline)

    # Execute the reconstruction.
    reconstruction = resampler.Execute(image)

    # Convert back to NumPy and constrain the intensity range.
    return np.clip(sitk.GetArrayFromImage(reconstruction), 0, 1).astype(np.float32)


# =====================================================
# PROCCESING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path, output_root, voxel_z, voxel_xy):
    """
    Process one H&E volume through sampling, reconstruction, and evaluation.

    Args:
        volume_path: Path to the input HDF5 volume.
        output_root: Root directory for generated outputs.
        voxel_z: Physical voxel size along the Z-axis in micrometers.
        voxel_xy: Physical voxel size along the Y and X axes in micrometers.

    Returns:
        A dictionary containing B-spline reconstruction metrics.
    """

    # =====================================================
    # IDENTIFY VOLUME ID
    # =====================================================
    # Derive a clean volume identifier from the input filename.
    volume_id = volume_path.stem
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")
    print(f"Volume ID:{volume_id}")
    # =====================================================
    # PATH SETUP
    # =====================================================

    # Define the input and output paths used for this volume.
    full_path = volume_path
    output_root = Path(output_root)

    output_interpolated = output_root / "upsampled"
    output_downsampled = output_root / "downsampled"

    # Create the output directories if necessary.
    output_interpolated.mkdir(parents=True, exist_ok=True)
    output_downsampled.mkdir(parents=True, exist_ok=True)

    output_path_interpolated = (
        output_interpolated / f"{volume_id}_zdown_interpolated.h5"
    )
    output_path_downsampled = output_downsampled / f"{volume_id}_zdown_downsampled.h5"
    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================
    # Load the H and E channels from the input HDF5 file.
    with h5py.File(full_path, "r") as f_gt:
        H = f_gt["H"][:].astype(np.float32)
        E = f_gt["E"][:].astype(np.float32)
    # ==========================================================
    # RUN H AND E
    # ==========================================================

    # Apply sparse Z-axis sampling independently to both channels.
    result_H = simulate_channel("H", H, voxel_z, voxel_xy)

    result_E = simulate_channel("E", E, voxel_z, voxel_xy)

    # Reconstruct both channels using cubic B-spline interpolation.
    pred_h = bspline_reconstruct(result_H, H.shape)
    pred_e = bspline_reconstruct(result_E, E.shape)

    # Evaluate the B-spline reconstruction for the H channel.
    psnr_h_bspline = psnr(H, pred_h)
    ssim_h_bspline = ssim_3d(H, pred_h)
    hfen_h_bspline = hfen_3d(H, pred_h)

    # Evaluate the B-spline reconstruction for the E channel.
    psnr_e_bspline = psnr(E, pred_e)
    ssim_e_bspline = ssim_3d(E, pred_e)
    hfen_e_bspline = hfen_3d(E, pred_e)

    # Create a full-validity mask for the downsampling operation.
    mask = np.ones(result_H.shape, dtype=np.float32)

    # Generate downsampled volumes and the corresponding confidence map.
    result_H_sparse_downsampled, _ = downsample_volume(result_H, mask)
    result_E_sparse_downsampled, confidence_sparse = downsample_volume(result_E, mask)

    # Generate trilinearly interpolated versions of the sampled volumes.
    result_H_interpolated = upscale_volume(result_H, H.shape[0])
    result_E_interpolated = upscale_volume(result_E, E.shape[0])
    # ==========================================================
    # SAVE RESULTS
    # ==========================================================

    # Save the trilinearly interpolated H and E volumes.
    with h5py.File(output_path_interpolated, "w") as f:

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

    # Save the downsampled H and E volumes and their confidence map.
    with h5py.File(output_path_downsampled, "w") as f:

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
            "confidence", data=confidence_sparse, compression="gzip", compression_opts=3
        )

    # Collect all B-spline reconstruction metrics for this volume.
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
def worker(volume_list, output_root, voxel_z, voxel_xy):
    """
    Process a subset of volumes assigned to one worker process.

    Args:
        volume_list: List of input volume paths assigned to the worker.
        output_root: Root directory for generated outputs.
        voxel_z: Physical voxel size along the Z-axis in micrometers.
        voxel_xy: Physical voxel size along the Y and X axes in micrometers.

    Returns:
        A list of B-spline reconstruction metric dictionaries.
    """

    # Store the results generated for all assigned volumes.
    results_bspline = []

    # Initialize the camera configuration used by the simulation pipeline.
    camera = ms.CameraCCD(read_noise=1.0, dark_current=0.01)

    # Process each assigned volume sequentially.
    for volume_path in tqdm(volume_list, total=len(volume_list), leave=True):

        bspline_result = process_volume(volume_path, output_root, voxel_z, voxel_xy)

        results_bspline.append(bspline_result)

    return results_bspline


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    """
    Parse command-line arguments and execute the complete processing pipeline.

    The input volumes are divided among worker processes. Each worker
    performs sampling, interpolation, reconstruction, metric calculation,
    and result storage. The collected metrics are then saved as Parquet
    and CSV files.
    """

    # Define the command-line interface.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--volume_dir",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full",
    )
    parser.add_argument(
        "--volume_dir_out",
        default="/media/rishabh/Extreme SSD/Inference_experiments/only_downsampled_z",
    )
    parser.add_argument("--workers", type=int, default=2)

    args = parser.parse_args()

    # Collect all HDF5 volumes from the input directory.
    volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))
    # volume_paths = volume_paths[:4]

    print(f"Found {len(volume_paths)} volumes")

    # =====================================================
    # MAIN LOOP
    # =====================================================
    # Split the volumes across the requested number of workers.
    volume_splits = np.array_split(volume_paths, args.workers)
    results_bspline = []

    # Define the physical voxel dimensions used for sampling.
    voxel_xy = 0.896  # µm
    voxel_z = 0.896  # µm

    # Process the volume splits in parallel.
    with ProcessPoolExecutor(max_workers=args.workers) as executor:

        futures = [
            executor.submit(worker, split, args.volume_dir_out, voxel_z, voxel_xy)
            for split in volume_splits
        ]

        # Collect the results from all worker processes.
        for future in futures:
            worker_bspline = future.result()

            results_bspline.extend(worker_bspline)

    # Convert the collected metrics into a tabular format.
    df_bspline = pd.DataFrame(results_bspline)
    output_root = Path(args.volume_dir_out)
    output_root.mkdir(parents=True, exist_ok=True)

    # Save the B-spline evaluation results in Parquet and CSV formats.
    df_bspline.to_parquet(output_root / "results_bspline.parquet", index=False)

    df_bspline.to_csv(output_root / "results_bspline.csv", index=False)
    print("Finished all volumes")


if __name__ == "__main__":
    # Use the spawn method to initialize worker processes safely.
    multiprocessing.set_start_method("spawn", force=True)
    main()
