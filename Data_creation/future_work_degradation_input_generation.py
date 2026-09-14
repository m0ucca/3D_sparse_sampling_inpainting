"""
Create Dense, Sparse-Downsampled, and Interpolated H&E Volumes
---------------------------------------------------------------

The script loads a degraded H&E volume, creates sparse Z-axis samples,
generates dense and sparse downsampled representations using masked
average pooling, linearly interpolates the sparse volume, and stores
the resulting datasets as compressed HDF5 files.

Main processing stages:
1. Load the H and E channels from the input HDF5 volume.
2. Create sparse H and E volumes by retaining every fifth Z-slice.
3. Create dense downsampled H and E volumes using masked average pooling.
4. Create sparse downsampled H and E volumes using the sparse validity mask.
5. Calculate confidence maps for the dense and sparse downsampled volumes.
6. Linearly interpolate the sparse H and E volumes along the Z-axis.
7. Save the dense downsampled volume as an HDF5 file.
8. Save the sparse downsampled volume and confidence map as an HDF5 file.
9. Save the linearly interpolated sparse volume as an HDF5 file.
10. Report the resulting volume dimensions for verification.

Input:
    HDF5 file containing:
        - H: Hematoxylin channel
        - E: Eosin channel

    The input file is specified by the INPUT_PATH configuration variable.
    The input volume is expected to have dimensions (Z, Y, X).

Output:
    Three compressed HDF5 files:

    1. Dense downsampled volume containing:
        - H: Dense downsampled Hematoxylin channel
        - E: Dense downsampled Eosin channel
        - confidence: Dense validity confidence map

    2. Sparse downsampled volume containing:
        - H: Sparse downsampled Hematoxylin channel
        - E: Sparse downsampled Eosin channel
        - confidence: Sparse validity confidence map

    3. Interpolated sparse volume containing:
        - H: Linearly interpolated Hematoxylin channel
        - E: Linearly interpolated Eosin channel

    All output files are stored in the directory specified by OUTPUT_DIR.

Usage:
    Configure INPUT_PATH, OUTPUT_DIR, and ORIGINAL_Z_SIZE in the script,
    then execute:

        python future_work_degradation_input_generation.py

"""

import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

# Configuration
INPUT_PATH = "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5"
OUTPUT_DIR = "/home/rishabh/Desktop/future_work_data/only_degradation"
ORIGINAL_Z_SIZE = 1000

# Create the output directory if it does not already exist.
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load the H and E channels from the input HDF5 volume.
with h5py.File(INPUT_PATH, "r") as f:
    vol_h = f["H"][:].astype(np.float32)
    vol_e = f["E"][:].astype(np.float32)


def sparse_slices(volume, step=5):
    """
    Create a sparse volume by retaining every nth Z slice.

    Args:
        volume: Input 3D volume with dimensions (Z, Y, X).
        step: Sampling interval along the Z-axis.

    Returns:
        A copy of the input volume with unsampled Z slices set to zero.
    """
    # Create a copy of the input volume and identify the slices to remove.
    vol_copy = volume.copy()
    mask = np.ones(vol_copy.shape[0], dtype=bool)
    mask[::step] = False
    vol_copy[mask] = 0
    return vol_copy


# Create sparse H and E volumes using every fifth Z slice.
vol_h_sparse = sparse_slices(vol_h, 5)
vol_e_sparse = sparse_slices(vol_e, 5)


def downsample_volume(vol, mask, kernel=(4, 3, 4)):
    """
    Downsample a 3D volume using masked average pooling.

    Args:
        vol: Input 3D volume.
        mask: Mask indicating valid voxels.
        kernel: Pooling kernel and stride used for downsampling.

    Returns:
        A tuple containing the downsampled volume and confidence map.
    """
    # Convert the volume and mask to tensors with batch and channel dimensions.
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    # Mask invalid voxels before computing the local average.
    weighted = vol_t * mask_t

    # Compute the masked average and corresponding confidence map.
    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    # Normalize the weighted average by the local valid-voxel fraction.
    downsampled = weighted_avg / (mask_avg + 1e-6)

    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()


# Create a full-validity mask for dense downsampling.
mask_ones = np.ones(vol_h.shape, dtype=np.float32)
downsampled_h, _ = downsample_volume(vol_h, mask_ones)
downsampled_e, confidence_ones = downsample_volume(vol_e, mask_ones)

# Create a sparse mask that retains every fifth Z slice.
mask_sparse = np.zeros(vol_h.shape, dtype=np.float32)
mask_sparse[::5, :, :] = 1
downsampled_h_sparse, _ = downsample_volume(vol_h_sparse, mask_sparse)
downsampled_e_sparse, confidence_sparse = downsample_volume(vol_e_sparse, mask_sparse)


def interpolate_volume(vol):
    """
    Linearly interpolate a sparse 3D volume along the Z-axis.

    Args:
        vol: Sparse 3D volume with dimensions (Z, Y, X).

    Returns:
        A linearly interpolated 3D volume with the same shape as the input.
    """
    z, y, x = vol.shape
    interpolated = np.zeros_like(vol, dtype=np.float16)

    # Identify the Z positions containing valid input slices.
    non_zero_slices = np.where(vol.any(axis=(1, 2)))[0]
    if len(non_zero_slices) == 0:
        return interpolated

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
        ).astype(np.float16)

    return interpolated


# Reconstruct the sparse H and E volumes using linear Z-axis interpolation.
interpolated_h = interpolate_volume(vol_h_sparse)
interpolated_e = interpolate_volume(vol_e_sparse)

# Define the output path for the dense downsampled volume.
output_path_downsampled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_no_sparse_downsampled.h5"
)

# Save the dense downsampled H and E volumes and their confidence map.
with h5py.File(output_path_downsampled, "w") as f:
    f.create_dataset(
        "H", data=downsampled_h, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "E", data=downsampled_e, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "confidence",
        data=confidence_ones,
        compression="gzip",
        compression_opts=3,
        chunks=True,
    )

# Define the output path for the sparse downsampled volume.
output_path_downsampled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_no_sparse_sparse_downsampled.h5"
)

# Save the sparse downsampled H and E volumes and their confidence map.
with h5py.File(output_path_downsampled, "w") as f:
    f.create_dataset(
        "H",
        data=downsampled_h_sparse,
        compression="gzip",
        compression_opts=3,
        chunks=True,
    )
    f.create_dataset(
        "E",
        data=downsampled_e_sparse,
        compression="gzip",
        compression_opts=3,
        chunks=True,
    )
    f.create_dataset(
        "confidence",
        data=confidence_sparse,
        compression="gzip",
        compression_opts=3,
        chunks=True,
    )

# Define the output path for the interpolated sparse volume.
output_path_upscaled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_no_sparse_sparse_interpolated.h5"
)

# Save the linearly interpolated sparse H and E volumes.
with h5py.File(output_path_upscaled, "w") as f:
    f.create_dataset(
        "H", data=interpolated_h, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "E", data=interpolated_e, compression="gzip", compression_opts=3, chunks=True
    )

# Report the resulting volume dimensions for verification.
print(f"Downsampled shape: {downsampled_h.shape}")
print(f"Upscaled shape: {interpolated_h.shape}")
