"""
Downsample and Upscale a Sparse H&E Volume
------------------------------------------

The script loads H and E channels from a sparse HDF5 volume, performs
masked average-pooling downsampling in the spatial dimensions, upsamples
the original volume to a specified Z dimension using trilinear
interpolation, and saves the resulting volumes as compressed HDF5 files.

Main processing stages:
1. Load the H and E channels from the input HDF5 volume.
2. Create a full-validity mask for the input volume.
3. Downsample the H and E channels using masked average pooling.
4. Calculate a confidence map from the validity mask.
5. Upscale the H and E channels along the Z-axis using trilinear interpolation.
6. Save the downsampled H and E channels and confidence map.
7. Save the upscaled H and E channels.
8. Report the resulting volume dimensions for verification.

Input:
    HDF5 file containing:
        - H: Hematoxylin channel
        - E: Eosin channel

    The input file is specified by the INPUT_PATH configuration variable.

Output:
    Two compressed HDF5 files:

    1. Downsampled volume containing:
        - H: Downsampled Hematoxylin channel
        - E: Downsampled Eosin channel
        - confidence: Validity confidence map

    2. Upscaled volume containing:
        - H: Upscaled Hematoxylin channel
        - E: Upscaled Eosin channel

    The output files are stored in the directory specified by OUTPUT_DIR.

Usage:
    Configure INPUT_PATH, OUTPUT_DIR, and ORIGINAL_Z_SIZE in the script,
    then execute:

        python future_work_downsampled_and_degradation.py

"""

import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

# Configuration
INPUT_PATH = "/home/rishabh/Desktop/future_work_data/degradation_and_downsampled/c002_B_subvol_006_simulation_results_sparse.h5"
OUTPUT_DIR = "/home/rishabh/Desktop/future_work_data/degradation_and_downsampled"
ORIGINAL_Z_SIZE = 1000

# Create the output directory if it does not already exist.
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load the H and E channels from the input HDF5 volume.
with h5py.File(INPUT_PATH, "r") as f:
    vol_h = f["H"][:].astype(np.float32)
    vol_e = f["E"][:].astype(np.float32)


def downsample_volume(vol, mask, kernel=(1, 3, 4)):
    """
    Downsample a 3D volume using masked average pooling.

    Args:
        vol: Input 3D volume with dimensions (Z, Y, X).
        mask: Validity mask for the input volume.
        kernel: Pooling kernel and stride used for downsampling.

    Returns:
        A tuple containing the downsampled volume and confidence map.
    """
    # Convert the volume and mask to tensors with batch and channel dimensions.
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    # Apply the validity mask before calculating local averages.
    weighted = vol_t * mask_t

    # Calculate the masked local average and the corresponding confidence.
    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    # Normalize the weighted average by the fraction of valid voxels.
    downsampled = weighted_avg / (mask_avg + 1e-6)

    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()


# Create a full-validity mask for the input volume.
mask = np.ones(vol_h.shape, dtype=np.float32)

# Downsample both H and E channels and obtain the confidence map.
downsampled_h, _ = downsample_volume(vol_h, mask)
downsampled_e, confidence = downsample_volume(vol_e, mask)


def upscale_volume(vol, target_z):
    """
    Upscale a 3D volume to a specified Z dimension using trilinear interpolation.

    Args:
        vol: Input 3D volume with dimensions (Z, Y, X).
        target_z: Target size of the Z dimension.

    Returns:
        The upscaled 3D volume.
    """
    # Convert the volume to a 5D tensor required by 3D interpolation.
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)

    # Preserve the Y and X dimensions while changing the Z dimension.
    target_shape = (target_z, vol.shape[1], vol.shape[2])

    # Perform trilinear interpolation to obtain the target volume size.
    upscaled = F.interpolate(
        vol_t, size=target_shape, mode="trilinear", align_corners=False
    )
    return upscaled.squeeze().cpu().numpy()


# Upscale the H and E channels to the configured Z dimension.
upscaled_h = upscale_volume(vol_h, ORIGINAL_Z_SIZE)
upscaled_e = upscale_volume(vol_e, ORIGINAL_Z_SIZE)

# Define the output path for the downsampled volume.
output_path_downsampled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_sparse_downsampled.h5"
)

# Save the downsampled H and E channels and their confidence map.
with h5py.File(output_path_downsampled, "w") as f:
    f.create_dataset(
        "H", data=downsampled_h, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "E", data=downsampled_e, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "confidence",
        data=confidence,
        compression="gzip",
        compression_opts=3,
        chunks=True,
    )

# Define the output path for the upscaled volume.
output_path_upscaled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_sparse_upscaled.h5"
)

# Save the upscaled H and E channels.
with h5py.File(output_path_upscaled, "w") as f:
    f.create_dataset(
        "H", data=upscaled_h, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "E", data=upscaled_e, compression="gzip", compression_opts=3, chunks=True
    )

# Report the resulting volume dimensions for verification.
print(f"Downsampled shape: {downsampled_h.shape}")
print(f"Upscaled shape: {upscaled_h.shape}")
