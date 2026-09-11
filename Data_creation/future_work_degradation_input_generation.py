import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

# Configuration
INPUT_PATH = "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5"
OUTPUT_DIR = "/home/rishabh/Desktop/future_work_data/only_degradation"
ORIGINAL_Z_SIZE = 1000

os.makedirs(OUTPUT_DIR, exist_ok=True)

with h5py.File(INPUT_PATH, "r") as f:
    vol_h = f["H"][:].astype(np.float32)
    vol_e = f["E"][:].astype(np.float32)


def sparse_slices(volume, step=5):
    vol_copy = volume.copy()
    mask = np.ones(vol_copy.shape[0], dtype=bool)
    mask[::step] = False
    vol_copy[mask] = 0
    return vol_copy


vol_h_sparse = sparse_slices(vol_h, 5)
vol_e_sparse = sparse_slices(vol_e, 5)


def downsample_volume(vol, mask, kernel=(4, 3, 4)):
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    weighted = vol_t * mask_t

    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    downsampled = weighted_avg / (mask_avg + 1e-6)

    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()


mask_ones = np.ones(vol_h.shape, dtype=np.float32)
downsampled_h, _ = downsample_volume(vol_h, mask_ones)
downsampled_e, confidence_ones = downsample_volume(vol_e, mask_ones)

mask_sparse = np.zeros(vol_h.shape, dtype=np.float32)
mask_sparse[::5, :, :] = 1
downsampled_h_sparse, _ = downsample_volume(vol_h_sparse, mask_sparse)
downsampled_e_sparse, confidence_sparse = downsample_volume(vol_e_sparse, mask_sparse)


def interpolate_volume(vol):
    """
    Interpolates a 3D volume in Z-direction (vol.shape = [Z,Y,X])
    linearly between non-zero slices.
    """
    z, y, x = vol.shape
    interpolated = np.zeros_like(vol, dtype=np.float16)

    # Find non-zero slices
    non_zero_slices = np.where(vol.any(axis=(1, 2)))[0]
    if len(non_zero_slices) == 0:
        return interpolated

    for idx in range(len(non_zero_slices) - 1):
        z_start = non_zero_slices[idx]
        z_end = non_zero_slices[idx + 1]

        slice_start = vol[z_start].astype(np.float32)
        slice_end = vol[z_end].astype(np.float32)

        n_interp = z_end - z_start
        # vectorized alpha
        alpha = np.linspace(0, 1, n_interp + 1).reshape(-1, 1, 1)
        interpolated[z_start : z_end + 1] = (
            (1 - alpha) * slice_start + alpha * slice_end
        ).astype(np.float16)

    return interpolated


interpolated_h = interpolate_volume(vol_h_sparse)
interpolated_e = interpolate_volume(vol_e_sparse)

output_path_downsampled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_no_sparse_downsampled.h5"
)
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

output_path_downsampled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_no_sparse_sparse_downsampled.h5"
)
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

output_path_upscaled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_no_sparse_sparse_interpolated.h5"
)
with h5py.File(output_path_upscaled, "w") as f:
    f.create_dataset(
        "H", data=interpolated_h, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "E", data=interpolated_e, compression="gzip", compression_opts=3, chunks=True
    )

print(f"Downsampled shape: {downsampled_h.shape}")
print(f"Upscaled shape: {interpolated_h.shape}")
