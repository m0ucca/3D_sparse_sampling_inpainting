import os

import h5py
import numpy as np
import torch
import torch.nn.functional as F

# Configuration
INPUT_PATH = "/home/rishabh/Desktop/future_work_data/degradation_and_downsampled/c002_B_subvol_006_simulation_results_sparse.h5"
OUTPUT_DIR = "/home/rishabh/Desktop/future_work_data/degradation_and_downsampled"
ORIGINAL_Z_SIZE = 1000

os.makedirs(OUTPUT_DIR, exist_ok=True)

with h5py.File(INPUT_PATH, "r") as f:
    vol_h = f["H"][:].astype(np.float32)
    vol_e = f["E"][:].astype(np.float32)


def downsample_volume(vol, mask, kernel=(1, 3, 4)):
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)
    mask_t = torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0)

    weighted = vol_t * mask_t

    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)
    mask_avg = F.avg_pool3d(mask_t, kernel_size=kernel, stride=kernel)

    downsampled = weighted_avg / (mask_avg + 1e-6)

    return downsampled.squeeze().cpu().numpy(), mask_avg.squeeze().cpu().numpy()


mask = np.ones(vol_h.shape, dtype=np.float32)
downsampled_h, _ = downsample_volume(vol_h, mask)
downsampled_e, confidence = downsample_volume(vol_e, mask)


def upscale_volume(vol, target_z):
    vol_t = torch.from_numpy(vol).float().unsqueeze(0).unsqueeze(0)

    target_shape = (target_z, vol.shape[1], vol.shape[2])

    upscaled = F.interpolate(
        vol_t, size=target_shape, mode="trilinear", align_corners=False
    )
    return upscaled.squeeze().cpu().numpy()


upscaled_h = upscale_volume(vol_h, ORIGINAL_Z_SIZE)
upscaled_e = upscale_volume(vol_e, ORIGINAL_Z_SIZE)

output_path_downsampled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_sparse_downsampled.h5"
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
        data=confidence,
        compression="gzip",
        compression_opts=3,
        chunks=True,
    )

output_path_upscaled = os.path.join(
    OUTPUT_DIR, "c002_B_subvol_006_simulation_results_sparse_upscaled.h5"
)
with h5py.File(output_path_upscaled, "w") as f:
    f.create_dataset(
        "H", data=upscaled_h, compression="gzip", compression_opts=3, chunks=True
    )
    f.create_dataset(
        "E", data=upscaled_e, compression="gzip", compression_opts=3, chunks=True
    )

print(f"Downsampled shape: {downsampled_h.shape}")
print(f"Upscaled shape: {upscaled_h.shape}")
