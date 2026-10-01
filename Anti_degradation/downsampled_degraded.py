"""
Downsample degraded H&E volumes using masked average pooling.

Input:
    HDF5 files from the degraded volume directory. Each file is expected
    to contain H and E datasets with 3D image volumes.

Output:
    Downsampled H and E volumes together with a confidence map, saved as
    HDF5 files in the sibling downsampled_256 directory. The original
    filename is preserved and "_downsampled" is appended before ".h5".

Usage:
    Run this script directly. All HDF5 files in INPUT_PATH are processed
    automatically using multiple worker processes.

Main steps:
    1. Find all HDF5 files in the input directory.
    2. Load the H and E channels.
    3. Apply masked average pooling with a kernel and stride of (4, 3, 4).
    4. Create a confidence map from the valid-voxel mask.
    5. Save the downsampled H, E, and confidence datasets.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_PATH = Path("/media/rishabh/Extreme SSD/anti_degradation/subvolumes/test/degraded")
OUTPUT_PATH = INPUT_PATH.parent / "downsampled_256"

KERNEL = (4, 3, 4)

NUM_WORKERS = 4


# =========================================================
# DOWNSAMPLING
# =========================================================

def downsample_volume(vol, mask, kernel=KERNEL):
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
    weighted_avg = F.avg_pool3d(
        weighted,
        kernel_size=kernel,
        stride=kernel,
    )
    mask_avg = F.avg_pool3d(
        mask_t,
        kernel_size=kernel,
        stride=kernel,
    )

    # Normalize the weighted average by the local valid-voxel fraction.
    downsampled = weighted_avg / (mask_avg + 1e-6)

    return (
        downsampled.squeeze().cpu().numpy(),
        mask_avg.squeeze().cpu().numpy(),
    )


# =========================================================
# FILE PROCESSING
# =========================================================

def process_file(input_path, output_path):
    """
    Load, downsample, and save one HDF5 volume.

    Args:
        input_path: Path to the input degraded HDF5 file.
        output_path: Path to the output downsampled HDF5 file.
    """
    print(f"[INFO] Processing: {input_path.name}")

    # Load the H and E channels from the degraded volume.
    with h5py.File(input_path, "r") as f:
        vol_h = f["H"][:]
        vol_e = f["E"][:]

    # Create a full-validity mask for dense downsampling.
    mask_ones = np.ones(vol_h.shape, dtype=np.float32)

    # Downsample the H and E channels using the same validity mask.
    downsampled_h, confidence_h = downsample_volume(
        vol_h,
        mask_ones,
    )
    downsampled_e, confidence_e = downsample_volume(
        vol_e,
        mask_ones,
    )

    # The confidence map is identical for H and E when both use the
    # same full-validity mask.
    confidence = confidence_h

    # Save the downsampled channels and confidence map.
    with h5py.File(output_path, "w") as f:
        f.create_dataset(
            "H",
            data=downsampled_h,
            compression="gzip",
            compression_opts=3,
            chunks=True,
        )
        f.create_dataset(
            "E",
            data=downsampled_e,
            compression="gzip",
            compression_opts=3,
            chunks=True,
        )
        f.create_dataset(
            "confidence",
            data=confidence,
            compression="gzip",
            compression_opts=3,
            chunks=True,
        )

    print(
        f"[INFO] Saved: {output_path.name} "
        f"(shape: {downsampled_h.shape})"
    )


# =========================================================
# MAIN
# =========================================================

def main():
    """Process all degraded HDF5 volumes using multiple worker processes."""
    # Create the output directory if it does not already exist.
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

    # Collect all HDF5 files from the degraded input directory.
    input_files = sorted(INPUT_PATH.glob("*.h5"))

    if not input_files:
        print(f"[WARNING] No HDF5 files found in: {INPUT_PATH}")
        return

    # Prepare input-output file pairs while skipping completed files.
    file_pairs = []

    for input_path in input_files:
        output_name = f"{input_path.stem}_downsampled.h5"
        output_path = OUTPUT_PATH / output_name

        if output_path.exists():
            print(f"[INFO] Skipping existing file: {output_path.name}")
            continue

        file_pairs.append((input_path, output_path))

    if not file_pairs:
        print("[INFO] All files have already been processed.")
        return

    print(f"[INFO] Input directory:    {INPUT_PATH}")
    print(f"[INFO] Output directory:   {OUTPUT_PATH}")
    print(f"[INFO] Files to process:   {len(file_pairs)}")
    print(f"[INFO] Number of workers:   {NUM_WORKERS}")
    print(f"[INFO] Downsampling kernel: {KERNEL}")
    print()

    # Process independent HDF5 files in parallel.
    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = {
            executor.submit(process_file, input_path, output_path): input_path
            for input_path, output_path in file_pairs
        }

        for future in as_completed(futures):
            input_path = futures[future]

            try:
                future.result()
            except Exception as exc:
                print(
                    f"[ERROR] Failed to process {input_path.name}: {exc}"
                )

    print()
    print("[INFO] Downsampling completed.")


if __name__ == "__main__":
    main()

