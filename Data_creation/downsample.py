#!/usr/bin/env python3
import argparse
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


# ====================
# Downsample helper
# ====================
def downsample_volume(vol, mask):
    """
    Downsample a 3D volume
    """
    kernel = (4, 3, 4)  # get ~256 resolution

    vol = torch.from_numpy(vol).float()
    mask = torch.from_numpy(mask).float()

    vol = vol.unsqueeze(0).unsqueeze(0)
    mask = mask.unsqueeze(0).unsqueeze(0)

    weighted = vol * mask

    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)

    mask_avg = F.avg_pool3d(mask, kernel_size=kernel, stride=kernel)

    downsampled = weighted_avg / (mask_avg + 1e-6)

    confidence = mask_avg

    downsampled = downsampled.squeeze().cpu().numpy()
    confidence = confidence.squeeze().cpu().numpy()

    return downsampled, confidence


def downsample(vol_h, vol_e, volume_name, output_folder, step):
    """
    Downsample both H and E volumes and saves to H5.
    """
    mask = np.zeros(vol_h.shape, dtype=np.float32)
    mask[::step, :, :] = 1
    downsampled_h, _ = downsample_volume(vol_h[()], mask)
    downsampled_e, confidence = downsample_volume(vol_e[()], mask)

    full_path = os.path.join(output_folder, f"{volume_name}_downsampled.h5")
    with h5py.File(full_path, "w") as f:
        f.create_dataset(
            "H",
            data=downsampled_h,
            compression="gzip",
            compression_opts=3,
            chunks=downsampled_h.shape,
        )
        f.create_dataset(
            "E",
            data=downsampled_e,
            compression="gzip",
            compression_opts=3,
            chunks=downsampled_h.shape,
        )
        f.create_dataset(
            "confidence",
            data=confidence,
            compression="gzip",
            compression_opts=3,
            chunks=downsampled_h.shape,
        )


# ====================
# Function for multiprocessing
# ====================
def process_volume(h5_file, output_folder, step):
    """
    Load H5 volume, interpolate it, and save result.
    """
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    output_file = os.path.join(output_folder, f"{volume_name}_downsampled.h5")

    # Skip if already processed
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True
    try:
        with h5py.File(h5_file, "r") as f:
            vol_h = f["H"]
            vol_e = f["E"]
            downsample(vol_h, vol_e, volume_name, output_folder, step)
        return volume_name, True
    except Exception as e:
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False


# ====================
# Multiprocessing runner
# ====================
def run_split(files, output_folder, nproc=4, step=5):
    """
    Run volume processing in parallel using multiprocessing.
    """
    process_func = partial(process_volume, output_folder=output_folder, step=step)
    with Pool(nproc) as pool:
        results = list(
            tqdm(
                pool.imap_unordered(process_func, files),
                total=len(files),
                desc="Processing Volumes",
            )
        )
    return results


# ------------------------
# Main script
# ------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Interpolate sparse 3D volumes in Z-direction."
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Folder containing input .h5 volumes",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output folder for downsampled volumes"
    )
    parser.add_argument(
        "--nproc", type=int, default=15, help="Number of parallel workers"
    )
    parser.add_argument("--step", type=int, default=5, help="Step for sparse slices")
    args = parser.parse_args()

    if args.output is None:
        args.output = args.data_folder

    splits = ["train", "val", "test"]
    results = []

    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "full")
        output_folder = os.path.join(args.output, split, "downsampled")
        os.makedirs(output_folder, exist_ok=True)

        print(f"Processing {split}")
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Found {len(volume_files)} volumes.")

        split_results = run_split(
            volume_files, output_folder, nproc=args.nproc, step=args.step
        )
        results.extend(split_results)

    processed = sum(1 for _, success in results if success)
    failed = sum(1 for _, success in results if not success)

    print(f"\nSummary:")
    print(f"Successfully processed {processed} files.")
    print(f"Failed: {failed} files.")


if __name__ == "__main__":
    main()


# python downsample.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes"
# python downsample.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"
