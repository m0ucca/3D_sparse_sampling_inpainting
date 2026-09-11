#!/usr/bin/env python3
import argparse
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
from tqdm import tqdm


# ====================
# Interpolation helper
# ====================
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


def interpolate(vol_h, vol_e, volume_name, output_folder):
    """
    Interpolates both H and E volumes and saves to H5.
    """
    interpolated_h = interpolate_volume(vol_h[()])
    interpolated_e = interpolate_volume(vol_e[()])

    full_path = os.path.join(output_folder, f"{volume_name}_interpolated.h5")
    with h5py.File(full_path, "w") as f:
        f.create_dataset(
            "H",
            data=interpolated_h,
            compression="gzip",
            compression_opts=3,
            chunks=(128, 128, 128),
        )
        f.create_dataset(
            "E",
            data=interpolated_e,
            compression="gzip",
            compression_opts=3,
            chunks=(128, 128, 128),
        )

    return interpolated_h.shape[0]  # Return number of Z-slices


# ====================
# Function for multiprocessing
# ====================
def process_volume(h5_file, output_folder):
    """
    Load H5 volume, interpolate it, and save result.
    """
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    output_file = os.path.join(output_folder, f"{volume_name}_interpolated.h5")

    # Skip if already processed
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0
    try:
        with h5py.File(h5_file, "r") as f:
            vol_h = f["H"]
            vol_e = f["E"]
            n_slices = interpolate(vol_h, vol_e, volume_name, output_folder)
        return volume_name, True, n_slices
    except Exception as e:
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False, 0


# ====================
# Multiprocessing runner
# ====================
def run_split(files, output_folder, nproc=4):
    """
    Run volume processing in parallel using multiprocessing.
    """
    process_func = partial(process_volume, output_folder=output_folder)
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
        "--output",
        type=str,
        default=None,
        help="Output folder for interpolated volumes",
    )
    parser.add_argument(
        "--nproc", type=int, default=20, help="Number of parallel workers"
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = args.data_folder

    splits = ["train", "val", "test"]
    results = []

    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "sparse")
        output_folder = os.path.join(args.output, split, "interpolated")
        os.makedirs(output_folder, exist_ok=True)

        print(f"Processing {split}")
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Found {len(volume_files)} volumes.")

        split_results = run_split(volume_files, output_folder, args.nproc)
        results.extend(split_results)

    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_slices = sum(n for _, success, n in results if success)

    print(f"\nSummary:")
    print(f"Successfully processed {processed} files.")
    print(f"Failed: {failed} files.")
    print(f"Total Z-slices after interpolation: {total_slices}")


if __name__ == "__main__":
    main()


# python interpolation_subvolumes.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes"
# python interpolation_subvolumes.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"
