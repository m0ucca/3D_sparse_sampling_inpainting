#!/usr/bin/env python3
import os
import h5py
import numpy as np
from glob import glob
from tqdm import tqdm
from multiprocessing import Pool
import argparse
from functools import partial

# ====================
# Streaming Interpolation
# ====================
def interpolate_stream(dset, out, step=5):
    z, y, x = dset.shape

    # iterate over valid anchors only
    for z0 in tqdm(range(0, z - step, step),
                   desc="Interpolating slices",
                   leave=False):
        z1 = z0 + step

        s0 = dset[z0].astype(np.float32)
        s1 = dset[z1].astype(np.float32)

        # ALWAYS keep real data
        out[z0] = s0.astype(np.float16)
        out[z1] = s1.astype(np.float16)

        # interpolate between them
        span = step

        for i in range(1, span):
            alpha = i / span
            out[z0 + i] = ((1 - alpha) * s0 + alpha * s1).astype(np.float16)

    # last slice handling (IMPORTANT)
    last_anchor = (z - 1) - ((z - 1) % step)

    if last_anchor < z:
        out[last_anchor] = dset[last_anchor].astype(np.float16)

    # optional: remaining slices after last anchor
    for z_pad in range(last_anchor + 1, z):
        out[z_pad] = 0


# ====================
# Main interpolation wrapper
# ====================
def interpolate(dset, volume_name, output_folder):
    z, y, x = dset.shape

    full_path = os.path.join(output_folder, f"{volume_name}_sparse5_interpolated.h5")

    with h5py.File(full_path, "w") as f:

        out = f.create_dataset(
            "image",
            shape=(z, y, x),
            dtype=np.float16,
            compression="gzip",
            compression_opts=3,
            chunks=(16,128,128)
        )

        interpolate_stream(dset, out, step=5)

    return z


# ====================
# Worker
# ====================
def process_volume(h5_file, output_folder):
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    output_file = os.path.join(
        output_folder,
        f"{volume_name}__sparse5_interpolated.h5"
    )

    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0

    try:
        with h5py.File(h5_file, "r") as f:
            vol = f["image"]
            n_slices = interpolate(vol, volume_name, output_folder)

        return volume_name, True, n_slices

    except Exception as e:
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False, 0


# ====================
# Multiprocessing
# ====================
def run_split(files, output_folder, nproc=4):
    process_func = partial(process_volume, output_folder=output_folder)

    with Pool(nproc) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_func, files),
            total=len(files),
            desc="Processing Volumes"
        ))

    return results


# ====================
# Main
# ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--nproc", type=int, default=8)
    args = parser.parse_args()

    if args.output is None:
        args.output = args.data_folder

    splits = ["train", "val", "test"]
    results = []

    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "full")
        output_folder = os.path.join(args.output, split, "interpolated")
        os.makedirs(output_folder, exist_ok=True)

        print(f"\nProcessing {split}")
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Found {len(volume_files)} volumes.")

        split_results = run_split(volume_files, output_folder, args.nproc)
        results.extend(split_results)

    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_slices = sum(n for _, success, n in results if success)

    print("\nSummary:")
    print(f"Successfully processed: {processed}")
    print(f"Failed: {failed}")
    print(f"Total Z-slices: {total_slices}")


if __name__ == "__main__":
    main()

#python interpolation_mousebrain_linear.py --data_folder "/media/rishabh/SSD_1/XU2024"
