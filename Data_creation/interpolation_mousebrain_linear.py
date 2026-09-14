#!/usr/bin/env python3
"""
Linear Interpolation Pipeline for Sparse 3D Volumes of the Mouse brain
----------------------------------------------------

This script reconstructs missing Z-slices in sparse 3D HDF5 volumes
using linear interpolation between known slices.

Main processing stages:
1. Load sparse HDF5 volumes.
2. Process consecutive known Z-slices as interpolation anchors.
3. Preserve the original anchor slices without modification.
4. Linearly interpolate the slices between each pair of anchors.
5. Handle the final anchor and any remaining Z-slices.
6. Store the reconstructed volume as a compressed HDF5 dataset.
7. Process train, validation, and test volumes in parallel.

Input:
    HDF5 files containing an "image" dataset with shape (Z, Y, X).

Output:
    HDF5 files containing the linearly interpolated "image" dataset.

Usage:
    python interpolation_mousebrain_linear.py --data_folder <PATH_TO_DATA>

    Optional arguments:
        --output <PATH_TO_OUTPUT>
        --nproc <NUMBER_OF_PROCESSES>

    """

import argparse
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
from tqdm import tqdm


# ====================
# Streaming Interpolation
# ====================
def interpolate_stream(dset, out, step=5):
    """
    Reconstruct missing Z-slices using linear interpolation.

    Args:
        dset: HDF5 dataset containing the sparse input volume.
        out: HDF5 dataset receiving the reconstructed volume.
        step: Number of Z-slices between consecutive anchor slices.

    Returns:
        None. The reconstructed slices are written directly to the
        provided output dataset.
    """

    # Read the dimensions of the input volume.
    z, y, x = dset.shape

    # Iterate over all pairs of valid anchor slices.
    for z0 in tqdm(range(0, z - step, step), desc="Interpolating slices", leave=False):
        z1 = z0 + step

        # Load the two anchor slices as floating-point arrays.
        s0 = dset[z0].astype(np.float32)
        s1 = dset[z1].astype(np.float32)

        # Preserve the original anchor slices without interpolation.
        out[z0] = s0.astype(np.float16)
        out[z1] = s1.astype(np.float16)

        # Define the number of intervals between the two anchor slices.
        span = step

        # Linearly interpolate all slices between the two anchors.
        for i in range(1, span):
            alpha = i / span
            out[z0 + i] = ((1 - alpha) * s0 + alpha * s1).astype(np.float16)

    # Determine the final valid anchor slice.
    last_anchor = (z - 1) - ((z - 1) % step)

    # Preserve the final anchor slice in the output.
    if last_anchor < z:
        out[last_anchor] = dset[last_anchor].astype(np.float16)

    # Fill any remaining slices after the final anchor with zeros.
    for z_pad in range(last_anchor + 1, z):
        out[z_pad] = 0


# ====================
# Main interpolation wrapper
# ====================
def interpolate(dset, volume_name, output_folder):
    """
    Create an output volume and perform streaming interpolation.

    Args:
        dset: HDF5 dataset containing the sparse input volume.
        volume_name: Base name used to construct the output filename.
        output_folder: Directory where the reconstructed volume is stored.

    Returns:
        The number of Z-slices in the processed volume.
    """

    # Read the complete volume dimensions.
    z, y, x = dset.shape

    # Construct the output file path.
    full_path = os.path.join(output_folder, f"{volume_name}_sparse5_interpolated.h5")

    # Create the output HDF5 file and reconstructed dataset.
    with h5py.File(full_path, "w") as f:

        out = f.create_dataset(
            "image",
            shape=(z, y, x),
            dtype=np.float16,
            compression="gzip",
            compression_opts=3,
            chunks=(16, 128, 128),
        )

        # Reconstruct the volume slice by slice without loading the complete volume into memory.
        interpolate_stream(dset, out, step=5)

    return z


# ====================
# Worker
# ====================
def process_volume(h5_file, output_folder):
    """
    Process one HDF5 volume using linear Z-axis interpolation.

    Args:
        h5_file: Path to the input HDF5 volume.
        output_folder: Directory where the reconstructed volume is stored.

    Returns:
        A tuple containing the volume name, processing success status,
        and the number of processed Z-slices.
    """

    # Extract the volume name from the input filename.
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    # Construct the expected output file path.
    output_file = os.path.join(output_folder, f"{volume_name}__sparse5_interpolated.h5")

    # Skip volumes that have already been processed.
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0

    try:
        # Open the input HDF5 file and access the image dataset.
        with h5py.File(h5_file, "r") as f:
            vol = f["image"]

            # Perform streaming linear interpolation.
            n_slices = interpolate(vol, volume_name, output_folder)

        return volume_name, True, n_slices

    except Exception as e:
        # Report the error while allowing other volumes to continue processing.
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False, 0


# ====================
# Multiprocessing
# ====================
def run_split(files, output_folder, nproc=4):
    """
    Process multiple volumes in parallel using multiprocessing.

    Args:
        files: List of input HDF5 file paths.
        output_folder: Directory where reconstructed volumes are stored.
        nproc: Number of worker processes used in parallel.

    Returns:
        A list containing the result tuple returned by each worker.
    """

    # Bind the shared output directory to the volume-processing function.
    process_func = partial(process_volume, output_folder=output_folder)

    # Create the worker pool and process all volumes asynchronously.
    with Pool(nproc) as pool:
        results = list(
            tqdm(
                pool.imap_unordered(process_func, files),
                total=len(files),
                desc="Processing Volumes",
            )
        )

    return results


# ====================
# Main
# ====================
def main():
    """
    Parse command-line arguments and process all dataset splits.

    The function processes the train, validation, and test directories,
    creates the required output directories, runs parallel interpolation,
    and reports the overall processing statistics.
    """

    # Define command-line arguments for input, output, and multiprocessing.
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--nproc", type=int, default=8)
    args = parser.parse_args()

    # Use the input directory as the output root when no output is specified.
    if args.output is None:
        args.output = args.data_folder

    splits = ["train", "val", "test"]
    results = []

    # Process each dataset split independently.
    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "full")
        output_folder = os.path.join(args.output, split, "interpolated")
        os.makedirs(output_folder, exist_ok=True)

        print(f"\nProcessing {split}")
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Found {len(volume_files)} volumes.")

        # Run linear interpolation for all volumes in the current split.
        split_results = run_split(volume_files, output_folder, args.nproc)
        results.extend(split_results)

    # Aggregate processing statistics across all dataset splits.
    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_slices = sum(n for _, success, n in results if success)

    # Print the final processing summary.
    print("\nSummary:")
    print(f"Successfully processed: {processed}")
    print(f"Failed: {failed}")
    print(f"Total Z-slices: {total_slices}")


if __name__ == "__main__":
    main()

# Example command for processing all dataset splits.
# python interpolation_mousebrain_linear.py --data_folder "/media/rishabh/SSD_1/XU2024"
