#!/usr/bin/env python3
"""
Linear Interpolation Pipeline for Sparse 3D H&E Volumes
--------------------------------------------------------

This script reconstructs missing Z-slices in sparse 3D HDF5 volumes
using linear interpolation between available non-zero slices.

Main processing stages:
1. Load sparse H and E channel volumes from HDF5 files.
2. Identify valid non-zero Z-slices.
3. Linearly interpolate the slices between consecutive valid slices.
4. Save the reconstructed H and E channels as compressed HDF5 datasets.
5. Process train, validation, and test splits in parallel.

Input:
    HDF5 files containing:
        - H: Hematoxylin channel
        - E: Eosin channel

Output:
    HDF5 files containing:
        - H: Interpolated Hematoxylin channel
        - E: Interpolated Eosin channel

Usage:
    python interpolation_subvolumes.py --data_folder <PATH_TO_DATA>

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
# Interpolation helper
# ====================
def interpolate_volume(vol):
    """
    Linearly interpolate missing slices along the Z-axis.

    Args:
        vol: 3D input volume with shape (Z, Y, X). Missing slices are
            expected to contain only zeros.

    Returns:
        A 3D volume with missing slices reconstructed by linear
        interpolation between consecutive non-zero slices. The output
        uses float16 precision.
    """

    # Read the input volume dimensions.
    z, y, x = vol.shape
    interpolated = np.zeros_like(vol, dtype=np.float16)

    # Identify all Z-slices that contain non-zero data.
    non_zero_slices = np.where(vol.any(axis=(1, 2)))[0]
    if len(non_zero_slices) == 0:
        return interpolated

    # Process each pair of consecutive valid anchor slices.
    for idx in range(len(non_zero_slices) - 1):
        z_start = non_zero_slices[idx]
        z_end = non_zero_slices[idx + 1]

        # Convert the anchor slices to float32 for interpolation.
        slice_start = vol[z_start].astype(np.float32)
        slice_end = vol[z_end].astype(np.float32)

        # Determine the number of interpolation intervals.
        n_interp = z_end - z_start

        # Generate interpolation weights for all slices between the anchors.
        alpha = np.linspace(0, 1, n_interp + 1).reshape(-1, 1, 1)
        interpolated[z_start : z_end + 1] = (
            (1 - alpha) * slice_start + alpha * slice_end
        ).astype(np.float16)

    return interpolated


def interpolate(vol_h, vol_e, volume_name, output_folder):
    """
    Interpolate the H and E channels and save the reconstructed volume.

    Args:
        vol_h: HDF5 dataset containing the sparse H channel.
        vol_e: HDF5 dataset containing the sparse E channel.
        volume_name: Base name used for the output file.
        output_folder: Directory where the reconstructed HDF5 file is stored.

    Returns:
        The number of Z-slices in the reconstructed volume.
    """

    # Load and reconstruct both stain channels independently.
    interpolated_h = interpolate_volume(vol_h[()])
    interpolated_e = interpolate_volume(vol_e[()])

    # Construct the output file path.
    full_path = os.path.join(output_folder, f"{volume_name}_interpolated.h5")

    # Store both reconstructed channels in a compressed HDF5 file.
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
    Load, interpolate, and save one HDF5 volume.

    Args:
        h5_file: Path to the sparse input HDF5 file.
        output_folder: Directory where the reconstructed volume is stored.

    Returns:
        A tuple containing the volume name, processing success status,
        and the number of Z-slices in the processed volume.
    """

    # Extract the volume name from the input filename.
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    # Construct the expected output file path.
    output_file = os.path.join(output_folder, f"{volume_name}_interpolated.h5")

    # Skip volumes that have already been processed.
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0
    try:
        # Open the input HDF5 file and access both stain channels.
        with h5py.File(h5_file, "r") as f:
            vol_h = f["H"]
            vol_e = f["E"]

            # Perform interpolation and save the reconstructed volume.
            n_slices = interpolate(vol_h, vol_e, volume_name, output_folder)

        return volume_name, True, n_slices
    except Exception as e:
        # Report errors for the current volume without stopping the pipeline.
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False, 0


# ====================
# Multiprocessing runner
# ====================
def run_split(files, output_folder, nproc=4):
    """
    Run volume processing in parallel using multiprocessing.

    Args:
        files: List of input HDF5 file paths.
        output_folder: Directory where reconstructed volumes are stored.
        nproc: Number of parallel worker processes.

    Returns:
        A list of processing results returned by the worker processes.
    """

    # Bind the shared output directory to the worker function.
    process_func = partial(process_volume, output_folder=output_folder)

    # Create a worker pool and process the input volumes asynchronously.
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
    """
    Parse command-line arguments and process all dataset splits.

    The function processes the train, validation, and test splits,
    creates the required output directories, runs parallel interpolation,
    and reports the overall processing statistics.
    """

    # Define command-line arguments for input, output, and multiprocessing.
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

    # Use the input directory as the output root when no output is specified.
    if args.output is None:
        args.output = args.data_folder

    splits = ["train", "val", "test"]
    results = []

    # Process each dataset split independently.
    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "sparse")
        output_folder = os.path.join(args.output, split, "interpolated")
        os.makedirs(output_folder, exist_ok=True)

        print(f"Processing {split}")
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Found {len(volume_files)} volumes.")

        # Run interpolation for all volumes in the current split.
        split_results = run_split(volume_files, output_folder, args.nproc)
        results.extend(split_results)

    # Aggregate processing statistics across all dataset splits.
    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_slices = sum(n for _, success, n in results if success)

    # Print the final processing summary.
    print(f"\nSummary:")
    print(f"Successfully processed {processed} files.")
    print(f"Failed: {failed} files.")
    print(f"Total Z-slices after interpolation: {total_slices}")


if __name__ == "__main__":
    main()


# Example commands for processing the subvolume dataset.
# python interpolation_subvolumes.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes"
# python interpolation_subvolumes.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"