#!/usr/bin/env python3
"""
3D Patch Coordinate Generation for HDF5 Volumes
------------------------------------------------

This script generates patch coordinate metadata for volumetric HDF5 data
using a sliding-window approach with configurable overlap.

Instead of storing the extracted patches themselves, the script stores
only the patch start coordinates in a JSON file for efficient dataset
indexing and on-the-fly loading during training.

Main processing stages:
1. Read the spatial dimensions of each HDF5 volume.
2. Calculate sliding-window strides from patch size and overlap.
3. Generate patch start coordinates along the Z, Y, and X axes.
4. Ensure that the final patches cover the volume boundaries.
5. Store metadata for each generated patch.
6. Process multiple volumes in parallel.
7. Combine all patch metadata and save it as a JSON file.

Input:
    Folder containing HDF5 volumes (.h5).

Output:
    JSON file containing:
        - volume ID
        - source file path
        - patch start coordinates
        - patch size
        - overlap

Author:
    Luca Frontini

Usage:
    python patch_creation.py --data_folder <PATH_TO_VOLUMES>
"""

import argparse
import json
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
from tqdm import tqdm

# ------------------------
# Functions
# ------------------------


def generate_patch_coordinates(volume_shape, patch_size, overlap):
    """
    Generate start coordinates for 3D patches using a sliding window.

    Args:
        volume_shape: Dimensions of the input volume in Z, Y, X order.
        patch_size: Patch dimensions in Z, Y, X order.
        overlap: Fraction of overlap between neighboring patches.

    Returns:
        A list of [Z, Y, X] start coordinates for all generated patches.
    """

    # Calculate the sliding-window stride for each spatial dimension.
    stride = [int(p * (1 - overlap)) for p in patch_size]
    z_max, y_max, x_max = volume_shape

    # Generate regular patch positions along each spatial axis.
    z_steps = list(range(0, max(z_max - patch_size[0] + 1, 1), stride[0]))
    y_steps = list(range(0, max(y_max - patch_size[1] + 1, 1), stride[1]))
    x_steps = list(range(0, max(x_max - patch_size[2] + 1, 1), stride[2]))

    # Ensure the final patch reaches the end of each spatial dimension.
    if z_steps[-1] != z_max - patch_size[0]:
        z_steps.append(z_max - patch_size[0])
    if y_steps[-1] != y_max - patch_size[1]:
        y_steps.append(y_max - patch_size[1])
    if x_steps[-1] != x_max - patch_size[2]:
        x_steps.append(x_max - patch_size[2])

    # Generate all combinations of Z, Y, and X patch start positions.
    coords = [[z, y, x] for z in z_steps for y in y_steps for x in x_steps]
    return coords


def process_volume(vol_file, patch_size, overlap):
    """
    Generate patch metadata for a single HDF5 volume.

    Args:
        vol_file: Path to the input HDF5 volume.
        patch_size: Patch dimensions in Z, Y, X order.
        overlap: Fraction of overlap between neighboring patches.

    Returns:
        A tuple containing:
            - a list of patch metadata dictionaries
            - the number of generated patches
    """

    # Open the HDF5 file and determine the shape of its first dataset.
    with h5py.File(vol_file, "r") as f:
        # Assume the first dataset in the file.
        dataset_name = list(f.keys())[0]
        volume_shape = f[dataset_name].shape

    # Generate the sliding-window patch coordinates.
    coords = generate_patch_coordinates(volume_shape, patch_size, overlap)

    # Derive the volume identifier from the input filename.
    volume_id = os.path.splitext(os.path.basename(vol_file))[0]

    # Create one metadata dictionary for each patch coordinate.
    patch_list = [
        {
            "volume_id": volume_id,
            "file": vol_file,
            "start_coord": c,
            "patch_size": patch_size,
            "overlap": overlap,
        }
        for c in coords
    ]

    return patch_list, len(coords)


# ------------------------
# Main script
# ------------------------
def main():
    """
    Parse command-line arguments and generate patch metadata.

    The function identifies all HDF5 volumes in the input directory,
    processes them in parallel, combines the resulting patch metadata,
    and writes the complete coordinate list to a JSON file.
    """

    # Define command-line arguments controlling patch generation and output.
    parser = argparse.ArgumentParser(
        description="Generate 3D patch coordinates from H5 volumes."
    )
    parser.add_argument(
        "--data_folder", type=str, required=True, help="Folder containing .h5 volumes"
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        nargs=3,
        default=[128, 128, 128],
        help="Patch size as Z Y X (default: 128 128 128)",
    )
    parser.add_argument(
        "--overlap", type=float, default=0.25, help="Overlap fraction (default: 0.25)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output folder for JSON file (default: same as input folder)",
    )
    parser.add_argument(
        "--nproc", type=int, default=20, help="Number of multiprocessing workers"
    )
    args = parser.parse_args()

    # Use the input directory as the output directory when none is provided.
    if args.output is None:
        args.output = args.data_folder

    # Create the output directory if it does not already exist.
    os.makedirs(args.output, exist_ok=True)

    # Determine the name of the parent directory.
    folder_name = os.path.basename(os.path.dirname(os.path.normpath(args.data_folder)))

    # Construct the JSON output path.
    output_file = os.path.join(
        args.data_folder, f"patch_coordinates_{os.path.basename(args.data_folder)}.json"
    )

    # Find all HDF5 volumes in the full-volume directory.
    full_folder = os.path.join(args.data_folder, "full")
    volume_files = glob(os.path.join(full_folder, "*.h5"))
    print(f"Found {len(volume_files)} volumes in folder '{args.data_folder}'.")

    all_patches = []
    total_patches = 0

    # Create a multiprocessing pool for parallel volume processing.
    with Pool(processes=args.nproc) as pool:
        # Bind patch-generation parameters to the worker function.
        process_func = partial(
            process_volume, patch_size=args.patch_size, overlap=args.overlap
        )

        # Process all volumes while displaying progress.
        results = list(
            tqdm(
                pool.imap(process_func, volume_files),
                total=len(volume_files),
                desc="Processing Volumes",
            )
        )

    # Combine the patch metadata returned by all worker processes.
    for patch_list, count in results:
        all_patches.extend(patch_list)
        total_patches += count

    # Save all patch metadata to the JSON output file.
    with open(output_file, "w") as f:
        json.dump(all_patches, f)

    # Report the number of generated patches and the output location.
    print(f"Generated {total_patches} patches from {len(volume_files)} volumes.")
    print(f"Patch coordinates saved to '{output_file}'.")


if __name__ == "__main__":
    main()

# Example commands for generating patch coordinate metadata.
# python patch_creation.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train"
# python patch_creation.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train" --patch_size [64,64,64]
# python patch_creation.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test" --overlap 0.1
