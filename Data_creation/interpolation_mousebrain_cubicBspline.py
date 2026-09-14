#!/usr/bin/env python3
"""
Cubic B-Spline Reconstruction Pipeline for Sparse 3D Volumes
-------------------------------------------------------------

This script reconstructs dense 3D HDF5 volumes from sparsely sampled
Z-slices using cubic B-spline interpolation.

Main processing stages:
1. Load sparse volume data from HDF5.
2. Process the volume in spatial Y/X tiles to limit memory usage.
3. Reconstruct missing Z-slices using SimpleITK cubic B-spline interpolation.
4. Clip reconstructed intensities to the valid [0, 1] range.
5. Store the reconstructed volume as a compressed HDF5 dataset.
6. Process multiple volumes in parallel using multiprocessing.

Input:
    HDF5 files containing an "image" dataset with shape (Z, Y, X).

Output:
    HDF5 files containing the reconstructed "image" dataset.

The reconstruction is performed independently for each Y/X tile while
retaining the complete Z dimension of the input volume.

Usage:
    python interpolation_mousebrain_cubicBspline.py --data_folder <PATH_TO_DATA>

    Optional arguments:
        --output <PATH_TO_OUTPUT>
        --nproc <NUMBER_OF_PROCESSES>
        --tile_size <TILE_SIZE>
        --step <SAMPLING_STEP>
"""

import argparse
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm


# ====================
# Streaming Interpolation
# ====================
def bspline_reconstruct(volume, step):
    """
    Reconstruct missing Z-slices using cubic B-spline interpolation.

    Args:
        volume: 3D input volume with shape (Z, Y, X).
        step: Sampling interval between retained Z-slices.

    Returns:
        A reconstructed 3D volume with the same spatial dimensions as
        the input volume.
    """

    # Select the sparsely sampled Z-slices from the input volume.
    sparse = volume[::step]

    # Convert the sparse NumPy volume to a SimpleITK image.
    sparse_img = sitk.GetImageFromArray(sparse)

    # Account for the increased physical spacing between sparse Z-slices.
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    # Define the target volume size in SimpleITK's X/Y/Z order.
    target_size = [
        volume.shape[2],  # X
        volume.shape[1],  # Y
        volume.shape[0],  # Z
    ]

    # Resample the sparse volume onto the original dense Z-grid.
    reconstructed = sitk.Resample(
        sparse_img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        sparse_img.GetOrigin(),
        (1.0, 1.0, 1.0),
        sparse_img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    # Convert the reconstructed SimpleITK image back to NumPy format.
    return sitk.GetArrayFromImage(reconstructed)


# ====================
# Main interpolation wrapper
# ====================
def interpolate(dset, volume_name, output_folder, tile_size, step):
    """
    Reconstruct a complete volume tile by tile and save it to HDF5.

    Args:
        dset: HDF5 dataset containing the sparse input volume.
        volume_name: Base name used for the output file.
        output_folder: Directory where the reconstructed volume is stored.
        tile_size: Size of each Y/X processing tile.
        step: Sampling interval between retained Z-slices.

    Returns:
        Number of Z-slices in the processed volume.
    """

    # Read the full volume dimensions without loading the entire dataset.
    z, y, x = dset.shape

    # Construct the output file path.
    full_path = os.path.join(
        output_folder, f"{volume_name}_sparse5_cubicBspline_interpolated.h5"
    )

    # Create the output HDF5 file and reconstructed dataset.
    with h5py.File(full_path, "w") as f:

        out = f.create_dataset(
            "image",
            shape=(z, y, x),
            dtype=np.float16,
            compression="gzip",
            compression_opts=3,
            chunks=(128, 128, 128),
        )

        # Calculate the total number of Y/X tiles for the progress bar.
        total_tiles = ((y + tile_size - 1) // tile_size) * (
            (x + tile_size - 1) // tile_size
        )

        pbar = tqdm(total=total_tiles, desc=f"{volume_name}", leave=False)

        # Process the volume one Y tile at a time.
        for y0 in range(0, y, tile_size):

            y1 = min(y0 + tile_size, y)

            # Process each X tile for the current Y range.
            for x0 in range(0, x, tile_size):

                x1 = min(x0 + tile_size, x)

                # Load only the current tile across the complete Z dimension.
                block = dset[:, y0:y1, x0:x1].astype(np.float32)

                # Reconstruct missing Z-slices using cubic B-spline interpolation.
                rec = bspline_reconstruct(block, step)

                # Restrict reconstructed intensities to the valid normalized range.
                rec = np.clip(rec, 0.0, 1.0)

                # Store the reconstructed tile in the output dataset.
                out[:, y0:y1, x0:x1] = rec.astype(np.float16)

                # Release temporary tile arrays before processing the next tile.
                del block
                del rec

                pbar.update(1)

        pbar.close()

    return z


# ====================
# Worker
# ====================
def process_volume(h5_file, output_folder, tile_size, step):
    """
    Process one HDF5 volume and reconstruct its missing Z-slices.

    Args:
        h5_file: Path to the input HDF5 file.
        output_folder: Directory where the reconstructed volume is stored.
        tile_size: Size of each Y/X processing tile.
        step: Sampling interval between retained Z-slices.

    Returns:
        A tuple containing the volume name, processing success status,
        and the number of processed Z-slices.
    """

    # Determine the volume name from the input file name.
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    # Construct the expected output file path.
    output_file = os.path.join(
        output_folder, f"{volume_name}_sparse5_cubicBspline_interpolated.h5"
    )

    # Skip volumes that have already been reconstructed.
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0

    try:
        # Open the input volume without loading the complete dataset into memory.
        with h5py.File(h5_file, "r") as f:
            vol = f["image"]

            # Perform tiled cubic B-spline reconstruction.
            n_slices = interpolate(vol, volume_name, output_folder, tile_size, step)

        return volume_name, True, n_slices

    except Exception as e:
        # Report processing failures while allowing other volumes to continue.
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False, 0


# ====================
# Multiprocessing
# ====================
def run_split(files, output_folder, tile_size, step, nproc=4):
    """
    Process multiple HDF5 volumes in parallel.

    Args:
        files: List of input HDF5 file paths.
        output_folder: Directory for reconstructed volumes.
        tile_size: Size of each Y/X processing tile.
        step: Sampling interval between retained Z-slices.
        nproc: Number of worker processes to use.

    Returns:
        A list of processing results returned by each worker.
    """

    # Partially bind the shared processing parameters for each worker.
    process_func = partial(
        process_volume,
        output_folder=output_folder,
        tile_size=tile_size,
        step=step,
    )

    # Create a multiprocessing pool and process volumes asynchronously.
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
    Parse command-line arguments and run the reconstruction pipeline.

    The function locates test volumes, creates the reconstruction output
    directory, processes all input volumes in parallel, and prints a
    summary of successful and failed reconstructions.
    """

    # Define command-line arguments controlling input, output, and processing.
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--nproc", type=int, default=3)
    parser.add_argument("--tile_size", type=int, default=1024)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()

    # Use the input data directory as the output root when no output is specified.
    if args.output is None:
        args.output = args.data_folder

    results = []

    # Define the input and output directories for the test split.
    input_folder = os.path.join(args.data_folder, "test", "full")
    output_folder = os.path.join(args.output, "test", "reconstruction")
    os.makedirs(output_folder, exist_ok=True)

    # Collect all HDF5 volumes that should be reconstructed.
    volume_files = glob(os.path.join(input_folder, "*.h5"))
    print(f"Found {len(volume_files)} volumes.")

    # Run the reconstruction for all volumes using multiprocessing.
    results = run_split(
        volume_files,
        output_folder,
        args.tile_size,
        args.step,
        args.nproc,
    )

    # Aggregate processing results for the final summary.
    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_slices = sum(n for _, success, n in results if success)

    # Print the overall processing statistics.
    print("\nSummary:")
    print(f"Successfully processed: {processed}")
    print(f"Failed: {failed}")
    print(f"Total Z-slices: {total_slices}")


if __name__ == "__main__":
    main()

# Example command for reconstructing the test volumes.
# python interpolation_mousebrain_cubicBspline.py --data_folder "/media/rishabh/SSD_1/XU2024"
