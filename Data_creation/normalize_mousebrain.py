"""
Percentile-Based Normalization Pipeline for 3D HDF5 Volumes like the Mouse brain
------------------------------------------------------------

This script normalizes 3D HDF5 image volumes using robust intensity
percentiles estimated from randomly sampled 2D patches.

Main processing stages:
1. Sample random 2D patches from the input volume.
2. Estimate the 0.5th and 99.5th intensity percentiles.
3. Process the volume in configurable Z-axis chunks.
4. Clip intensities to the estimated percentile range.
5. Normalize intensities to the [0, 1] range.
6. Store the normalized volume as a compressed float16 HDF5 dataset.
7. Preserve the original HDF5 attributes and store the normalization
   limits as output attributes.
8. Verify the generated output file after normalization.
9. Process train, validation, and test volumes in parallel.

Input:
    HDF5 files containing a 3D image dataset named "image".
    The expected directory structure contains separate train, val,
    and test splits, each with a "full" subdirectory.

Output:
    Normalized HDF5 files with the suffix "_normalized.h5".
    The normalized "image" dataset is stored as float16 in the [0, 1]
    range, together with the original file attributes and the percentile
    limits used for normalization.

Usage:
    python normalize_mousebrain.py --data_folder <PATH_TO_DATA> --nproc <NUMBER_OF_PROCESSES>
"""

import argparse
import os
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
from tqdm import tqdm


def estimate_percentiles(dataset, n_samples=5000):
    """
    Estimate robust intensity limits from randomly sampled 2D patches.

    Args:
        dataset: HDF5 dataset with shape (Z, Y, X).
        n_samples: Number of randomly sampled 2D patches used to
            estimate the intensity percentiles.

    Returns:
        A pair containing the 0.5th and 99.5th intensity percentiles.
    """

    # Use a fixed random seed to make percentile estimation reproducible.
    rng = np.random.default_rng(42)

    # Read the spatial dimensions of the input dataset.
    z_max, y_max, x_max = dataset.shape
    patch_size = 128

    # Allocate memory for the sampled pixel intensities.
    samples = np.empty((n_samples, patch_size * patch_size), dtype=np.float32)

    # Randomly sample 128 x 128 patches from different Z/Y/X positions.
    for i in tqdm(range(n_samples), desc="Estimating percentiles"):

        z = rng.integers(0, z_max)
        y = rng.integers(0, y_max - patch_size + 1)
        x = rng.integers(0, x_max - patch_size + 1)

        patch = dataset[z, y : y + patch_size, x : x + patch_size]

        samples[i] = patch.reshape(-1)

    # Calculate robust lower and upper intensity limits.
    return np.percentile(samples, [0.5, 99.5])


def normalize_file(input_path, output_path, chunk_depth=32):
    """
    Normalize one HDF5 volume using percentile-based intensity scaling.

    Args:
        input_path: Path to the input HDF5 file.
        output_path: Path where the normalized HDF5 file is written.
        chunk_depth: Number of Z-slices processed per iteration.

    Returns:
        None.
    """

    # Open the input volume for reading.
    with h5py.File(input_path, "r") as fin:

        src = fin["image"]

        # Estimate robust intensity limits from sampled image patches.
        min_val, max_val = estimate_percentiles(src)

        print(f"{os.path.basename(input_path)}")
        print(f"min={min_val}, max={max_val}")

        # Create the output HDF5 file.
        with h5py.File(output_path, "w") as fout:

            # Preserve all input file attributes in the normalized file.
            for k, v in fin.attrs.items():
                fout.attrs[k] = v

            # Create the normalized output dataset with compressed storage.
            dst = fout.create_dataset(
                "image",
                shape=src.shape,
                dtype=np.float16,
                chunks=(32, 128, 128),
                compression="gzip",
                compression_opts=3,
            )

            z_max = src.shape[0]

            # Calculate the intensity range used for normalization.
            scale = max_val - min_val + 1e-8

            # Process the volume in Z-axis chunks to limit memory usage.
            for z0 in range(0, z_max, chunk_depth):

                z1 = min(z0 + chunk_depth, z_max)

                print(f"Writing slices {z0}:{z1}")

                # Explicitly materialize the current HDF5 chunk as a NumPy array.
                block = np.array(src[z0:z1, :, :], dtype=np.float32)

                # Clip intensities to the robust percentile range.
                np.clip(block, min_val, max_val, out=block)

                # Shift the intensity range so that the lower percentile maps to zero.
                block -= min_val

                # Scale the clipped values to the [0, 1] range.
                block /= scale

                # Write the normalized chunk to the output dataset.
                dst[z0:z1, :, :] = block

                # Explicitly flush the output file to disk.
                fout.flush()

            # Store the percentile limits used for normalization.
            fout.attrs["min"] = float(min_val)
            fout.attrs["max"] = float(max_val)

    # Reopen the output file to verify that the normalized dataset can be read.
    with h5py.File(output_path, "r") as f:

        test = f["image"][0:1]

        print(
            f"VERIFY {os.path.basename(output_path)} | "
            f"shape={test.shape} "
            f"min={test.min()} "
            f"max={test.max()}"
        )


def process_file(full_path):
    """
    Normalize one input HDF5 file unless it has already been normalized.

    Args:
        full_path: Path to the input HDF5 volume.

    Returns:
        None.
    """

    # Avoid processing files that are already normalized.
    if full_path.endswith("_normalized.h5"):
        return

    # Construct the output filename and skip it if it already exists.
    output_path = full_path.replace(".h5", "_normalized.h5")
    if os.path.exists(output_path):
        print(f"Skipping (already exists): {os.path.basename(output_path)}")
        return

    print(f"Normalizing {os.path.basename(full_path)}")

    # Perform percentile estimation, clipping, and normalization.
    normalize_file(full_path, output_path)

    print(f"Done {os.path.basename(full_path)}")


def main():
    """
    Parse command-line arguments and normalize all dataset splits.

    The function processes the train, validation, and test directories,
    excludes already normalized files, and distributes the remaining
    volumes across the configured number of worker processes.
    """

    # Define command-line arguments for the input directory and worker count.
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_folder", type=str, required=True)

    parser.add_argument("--nproc", type=int, default=1)

    args = parser.parse_args()

    splits = ["train", "val", "test"]

    # Process each dataset split independently.
    for split in splits:

        input_folder = os.path.join(args.data_folder, split, "full")

        print(f"\nProcessing {split}")

        # Collect all HDF5 volumes in the current split.
        volume_files = sorted(glob(os.path.join(input_folder, "*.h5")))

        # Exclude files that already contain normalized data.
        volume_files = [f for f in volume_files if not f.endswith("_normalized.h5")]

        print(f"Found {len(volume_files)} volumes")

        # Normalize the selected volumes using the configured worker pool.
        with Pool(args.nproc) as pool:
            pool.map(process_file, volume_files)


if __name__ == "__main__":
    main()