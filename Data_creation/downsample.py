#!/usr/bin/env python3
"""
Downsample Sparse 3D H&E Volumes and Generate Confidence Maps
---------------------------------------------------------------

The script processes H and E channels from HDF5 volumes using sparse
Z-axis sampling and masked 3D average pooling. It processes the train,
validation, and test splits in parallel and stores the downsampled H,
E, and confidence datasets in compressed HDF5 files.

Main processing stages:
1. Parse the input, output, multiprocessing, and sparse-sampling settings.
2. Discover HDF5 volumes in the train, validation, and test splits.
3. Create a sparse Z-axis sampling mask for each volume.
4. Apply masked 3D average pooling to the H and E channels.
5. Calculate a confidence map from the sparse sampling mask.
6. Save the downsampled H, E, and confidence datasets as HDF5 files.
7. Process volumes in parallel using multiple worker processes.
8. Skip volumes for which an output file already exists.
9. Report the number of successfully processed and failed volumes.

Input:
    A directory containing the following dataset structure:

        <data_folder>/
            train/
                full/
                    *.h5
            val/
                full/
                    *.h5
            test/
                full/
                    *.h5

    Each HDF5 input file must contain:
        - H: Hematoxylin channel
        - E: Eosin channel

Output:
    A directory containing the following structure:

        <output>/
            train/
                downsampled/
                    *_downsampled.h5
            val/
                downsampled/
                    *_downsampled.h5
            test/
                downsampled/
                    *_downsampled.h5

    Each output HDF5 file contains:
        - H: Downsampled Hematoxylin channel
        - E: Downsampled Eosin channel
        - confidence: Confidence map representing the fraction of valid
          voxels contributing to each pooled output voxel.

Usage:
    python downsample.py --data_folder <PATH_TO_DATA>

    Optional arguments:
        --output <PATH_TO_OUTPUT>
        --nproc <NUMBER_OF_WORKERS>
        --step <Z_SAMPLING_STEP>

"""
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
    Downsample a 3D volume using masked average pooling.

    Args:
        vol: Input 3D volume as a NumPy array.
        mask: Binary mask indicating valid input voxels.

    Returns:
        A tuple containing the downsampled volume and its confidence map.
    """
    # Define the pooling kernel and convert the inputs to PyTorch tensors.
    kernel = (4, 3, 4)  # get ~256 resolution

    vol = torch.from_numpy(vol).float()
    mask = torch.from_numpy(mask).float()

    vol = vol.unsqueeze(0).unsqueeze(0)
    mask = mask.unsqueeze(0).unsqueeze(0)
    # Apply the mask so that only valid voxels contribute to the average.
    weighted = vol * mask
    # Compute the masked average and corresponding confidence map.
    weighted_avg = F.avg_pool3d(weighted, kernel_size=kernel, stride=kernel)

    mask_avg = F.avg_pool3d(mask, kernel_size=kernel, stride=kernel)

    downsampled = weighted_avg / (mask_avg + 1e-6)

    confidence = mask_avg
    # Remove the temporary batch and channel dimensions and convert to NumPy.
    downsampled = downsampled.squeeze().cpu().numpy()
    confidence = confidence.squeeze().cpu().numpy()

    return downsampled, confidence


def downsample(vol_h, vol_e, volume_name, output_folder, step):
    """
    Downsample H and E channels and save the results to an HDF5 file.

    Args:
        vol_h: H channel dataset from the input HDF5 file.
        vol_e: E channel dataset from the input HDF5 file.
        volume_name: Base name of the input volume.
        output_folder: Directory for the output HDF5 file.
        step: Z-axis sampling interval used to construct the sparse mask.

    Returns:
        None.
    """
    # Create a sparse Z-axis sampling mask.
    mask = np.zeros(vol_h.shape, dtype=np.float32)
    mask[::step, :, :] = 1
    # Downsample the H and E channels using the same sparse sampling mask.
    downsampled_h, _ = downsample_volume(vol_h[()], mask)
    downsampled_e, confidence = downsample_volume(vol_e[()], mask)
    # Construct the output path and save the processed datasets.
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
    Process one HDF5 volume and save its downsampled representation.

    Args:
        h5_file: Path to the input HDF5 volume.
        output_folder: Directory for the output HDF5 volume.
        step: Z-axis sampling interval used for sparse sampling.

    Returns:
        A tuple containing the volume name and a boolean indicating whether
        processing completed successfully.
    """
    # Determine the volume name and corresponding output path.
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    output_file = os.path.join(output_folder, f"{volume_name}_downsampled.h5")

    # Skip processing if the output file already exists.
    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True
    try:
        # Load the H and E datasets and process the volume.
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
    Process a collection of volumes in parallel.

    Args:
        files: List of input HDF5 volume paths.
        output_folder: Directory for the processed output volumes.
        nproc: Number of parallel worker processes.
        step: Z-axis sampling interval used for sparse sampling.

    Returns:
        A list of tuples containing volume names and processing status.
    """
    # Configure the worker function with the shared processing parameters.
    process_func = partial(process_volume, output_folder=output_folder, step=step)
    # Process all volumes in parallel and collect the results.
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

    The function discovers input HDF5 volumes in the train, validation,
    and test directories, creates the required output directories, and
    processes all volumes using multiprocessing.

    Args:
        None.

    Returns:
        None.
    """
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
    # Define the dataset splits to process.
    splits = ["train", "val", "test"]
    results = []
    # Process each dataset split independently.
    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "full")
        output_folder = os.path.join(args.output, split, "downsampled")
        os.makedirs(output_folder, exist_ok=True)

        print(f"Processing {split}")
        # Discover all HDF5 volumes in the current split.
        volume_files = glob(os.path.join(input_folder, "*.h5"))
        print(f"Found {len(volume_files)} volumes.")
        # Process all volumes in the current split in parallel.
        split_results = run_split(
            volume_files, output_folder, nproc=args.nproc, step=args.step
        )
        results.extend(split_results)
    # Summarize the processing results across all splits.
    processed = sum(1 for _, success in results if success)
    failed = sum(1 for _, success in results if not success)

    print(f"\nSummary:")
    print(f"Successfully processed {processed} files.")
    print(f"Failed: {failed} files.")


if __name__ == "__main__":
    main()

# Example usage:
# python downsample.py --data_folder "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes"
# python downsample.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"
