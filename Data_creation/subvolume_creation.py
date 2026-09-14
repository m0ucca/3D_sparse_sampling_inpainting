"""
Subvolume Extraction Pipeline for 3D H&E LSFM Data
--------------------------------------------------

This script processes volumetric HDF5 pathology datasets and creates:

1. Normalized dense subvolumes
2. Sparse-slice subvolumes for reconstruction tasks

Main features:
- Percentile-based intensity normalization
- Sliding-window subvolume extraction with overlap
- Sparse slice simulation along the z-axis
- Multiprocessing support
- Automatic train/validation/test split
- Restart-safe processing by skipping already processed patients

Processing workflow:
1. Locate the input HDF5 file for each patient.
2. Estimate H and E intensity percentiles from the complete volume.
3. Extract overlapping subvolumes along the z-axis.
4. Normalize H and E independently using the estimated percentiles.
5. Save the normalized dense subvolumes.
6. Generate sparse versions by removing all z-slices except every n-th slice.
7. Save the sparse subvolumes together with spatial and normalization metadata.

Input:
    HDF5 files containing H&E LSFM volumes

Output:
    Dense and sparse subvolume HDF5 files

Author:
    Luca Frontini

Usage:
    python subvolume_creation.py --data_folder <PATH_TO_DATA>
"""

import argparse
import multiprocessing
import os
import random
from functools import partial

import h5py
import numpy as np
from tqdm import tqdm


# ====================
# Helper functions
# ====================
def run_split(files, split_name):
    """
    Process all patient files belonging to one dataset split.

    The function creates a multiprocessing pool and applies
    `process_patient` to all input files. A progress bar is used
    to monitor the processing status.

    Parameters:
        files: List of patient HDF5 file paths.
        split_name: Name of the dataset split, e.g. train, val, or test.

    Returns:
        List containing the processing result of each patient.
    """
    process_func = partial(
        process_patient,
        split=split_name,
        base_out=args.out,
        zsize=args.zsize,
        overlap=args.overlap,
        step=args.step,
    )

    # Process patients in parallel while displaying progress.
    with multiprocessing.Pool(args.nproc) as pool:
        results = list(tqdm(pool.imap_unordered(process_func, files), total=len(files)))
    return results


def estimate_percentiles_both(
    dataset_h,
    dataset_e,
    lower=0.5,
    upper=99.5,
    chunk_depth=16,
    sample_step=16,
    max_samples=2_000_000,
    seed=42,
):
    """
    Estimate lower and upper intensity percentiles for H and E channels.

    The volume is processed in z-chunks to avoid loading the complete
    dataset into memory. Spatial subsampling and random sampling are
    used to obtain representative intensity samples. H and E channels
    are sampled using the same randomly selected spatial indices.

    Parameters:
        dataset_h: HDF5 dataset containing the H channel.
        dataset_e: HDF5 dataset containing the E channel.
        lower: Lower percentile used for intensity clipping.
        upper: Upper percentile used for intensity clipping.
        chunk_depth: Number of z-slices processed per chunk.
        sample_step: Spatial sampling step in y and x.
        max_samples: Maximum number of samples retained for percentile estimation.
        seed: Random seed for reproducible sampling.

    Returns:
        Tuple containing:
            p_low_h: Lower percentile for the H channel.
            p_high_h: Upper percentile for the H channel.
            p_low_e: Lower percentile for the E channel.
            p_high_e: Upper percentile for the E channel.
    """

    print("Estimating percentiles (single pass)...")

    rng = np.random.default_rng(seed)

    reservoir_h = []
    reservoir_e = []

    z_max = dataset_h.shape[0]

    # Process the volume incrementally along the z-axis.
    for z0 in range(0, z_max, chunk_depth):

        z1 = min(z0 + chunk_depth, z_max)

        # Read the corresponding H and E chunks from disk.
        # ONE READ FOR BOTH
        chunk_h = dataset_h[z0:z1]
        chunk_e = dataset_e[z0:z1]

        # Apply spatial subsampling to reduce the number of samples.
        # spatial subsampling
        chunk_h = chunk_h[:, ::sample_step, ::sample_step]
        chunk_e = chunk_e[:, ::sample_step, ::sample_step]

        # Flatten the sampled chunks for random selection.
        flat_h = chunk_h.ravel()
        flat_e = chunk_e.ravel()

        n_take = min(5000, flat_h.size)

        # Select the same spatial sample positions for both channels.
        idx = rng.choice(flat_h.size, size=n_take, replace=False)

        reservoir_h.append(flat_h[idx])
        reservoir_e.append(flat_e[idx])

    # Combine all samples collected from the individual chunks.
    samples_h = np.concatenate(reservoir_h)
    samples_e = np.concatenate(reservoir_e)

    # Reduce the sample set again if it exceeds the configured maximum.
    # optional downsample again if huge
    if samples_h.size > max_samples:
        idx = rng.choice(samples_h.size, max_samples, replace=False)
        samples_h = samples_h[idx]
        samples_e = samples_e[idx]

    # Calculate the lower and upper intensity percentiles independently.
    p_low_h, p_high_h = np.percentile(samples_h, [lower, upper])
    p_low_e, p_high_e = np.percentile(samples_e, [lower, upper])

    print("H percentiles:", p_low_h, p_high_h)
    print("E percentiles:", p_low_e, p_high_e)

    return p_low_h, p_high_h, p_low_e, p_high_e


def sparse_slices(volume, step=5):
    """
    Create a sparse version of a 3D volume along the z-axis.

    Every `step`-th z-slice is retained, while all intermediate
    slices are set to zero in-place.

    Parameters:
        volume: 3D NumPy array to sparsify.
        step: Distance between retained z-slices.

    Returns:
        The modified volume containing only the retained z-slices.
    """
    # Create a mask for all z-slices that should be removed.
    mask = np.ones(volume.shape[0], dtype=bool)
    mask[::step] = False
    volume[mask] = 0
    return volume


def normalize_inplace(vol, min_val, max_val):
    """
    Normalize a 3D volume to [0, 1] using percentile-based clipping.

    Values below `min_val` are clipped to `min_val`, and values above
    `max_val` are clipped to `max_val`. The transformation is performed
    in-place to reduce additional memory usage.

    Parameters:
        vol: 3D NumPy array to normalize.
        min_val: Lower intensity clipping value.
        max_val: Upper intensity clipping value.

    Returns:
        None. The input volume is modified in-place.
    """
    # Clip extreme intensities to the estimated percentile range.
    np.clip(vol, min_val, max_val, out=vol)

    # Shift the clipped intensity range so that it starts at zero.
    vol -= min_val

    # Scale the intensity range to approximately [0, 1].
    vol /= max_val - min_val + 1e-8


def extract_subvolumes(
    dataset_h,
    dataset_e,
    z_size=1000,
    overlap=200,
    step=5,
    out_dir_full="subvolumes/full",
    out_dir_sparse="subvolumes/sparse",
    patient_name="patient",
):
    """
    Extract, normalize, and save dense and sparse H&E subvolumes.

    The input volume is divided into overlapping subvolumes along the
    z-axis. H and E channels are normalized independently using global
    percentile statistics estimated from the complete patient volume.
    Both dense and sparse versions are saved as HDF5 files.

    Parameters:
        dataset_h: HDF5 dataset containing the H channel.
        dataset_e: HDF5 dataset containing the E channel.
        z_size: Number of z-slices per extracted subvolume.
        overlap: Number of overlapping z-slices between neighboring subvolumes.
        step: Interval between retained slices in the sparse volume.
        out_dir_full: Output directory for dense subvolumes.
        out_dir_sparse: Output directory for sparse subvolumes.
        patient_name: Identifier used in the output filenames.

    Returns:
        Number of subvolumes created for the patient.
    """

    z_max = dataset_h.shape[0]

    # Calculate the z-axis stride from the requested overlap.
    stride = z_size - overlap

    print("Estimating global normalization stats...")

    # Estimate channel-specific intensity ranges from the complete volume.
    min_h, max_h, min_e, max_e = estimate_percentiles_both(dataset_h, dataset_e)

    print("Creating subvolumes...")

    count = 1

    # Extract overlapping subvolumes along the z-axis.
    for z_start in range(0, z_max, stride):
        z_end = z_start + z_size
        if z_end > z_max:
            z_end = z_max
            z_start = max(0, z_max - z_size)

        print(f"{patient_name}: {z_start} -> {z_end}")

        # Load the H subvolume, normalize it, and convert it to float16.
        # STREAM from disk
        sub_h = dataset_h[z_start:z_end].astype(np.float32, copy=False)
        normalize_inplace(sub_h, min_h, max_h)
        sub_h = sub_h.astype(np.float16, copy=False)

        # Load the E subvolume, normalize it, and convert it to float16.
        sub_e = dataset_e[z_start:z_end].astype(np.float32, copy=False)
        normalize_inplace(sub_e, min_e, max_e)
        sub_e = sub_e.astype(np.float16, copy=False)

        full_path = os.path.join(out_dir_full, f"{patient_name}_subvol_{count:03d}.h5")

        # Save the normalized dense H and E subvolumes together with metadata.
        with h5py.File(full_path, "w") as f:

            f.create_dataset(
                "H",
                data=sub_h,
                compression="gzip",
                compression_opts=4,
                chunks=(128, 128, 128),
            )

            f.create_dataset(
                "E",
                data=sub_e,
                compression="gzip",
                compression_opts=4,
                chunks=(128, 128, 128),
            )

            f.attrs["z_start"] = z_start
            f.attrs["z_end"] = z_end
            f.attrs["min_h"] = min_h
            f.attrs["max_h"] = max_h
            f.attrs["min_e"] = min_e
            f.attrs["max_e"] = max_e

        # Generate sparse versions by removing intermediate z-slices.
        # sparse version
        sparse_h = sparse_slices(sub_h, step)
        del sub_h
        sparse_e = sparse_slices(sub_e, step)
        del sub_e

        sparse_path = os.path.join(
            out_dir_sparse, f"{patient_name}_subvol_{count:03d}_sparse{step}.h5"
        )

        # Save the sparse H and E subvolumes together with the same metadata.
        with h5py.File(sparse_path, "w") as f:

            f.create_dataset(
                "H",
                data=sparse_h,
                compression="gzip",
                compression_opts=3,
                chunks=(128, 128, 128),
            )

            f.create_dataset(
                "E",
                data=sparse_e,
                compression="gzip",
                compression_opts=3,
                chunks=(128, 128, 128),
            )

            f.attrs["z_start"] = z_start
            f.attrs["z_end"] = z_end
            f.attrs["min_h"] = min_h
            f.attrs["max_h"] = max_h
            f.attrs["min_e"] = min_e
            f.attrs["max_e"] = max_e

        # Release intermediate sparse arrays before processing the next subvolume.
        del sparse_h
        del sparse_e

        count += 1

    return count - 1


# ====================
# Function for multiprocessing
# ====================
def process_patient(h5_file, split, base_out, zsize, overlap, step):
    """
    Process one patient HDF5 file and generate its subvolumes.

    The function identifies the patient name, creates the output paths,
    checks whether the patient was already processed, opens the HDF5
    datasets, and delegates subvolume extraction to `extract_subvolumes`.

    Parameters:
        h5_file: Path to the patient's input HDF5 file.
        split: Dataset split name, such as train, val, or test.
        base_out: Root output directory.
        zsize: Number of z-slices per subvolume.
        overlap: Number of overlapping z-slices between subvolumes.
        step: Interval between retained z-slices in sparse volumes.

    Returns:
        Tuple containing:
            patient_name: Name of the processed patient.
            success: Boolean indicating whether processing succeeded.
            n_subvolumes: Number of generated subvolumes.
    """
    patient_name = os.path.basename(os.path.dirname(h5_file))
    out_dir_full = os.path.join(base_out, split, "full")
    out_dir_sparse = os.path.join(base_out, split, "sparse")
    first_subvol = os.path.join(out_dir_full, f"{patient_name}_subvol_001.h5")

    # Skip patients that already have their first subvolume on disk.
    # skip already processed patients in case of restart
    if os.path.exists(first_subvol):
        print(f"[SKIP] {patient_name} already processed.")
        return patient_name, True, 0

    try:
        # Open the patient HDF5 file and access the H and E datasets.
        with h5py.File(h5_file, "r") as f:
            vol_h = f["/t00000/s00/0/cells"]
            vol_e = f["/t00000/s01/0/cells"]

            # Extract and save all dense and sparse subvolumes.
            n_subvolumes = extract_subvolumes(
                vol_h,
                vol_e,
                z_size=zsize,
                overlap=overlap,
                step=step,
                out_dir_full=out_dir_full,
                out_dir_sparse=out_dir_sparse,
                patient_name=patient_name,
            )

        return patient_name, True, n_subvolumes
    except Exception as e:
        # Report the patient-specific error while allowing other patients to continue.
        print(f"[ERROR] {patient_name}: {e}")
        return patient_name, False, 0


# ====================
# Terminal interface
# ====================
if __name__ == "__main__":
    """
    Command-line entry point.

    Parses the input and processing parameters, discovers patient HDF5 files,
    randomly assigns patients to train/validation/test splits, creates the
    corresponding output directories, and processes all splits in parallel.
    """
    parser = argparse.ArgumentParser(
        description="Subvolume Extractor for H&E LSFM Files"
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Path to main folder with cXXX subfolders",
    )
    parser.add_argument("--zsize", type=int, default=1000, help="Z-size of subvolume")
    parser.add_argument(
        "--overlap", type=int, default=200, help="Overlap between subvolumes"
    )
    parser.add_argument(
        "--out",
        type=str,
        default="/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes",
        help="Saving folder",
    )
    parser.add_argument("--step", type=int, default=5, help="Step for sparse slices")
    parser.add_argument(
        "--nproc", type=int, default=2, help="Number of parallel processes"
    )
    args = parser.parse_args()

    # Discover the expected HDF5 file inside each patient subdirectory.
    # Collect all HDF5 files
    h5_files = []
    for subfolder in os.listdir(args.data_folder):
        subfolder_path = os.path.join(args.data_folder, subfolder)
        if os.path.isdir(subfolder_path):
            h5_file = os.path.join(subfolder_path, "data-f0.h5")
            if os.path.exists(h5_file):
                h5_files.append(h5_file)

    # Shuffle patients using a fixed seed for reproducible dataset splits.
    random.seed(42)
    random.shuffle(h5_files)

    n = len(h5_files)

    # Define the validation and test fractions.
    # Dataset split percentages
    val_pct = 0.15
    test_pct = 0.15

    # Calculate the number of validation and test patients.
    # Number of validation and test patients
    val_n = round(n * val_pct)
    test_n = round(n * test_pct)

    # Assign all remaining patients to the training split.
    # Remaining patients are assigned to training.
    train_n = n - val_n - test_n

    # Create the train, validation, and test splits.
    # Dataset split
    train_files = h5_files[:train_n]
    val_files = h5_files[train_n : train_n + val_n]
    test_files = h5_files[train_n + val_n :]

    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
    base_out = args.out

    splits = {"train": train_files, "val": val_files, "test": test_files}

    # Create the output directory structure for all dataset splits.
    for split in splits:
        os.makedirs(os.path.join(base_out, split, "full"), exist_ok=True)
        os.makedirs(os.path.join(base_out, split, "sparse"), exist_ok=True)

    # Process each dataset split using multiprocessing and tqdm.
    # Multiprocessing with tqdm
    results = []
    for split_name, files in splits.items():
        print(f"\nProcessing {split_name} ({len(files)} files)")
        split_results = run_split(files, split_name)
        results.extend(split_results)

    # ====================
    # Summary
    # ====================
    # Aggregate processing results across all dataset splits.
    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_subvolumes = sum(n for _, success, n in results if success)

    print(f"\nSummary:")
    print(f"Successfully processed {processed} files.")
    print(f"Failed: {failed} files.")
    print(f"Total subvolumes created: {total_subvolumes}")


# Example command for running the subvolume creation pipeline.
# python subvolume_creation.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/PKG - PCa_Bx_3Dpathology"
