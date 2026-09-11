"""
Subvolume Extraction Pipeline for 3D H&E LSFM Data
--------------------------------------------------

This script processes volumetric HDF5 pathology datasets and creates:

1. Normalized dense subvolumes
2. Sparse-slice subvolumes for reconstruction tasks

Main features:
- Percentile-based intensity normalization
- Sliding-window subvolume extraction with overlap
- Sparse slice simulation along z-axis
- Multiprocessing support
- Automatic train/validation/test split
- Restart-safe processing by skipping already processed patients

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
    process_func = partial(
        process_patient,
        split=split_name,
        base_out=args.out,
        zsize=args.zsize,
        overlap=args.overlap,
        step=args.step,
    )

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

    print("Estimating percentiles (single pass)...")

    rng = np.random.default_rng(seed)

    reservoir_h = []
    reservoir_e = []

    z_max = dataset_h.shape[0]

    for z0 in range(0, z_max, chunk_depth):

        z1 = min(z0 + chunk_depth, z_max)

        # ONE READ FOR BOTH
        chunk_h = dataset_h[z0:z1]
        chunk_e = dataset_e[z0:z1]

        # spatial subsampling
        chunk_h = chunk_h[:, ::sample_step, ::sample_step]
        chunk_e = chunk_e[:, ::sample_step, ::sample_step]

        flat_h = chunk_h.ravel()
        flat_e = chunk_e.ravel()

        n_take = min(5000, flat_h.size)

        idx = rng.choice(flat_h.size, size=n_take, replace=False)

        reservoir_h.append(flat_h[idx])
        reservoir_e.append(flat_e[idx])

    samples_h = np.concatenate(reservoir_h)
    samples_e = np.concatenate(reservoir_e)

    # optional downsample again if huge
    if samples_h.size > max_samples:
        idx = rng.choice(samples_h.size, max_samples, replace=False)
        samples_h = samples_h[idx]
        samples_e = samples_e[idx]

    p_low_h, p_high_h = np.percentile(samples_h, [lower, upper])
    p_low_e, p_high_e = np.percentile(samples_e, [lower, upper])

    print("H percentiles:", p_low_h, p_high_h)
    print("E percentiles:", p_low_e, p_high_e)

    return p_low_h, p_high_h, p_low_e, p_high_e


def sparse_slices(volume, step=5):
    mask = np.ones(volume.shape[0], dtype=bool)
    mask[::step] = False
    volume[mask] = 0
    return volume


def normalize_inplace(vol, min_val, max_val):
    """
    Normalize a 3D volume to [0,1] using percentile clipping to avoid outlier effects.

    Parameters:
        vol: 3D numpy array
        lower_pct: lower percentile (e.g., 0.5)
        upper_pct: upper percentile (e.g., 99.5)

    Returns:
        normalized volume, clipped min, clipped max
    """
    np.clip(vol, min_val, max_val, out=vol)

    vol -= min_val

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

    z_max = dataset_h.shape[0]

    stride = z_size - overlap

    print("Estimating global normalization stats...")

    min_h, max_h, min_e, max_e = estimate_percentiles_both(dataset_h, dataset_e)

    print("Creating subvolumes...")

    count = 1

    for z_start in range(0, z_max, stride):
        z_end = z_start + z_size
        if z_end > z_max:
            z_end = z_max
            z_start = max(0, z_max - z_size)

        print(f"{patient_name}: {z_start} -> {z_end}")

        # STREAM from disk
        sub_h = dataset_h[z_start:z_end].astype(np.float32, copy=False)
        normalize_inplace(sub_h, min_h, max_h)
        sub_h = sub_h.astype(np.float16, copy=False)

        sub_e = dataset_e[z_start:z_end].astype(np.float32, copy=False)
        normalize_inplace(sub_e, min_e, max_e)
        sub_e = sub_e.astype(np.float16, copy=False)

        full_path = os.path.join(out_dir_full, f"{patient_name}_subvol_{count:03d}.h5")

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
        # sparse version
        sparse_h = sparse_slices(sub_h, step)
        del sub_h
        sparse_e = sparse_slices(sub_e, step)
        del sub_e

        sparse_path = os.path.join(
            out_dir_sparse, f"{patient_name}_subvol_{count:03d}_sparse{step}.h5"
        )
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

        del sparse_h
        del sparse_e

        count += 1

    return count - 1


# ====================
# Function for multiprocessing
# ====================
def process_patient(h5_file, split, base_out, zsize, overlap, step):
    """
    Process a single patient HDF5 file: extract subvolumes, sparse sampling and save.
    """
    patient_name = os.path.basename(os.path.dirname(h5_file))
    out_dir_full = os.path.join(base_out, split, "full")
    out_dir_sparse = os.path.join(base_out, split, "sparse")
    first_subvol = os.path.join(out_dir_full, f"{patient_name}_subvol_001.h5")
    # skip already processed patients in case of restart
    if os.path.exists(first_subvol):
        print(f"[SKIP] {patient_name} already processed.")
        return patient_name, True, 0
    try:
        with h5py.File(h5_file, "r") as f:
            vol_h = f["/t00000/s00/0/cells"]
            vol_e = f["/t00000/s01/0/cells"]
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
        print(f"[ERROR] {patient_name}: {e}")
        return patient_name, False, 0


# ====================
# Terminal interface
# ====================
if __name__ == "__main__":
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

    # Collect all HDF5 files
    h5_files = []
    for subfolder in os.listdir(args.data_folder):
        subfolder_path = os.path.join(args.data_folder, subfolder)
        if os.path.isdir(subfolder_path):
            h5_file = os.path.join(subfolder_path, "data-f0.h5")
            if os.path.exists(h5_file):
                h5_files.append(h5_file)

    random.seed(42)
    random.shuffle(h5_files)

    n = len(h5_files)

    # Prozentsätze für val und test
    val_pct = 0.15
    test_pct = 0.15

    # Anzahl val/test berechnen
    val_n = round(n * val_pct)
    test_n = round(n * test_pct)

    # Rest = train
    train_n = n - val_n - test_n

    # Split
    train_files = h5_files[:train_n]
    val_files = h5_files[train_n : train_n + val_n]
    test_files = h5_files[train_n + val_n :]

    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")
    base_out = args.out

    splits = {"train": train_files, "val": val_files, "test": test_files}

    for split in splits:
        os.makedirs(os.path.join(base_out, split, "full"), exist_ok=True)
        os.makedirs(os.path.join(base_out, split, "sparse"), exist_ok=True)

    # Multiprocessing with tqdm
    results = []
    for split_name, files in splits.items():
        print(f"\nProcessing {split_name} ({len(files)} files)")
        split_results = run_split(files, split_name)
        results.extend(split_results)

    # ====================
    # Summary
    # ====================
    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_subvolumes = sum(n for _, success, n in results if success)

    print(f"\nSummary:")
    print(f"Successfully processed {processed} files.")
    print(f"Failed: {failed} files.")
    print(f"Total subvolumes created: {total_subvolumes}")


# python subvolume_creation.py --data_folder "/media/rishabh/SSD_1/Data_Pathology_3D/PKG - PCa_Bx_3Dpathology"
