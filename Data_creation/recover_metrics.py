#!/usr/bin/env python3
"""
Recovery Script for Missing Degraded and B-Spline Metrics
----------------------------------------------------------

This script reads existing CSV/Parquet metric files, identifies volumes
with missing evaluation results, loads the corresponding ground-truth
and degraded HDF5 volumes, recomputes the degraded and cubic B-spline
metrics, and appends the recovered results to the existing tables.

Input:
    Ground-truth HDF5 volumes containing H and E datasets.

Output:
    Updated:
        - results_degraded.csv
        - results_degraded.parquet
        - results_bspline.csv
        - results_bspline.parquet

Usage:
    python recover_metrics.py \
        --volume_dir <GROUND_TRUTH_DIRECTORY> \
        --volume_dir_out <OUTPUT_DIRECTORY> \
        --workers <NUMBER_OF_WORKERS>
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm


# ==========================================================
# METRICS AND RECONSTRUCTION
# ==========================================================


def psnr(gt, pred):
    """
    Calculate the peak signal-to-noise ratio between two volumes.
    """
    mse = np.mean((gt - pred) ** 2)
    return 10 * np.log10(gt.max() ** 2 / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity.
    """
    scores = []

    for z in range(gt.shape[0]):
        scores.append(ssim(gt[z], pred[z], data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the normalized high-frequency error norm.
    """
    gt_log = gaussian_laplace(gt, sigma)
    pred_log = gaussian_laplace(pred, sigma)
    return np.linalg.norm(gt_log - pred_log) / (
        np.linalg.norm(gt_log) + 1e-8
    )


def bspline_reconstruct(volume, step=5):
    """
    Reconstruct a sparse volume using cubic B-spline interpolation.
    """
    sparse = volume[::step]
    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [volume.shape[2], volume.shape[1], volume.shape[0]]

    reconstruction = sitk.Resample(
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

    return np.clip(sitk.GetArrayFromImage(reconstruction), 0, 1)


# ==========================================================
# PROCESS ONE VOLUME
# ==========================================================


def recover_volume_metrics(volume_path, output_root):
    """
    Recalculate missing degraded and B-spline metrics for one volume.
    """
    volume_id = volume_path.stem.replace("_interpolated", "").replace(
        "_full", ""
    )

    output_root = Path(output_root)

    degraded_file = (
        output_root / "degraded" / f"{volume_id}_degraded.h5"
    )

    # Skip volumes for which the degraded simulation does not exist.
    if not degraded_file.exists():
        return None, None

    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================

    with h5py.File(volume_path, "r") as f_gt:
        H_gt = f_gt["H"][:].astype(np.float32)
        E_gt = f_gt["E"][:].astype(np.float32)

    # =====================================================
    # LOAD DEGRADED VOLUME
    # =====================================================

    with h5py.File(degraded_file, "r") as f_deg:
        if "H" not in f_deg or "E" not in f_deg:
            return None, None

        H_deg = f_deg["H"][:].astype(np.float32)
        E_deg = f_deg["E"][:].astype(np.float32)

    # Verify that the degraded volume has the expected shape.
    if H_deg.shape != H_gt.shape or E_deg.shape != E_gt.shape:
        print(
            f"Skipping {volume_id}: shape mismatch "
            f"(GT={H_gt.shape}, H_deg={H_deg.shape}, E_deg={E_deg.shape})"
        )
        return None, None

    # =====================================================
    # CALCULATE DEGRADED METRICS
    # =====================================================

    psnr_h_deg = psnr(H_gt, H_deg)
    ssim_h_deg = ssim_3d(H_gt, H_deg)
    hfen_h_deg = hfen_3d(H_gt, H_deg)

    psnr_e_deg = psnr(E_gt, E_deg)
    ssim_e_deg = ssim_3d(E_gt, E_deg)
    hfen_e_deg = hfen_3d(E_gt, E_deg)

    degraded_result = {
        "volume_id": volume_id,
        "psnr_h": psnr_h_deg,
        "ssim_h": ssim_h_deg,
        "hfen_h": hfen_h_deg,
        "psnr_e": psnr_e_deg,
        "ssim_e": ssim_e_deg,
        "hfen_e": hfen_e_deg,
        "psnr_mean": (psnr_h_deg + psnr_e_deg) / 2,
        "ssim_mean": (ssim_h_deg + ssim_e_deg) / 2,
        "hfen_mean": (hfen_h_deg + hfen_e_deg) / 2,
    }

    # =====================================================
    # B-SPLINE RECONSTRUCTION AND METRICS
    # =====================================================

    # Reconstruct the degraded volume from every fifth Z slice.
    pred_h = bspline_reconstruct(H_deg, 5)
    pred_e = bspline_reconstruct(E_deg, 5)

    # Calculate B-spline metrics against the original ground truth.
    psnr_h_bspline = psnr(H_gt, pred_h)
    ssim_h_bspline = ssim_3d(H_gt, pred_h)
    hfen_h_bspline = hfen_3d(H_gt, pred_h)

    psnr_e_bspline = psnr(E_gt, pred_e)
    ssim_e_bspline = ssim_3d(E_gt, pred_e)
    hfen_e_bspline = hfen_3d(E_gt, pred_e)

    bspline_result = {
        "volume_id": volume_id,
        "psnr_h": psnr_h_bspline,
        "ssim_h": ssim_h_bspline,
        "hfen_h": hfen_h_bspline,
        "psnr_e": psnr_e_bspline,
        "ssim_e": ssim_e_bspline,
        "hfen_e": hfen_e_bspline,
        "psnr_mean": (psnr_h_bspline + psnr_e_bspline) / 2,
        "ssim_mean": (ssim_h_bspline + ssim_e_bspline) / 2,
        "hfen_mean": (hfen_h_bspline + hfen_e_bspline) / 2,
    }

    return degraded_result, bspline_result


# ==========================================================
# MAIN ROUTINE
# ==========================================================


def main():
    """
    Parse command-line arguments and recover missing metric results.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--volume_dir",
        required=True,
        help="Path to the ground-truth HDF5 volumes.",
    )

    parser.add_argument(
        "--volume_dir_out",
        required=True,
        help="Path to the output directory containing the existing CSV files and degraded volumes.",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of parallel worker processes.",
    )

    args = parser.parse_args()

    output_root = Path(args.volume_dir_out)

    # =====================================================
    # DEFINE RESULT FILE PATHS
    # =====================================================

    deg_csv_path = output_root / "results_degraded.csv"
    bspline_csv_path = output_root / "results_bspline.csv"

    # =====================================================
    # LOAD EXISTING METRIC IDS
    # =====================================================

    existing_ids = set()

    if deg_csv_path.exists():
        try:
            df_existing = pd.read_csv(deg_csv_path)
            existing_ids = set(
                df_existing["volume_id"].astype(str).tolist()
            )
            print(
                f"Found {len(existing_ids)} volumes with existing "
                f"degraded metrics."
            )
        except Exception as e:
            print(f"Warning while reading the existing CSV: {e}")

    # =====================================================
    # IDENTIFY VOLUMES REQUIRING RECOVERY
    # =====================================================

    all_volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))
    volumes_to_process = []

    for path in all_volume_paths:
        vol_id = path.stem.replace("_interpolated", "").replace(
            "_full", ""
        )

        # Only process volumes whose metrics are missing and whose
        # degraded HDF5 volume already exists.
        if (
            vol_id not in existing_ids
            and (
                output_root
                / "degraded"
                / f"{vol_id}_degraded.h5"
            ).exists()
        ):
            volumes_to_process.append(path)

    print(
        f"Found {len(volumes_to_process)} volumes requiring "
        f"metric recovery."
    )

    if not volumes_to_process:
        print("No missing metrics found. Everything is up to date!")
        return

    # =====================================================
    # RECOVER METRICS IN PARALLEL
    # =====================================================

    new_deg_results = []
    new_bspline_results = []

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                recover_volume_metrics,
                path,
                args.volume_dir_out,
            ): path
            for path in volumes_to_process
        }

        for future in tqdm(
            futures,
            total=len(volumes_to_process),
            desc="Recovering missing metrics",
        ):
            res_deg, res_bsp = future.result()

            if res_deg and res_bsp:
                new_deg_results.append(res_deg)
                new_bspline_results.append(res_bsp)

    # =====================================================
    # MERGE WITH EXISTING RESULTS
    # =====================================================

    if new_deg_results:
        df_new_deg = pd.DataFrame(new_deg_results)
        df_new_bsp = pd.DataFrame(new_bspline_results)

        if deg_csv_path.exists():
            df_deg_full = pd.concat(
                [pd.read_csv(deg_csv_path), df_new_deg],
                ignore_index=True,
            )
        else:
            df_deg_full = df_new_deg

        if bspline_csv_path.exists():
            df_bsp_full = pd.concat(
                [pd.read_csv(bspline_csv_path), df_new_bsp],
                ignore_index=True,
            )
        else:
            df_bsp_full = df_new_bsp

        # =================================================
        # SAVE UPDATED RESULT TABLES
        # =================================================

        df_deg_full.to_csv(
            output_root / "results_degraded.csv",
            index=False,
        )
        df_deg_full.to_parquet(
            output_root / "results_degraded.parquet",
            index=False,
        )

        df_bsp_full.to_csv(
            output_root / "results_bspline.csv",
            index=False,
        )
        df_bsp_full.to_parquet(
            output_root / "results_bspline.parquet",
            index=False,
        )

        print(
            f"Successfully recovered metrics for "
            f"{len(new_deg_results)} volumes."
        )

    # =====================================================
    # REPORT FINAL RESULT COUNTS
    # =====================================================

    final_deg_path = output_root / "results_degraded.csv"
    final_bsp_path = output_root / "results_bspline.csv"

    deg_count = 0
    bsp_count = 0

    if final_deg_path.exists():
        df_final_deg = pd.read_csv(final_deg_path)
        deg_count = df_final_deg["volume_id"].nunique()

    if final_bsp_path.exists():
        df_final_bsp = pd.read_csv(final_bsp_path)
        bsp_count = df_final_bsp["volume_id"].nunique()

    print("\n" + "=" * 60)
    print("FINAL RESULT SUMMARY")
    print("=" * 60)
    print(f"results_degraded.csv : {deg_count} volumes")
    print(f"results_bspline.csv  : {bsp_count} volumes")
    print("=" * 60)

if __name__ == "__main__":
    main()

#Example command:
#python recover_metrics.py --volume_dir "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full" --volume_dir_out "/media/rishabh/Extreme SSD/Inference_experiments/only_degradation_inpainting" --workers 3