"""
Large-Scale HDF5 Volume Metric Evaluation (PSNR, SSIM, HFEN)

This script computes PSNR, SSIM, and HFEN between a ground truth HDF5 volume 
and multiple reconstructed volumes without loading the entire datasets into memory. 
It evaluates all metrics in a SINGLE PASS over the GT volume's Z-axis to minimize disk I/O.

Usage:
    python evaluate_metrics.py --folder /path/to/reconstruction --chunk_z 18
"""

import argparse
import numpy as np
import h5py
import json
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import gaussian_laplace
import time

# ==========================================
# 1. METRIC ABSTRACTIONS
# ==========================================

def initialize_metrics():
    """
    Initializes and returns a dictionary of accumulators for PSNR, SSIM, and HFEN.
    """
    return {
        "psnr_sum_sq_err": 0.0,
        "psnr_total_pixels": 0,
        "ssim_sum": 0.0,
        "hfen_sum_sq_diff": 0.0,
        "hfen_sum_sq_gt": 0.0
    }

def update_metrics(acc, gt_halo_chunk, gt_lap,pred_halo_chunk, valid_start, valid_end, sigma=1.5, profile=False):
    """
    Updates the metric accumulators for a single prediction chunk against the GT chunk.
    Math and halo logic remain exactly identical to the original implementation.
    """
    # Extract normal chunk (no extra disk I/O required!)
    gt_normal = gt_halo_chunk[valid_start:valid_end]
    pred_normal = pred_halo_chunk[valid_start:valid_end]

    # --- PSNR UPDATE ---
    t0 = time.perf_counter()
    diff = gt_normal - pred_normal
    acc["psnr_sum_sq_err"] += np.sum(diff * diff, dtype=np.float64)
    acc["psnr_total_pixels"] += gt_normal.size
    t1 = time.perf_counter()

    if profile:
        print(f"   PSNR calculation:     {t1-t0:.3f} s")

    # --- SSIM UPDATE ---
    # SSIM is evaluated slice-by-slice along the Z-axis of the normal chunk
    t0 = time.perf_counter()
    for i in range(gt_normal.shape[0]):
        acc["ssim_sum"] += ssim(gt_normal[i], pred_normal[i], data_range=1)
    t1 = time.perf_counter()

    if profile:
        print(f"   SSIM calculation:     {t1-t0:.3f} s")

    # --- HFEN UPDATE ---
    # Apply 3D Laplacian of Gaussian on the full haloed chunk
    t0 = time.perf_counter()
    pred_lap = gaussian_laplace(
        pred_halo_chunk,
        sigma=sigma,
        mode="reflect"
    )
    t1 = time.perf_counter()

    if profile:
        print(f"   Pred gaussian_laplace: {t1-t0:.3f} s")

    # Extract only the valid central region from the filtered chunk
    t0 = time.perf_counter()
    gt_valid = gt_lap[valid_start:valid_end]
    pred_valid = pred_lap[valid_start:valid_end]

    acc["hfen_sum_sq_diff"] += np.sum((gt_valid - pred_valid) ** 2, dtype=np.float64)
    acc["hfen_sum_sq_gt"] += np.sum(gt_valid ** 2, dtype=np.float64)
    t1 = time.perf_counter()

    if profile:
        print(f"   HFEN accumulation:    {t1-t0:.3f} s")

def finalize_metrics(acc, Z):
    """
    Computes and returns the final (PSNR, SSIM, HFEN) scores from the accumulators.
    """
    # Finalize PSNR
    mse = acc["psnr_sum_sq_err"] / acc["psnr_total_pixels"]
    MAX_I = 1.0
    final_psnr = 10 * np.log10((MAX_I ** 2) / (mse + 1e-8))
    
    # Finalize SSIM
    final_ssim = acc["ssim_sum"] / Z
    
    # Finalize HFEN
    final_hfen = np.sqrt(acc["hfen_sum_sq_diff"]) / (np.sqrt(acc["hfen_sum_sq_gt"]) + 1e-8)

    return float(final_psnr), float(final_ssim), float(final_hfen)


# =========================================================
# MAIN PIPELINE
# =========================================================

def main():
    parser = argparse.ArgumentParser(description="Streaming HDF5 Volume Metric Evaluator")

    parser.add_argument("--folder",
                        default="/media/rishabh/SSD_1/XU2024/test/reconstruction",
                        help="Path to the reconstructed volumes HDF5 file.")
    
    parser.add_argument("--chunk_z",
                        type=int,
                        default=18,
                        help="Number of Z-slices to process per chunk for evaluation (default: 18).")
    parser.add_argument("--with_cord",
                        action="store_true",
                        help="Evaluate coordinate-based reconstructions")

    args = parser.parse_args()
    folder = Path(args.folder)

    volume_files = sorted(folder.glob("*.h5"))

    groups = defaultdict(list)

    # Group prediction files by their base volume ID
    for volume_path in volume_files:

        name = volume_path.stem

        if args.with_cord:
            if "_reconstruction_global_with_cord" in name:
                volume_id = name.replace("_reconstruction_global_with_cord", "")
            elif "_reconstruction_local_with_cord" in name:
                volume_id = name.replace("_reconstruction_local_with_cord", "")
            else:
                continue

        else:
            if "_reconstruction_global" in name and "_with_cord" not in name:
                volume_id = name.replace("_reconstruction_global", "")
            elif "_reconstruction_local" in name and "_with_cord" not in name:
                volume_id = name.replace("_reconstruction_local", "")
            else:
                continue

        groups[volume_id].append(volume_path)
    print("\nGrouped reconstruction files:")
    for volume_id, files in groups.items():
        print(f"\nVolume ID: {volume_id}")
        for f in files:
            print(f"   {f.name}")       
    base_dir = folder.parent
    full_dir = base_dir / "full"

    results = []

    for volume_id, files in groups.items():
        full_path = full_dir / f"{volume_id}_normalized.h5"

        if not full_path.exists():
            print(f"GT not found: {full_path}")
            continue

        # Open GT File
        with h5py.File(full_path, "r") as f_gt:
            gt_ds = f_gt["image"]
            Z = gt_ds.shape[0]
            
            sigma = 1.5
            halo = int(np.ceil(4 * sigma))
            
            # Setup trackers and file handles for all predictions of this volume
            pred_handles = {}
            pred_datasets = {}
            accumulators = {}
            
            for volume_path in files:
                f_pred = h5py.File(volume_path, "r")
                pred_handles[volume_path] = f_pred
                pred_datasets[volume_path] = f_pred["image"]
                accumulators[volume_path] = initialize_metrics()

            print(f"\n===== Evaluating Group: {volume_id} =====")
            
            # ==========================================
            # 2. ITERATE OVER Z CHUNKS (OUTER LOOP)
            # ==========================================
            for z_start in tqdm(range(0, Z, args.chunk_z), desc=f"Processing {volume_id}", leave=False):
                z_end = min(Z, z_start + args.chunk_z)
                profile = (z_start == 0)
                if profile:
                    print("\n" + "=" * 70)
                    print("TIMING FIRST CHUNK")
                    print("=" * 70)
                chunk_total_start = time.perf_counter()
                # Calculate read boundaries for the HALO chunk
                read_start = max(0, z_start - halo)
                read_end = min(Z, z_end + halo)

                # Read GT halo chunk ONCE per Z-chunk block
                t0 = time.perf_counter()
                gt_halo_chunk = np.asarray(gt_ds[read_start:read_end], dtype=np.float32)
                t1 = time.perf_counter()
                if profile:
                    print(f"1. Read GT:              {t1-t0:.3f} s")
                t0 = time.perf_counter()
                gt_lap = gaussian_laplace(
                        gt_halo_chunk,
                        sigma=sigma,
                        mode="reflect"
                    )
                t1 = time.perf_counter()

                if profile:
                    print(f"2. GT gaussian_laplace:  {t1-t0:.3f} s")
              
                valid_start = z_start - read_start
                valid_end = valid_start + (z_end - z_start)

                # Process all prediction files for this specific Z-chunk
                for volume_path, pred_ds in pred_datasets.items():
                    if profile:
                        print(f"\n--- Prediction: {volume_path.name} ---")
                    prediction_total_start = time.perf_counter()
                    # Read corresponding prediction halo chunk
                    t0 = time.perf_counter()
                    pred_halo_chunk = np.asarray(pred_ds[read_start:read_end], dtype=np.float32)
                    t1 = time.perf_counter()

                    if profile:
                        print(f"3. Read prediction:      {t1-t0:.3f} s")
                    # Update metrics for this specific prediction
                    t0 = time.perf_counter()
                    update_metrics(
                        accumulators[volume_path], 
                        gt_halo_chunk, 
                        gt_lap, 
                        pred_halo_chunk, 
                        valid_start, 
                        valid_end, 
                        sigma=sigma,
                        profile=profile
                    )
                    t1 = time.perf_counter()

                    if profile:
                        print(f"4. update_metrics:       {t1-t0:.3f} s")                   
                    # Release prediction chunk from memory immediately
                    del pred_halo_chunk
                    prediction_total_end = time.perf_counter()

                    if profile:
                        print(
                            f"   Total prediction:     "
                            f"{prediction_total_end-prediction_total_start:.3f} s"
                        )

                # Release GT chunk from memory before loading the next one
                del gt_halo_chunk
                del gt_lap
                chunk_total_end = time.perf_counter()

                if profile:
                    print("\n" + "-" * 70)
                    print(
                        f"TOTAL FIRST CHUNK: "
                        f"{chunk_total_end-chunk_total_start:.3f} s"
                    )
                    print("=" * 70 + "\n")
            # ==========================================
            # 3. FINALIZE METRICS & CLOSE HANDLES
            # ==========================================
            for volume_path in files:
                psnr, ssim_score, hfen = finalize_metrics(accumulators[volume_path], Z)
                print(f"\nFinished: {volume_path.name}")
                print(f"  PSNR : {psnr:.4f}")
                print(f"  SSIM : {ssim_score:.6f}")
                print(f"  HFEN : {hfen:.6f}")
                
                results.append({
                    "volume": volume_path.stem,
                    "PSNR": psnr,
                    "SSIM": ssim_score,
                    "HFEN": hfen
                })
                
                # Safely close the prediction file handle
                pred_handles[volume_path].close()

    if args.with_cord:
        output_file = Path("mousebrain_results_with_cord.json")
    else:
        output_file = Path("mousebrain_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved metrics to {output_file}")


if __name__ == "__main__":
    main()
#python calculate_mousebrain.py --with_cord --folder "/media/rishabh/Extreme SSD/XU2024/test/reconstruction"
