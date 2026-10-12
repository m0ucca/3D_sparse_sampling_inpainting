"""
Large-scale block-wise evaluation of HFEN for Mousebrain HDF5 volumes.

Input:
    A single Ground-truth HDF5 volume (passed via --gt) and a folder 
    containing reconstructed HDF5 volumes (passed via --folder). 
    All .h5 files in the folder will be evaluated against the GT.

Output:
    JSON file containing HFEN for each reconstruction.

Usage:
    python calculate_mousebrain_chunk_hfen_only.py --gt /path/to/gt.h5 --folder /path/to/reconstructions
"""

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_laplace
from tqdm import tqdm

# =========================================================
# METRIC ACCUMULATORS
# =========================================================


def initialize_metrics():
    """Initialize accumulators for streaming HFEN calculation."""
    return {
        "hfen_sum_sq_diff": 0.0,
        "hfen_sum_sq_gt": 0.0,
    }


# =========================================================
# UPDATE TILE METRICS
# =========================================================


def update_metrics(
    acc,
    gt_tile,
    pred_tile,
    valid_z_start,
    valid_z_end,
    valid_y_start,
    valid_y_end,
    valid_x_start,
    valid_x_end,
    sigmas,
    profile=False,
):
    """
    Update HFEN accumulators for one 3D tile using an anisotropic sigma.
    """
    t0 = time.perf_counter()

    # Apply the Laplacian-of-Gaussian with anisotropic sigmas (Z, Y, X)
    gt_lap = gaussian_laplace(gt_tile, sigma=sigmas, mode="reflect")
    pred_lap = gaussian_laplace(pred_tile, sigma=sigmas, mode="reflect")

    # Extract the valid central region (ignoring the padding/halo)
    gt_lap_valid = gt_lap[
        valid_z_start:valid_z_end, valid_y_start:valid_y_end, valid_x_start:valid_x_end
    ]

    pred_lap_valid = pred_lap[
        valid_z_start:valid_z_end, valid_y_start:valid_y_end, valid_x_start:valid_x_end
    ]

    hfen_diff = gt_lap_valid - pred_lap_valid

    acc["hfen_sum_sq_diff"] += np.sum(hfen_diff * hfen_diff, dtype=np.float64)
    acc["hfen_sum_sq_gt"] += np.sum(gt_lap_valid * gt_lap_valid, dtype=np.float64)

    if profile:
        t1 = time.perf_counter()
        print(f"      HFEN:              {t1 - t0:.3f} s")


# =========================================================
# FINALIZE METRICS
# =========================================================


def finalize_metrics(acc):
    """Convert accumulated errors into final HFEN value."""
    final_hfen = np.sqrt(acc["hfen_sum_sq_diff"]) / (
        np.sqrt(acc["hfen_sum_sq_gt"]) + 1e-8
    )
    return float(final_hfen)

def save_checkpoint(accumulators, checkpoint_file, block_idx, y_start, x_start, tile_counter):
    checkpoint = {
        "block_idx": block_idx,
        "y_start": y_start,
        "x_start": x_start,
        "tile_counter": tile_counter,
        "volumes": {}
    }

    for volume_path, acc in accumulators.items():
        checkpoint["volumes"][volume_path.name] = {
            "hfen_sum_sq_diff": acc["hfen_sum_sq_diff"],
            "hfen_sum_sq_gt": acc["hfen_sum_sq_gt"],
        }

    with open(checkpoint_file, "w") as f:
        json.dump(checkpoint, f, indent=4)

    print(
        f"\nCheckpoint saved "
        f"(block={block_idx}, y={y_start}, x={x_start}, tiles={tile_counter})"
    )
# =========================================================
# MAIN
# =========================================================


def main():
    parser = argparse.ArgumentParser(
        description="Streaming HDF5 Volume Metric Evaluator (HFEN Only - Anisotropic)"
    )

    parser.add_argument(
        "--gt",
        default="/media/rishabh/Extreme SSD/XU2024/test/full/M271_MoE_P620_normalized.h5",
    )

    parser.add_argument(
        "--folder",
        default="/media/rishabh/Extreme SSD/XU2024/test/reconstruction",
    )

    parser.add_argument(
        "--chunk_z", type=int, default=512, help="Z block size. Default: 512."
    )

    parser.add_argument(
        "--tile_y", type=int, default=1024, help="Y tile size. Default: 1024."
    )

    parser.add_argument(
        "--tile_x", type=int, default=1024, help="X tile size. Default: 1024."
    )

    args = parser.parse_args()
    
    gt_path = Path(args.gt)
    folder = Path(args.folder)

    if not gt_path.exists():
        print(f"Error: Ground Truth file not found at {gt_path}")
        return

    if not folder.exists() or not folder.is_dir():
        print(f"Error: Reconstruction folder not found at {folder}")
        return

    volume_files = [f for f in sorted(folder.glob("*.h5")) if f.resolve() != gt_path.resolve()]

    if not volume_files:
        print(f"No reconstruction .h5 files found in {folder}")
        return

    print(f"\nGround Truth: {gt_path.name}")
    print("\nReconstruction files to evaluate:")
    for f in volume_files:
        print(f"   {f.name}")

    results = []

    with h5py.File(gt_path, "r") as f_gt:
        gt_ds = f_gt["image"]
        Z, Y, X = gt_ds.shape

        print(f"\nGT shape: {Z} x {Y} x {X}")

        # =====================================================
        # ANISOTROPIC SIGMA & HALO CALCULATION
        # =====================================================
        # Physical resolutions
        res_xy = 1.152  # micrometers
        res_z = 5.0     # micrometers

        # Base sigma for X and Y in voxels
        sigma_xy = 1.5

        # Equivalent physical size: 1.5 voxels * 1.152 um = 1.728 um
        # Convert physical size back to Z voxels: 1.728 um / 5.0 um = 0.3456 voxels
        sigma_z = sigma_xy * (res_xy / res_z)

        sigmas = (sigma_z, sigma_xy, sigma_xy)

        # Calculate halo (padding) independently for each axis based on its sigma
        halo_z = int(np.ceil(4 * sigma_z))
        halo_y = int(np.ceil(4 * sigma_xy))
        halo_x = int(np.ceil(4 * sigma_xy))

        print(f"Anisotropic Sigmas (Z, Y, X): {sigmas}")
        print(f"Anisotropic Halos (Z, Y, X): ({halo_z}, {halo_y}, {halo_x})")
        print(f"Evaluation blocks: Z={args.chunk_z}, Y={args.tile_y}, X={args.tile_x}")

        pred_handles = {}
        pred_datasets = {}
        accumulators = {}

        for volume_path in volume_files:
            f_pred = h5py.File(volume_path, "r")
            pred_handles[volume_path] = f_pred
            pred_datasets[volume_path] = f_pred["image"]
            accumulators[volume_path] = initialize_metrics()
        checkpoint_file = Path("mousebrain_hfen_checkpoint.json")

        # =====================================================
        # RESUME FROM CHECKPOINT
        # =====================================================

        resume = False
        resume_z = None
        resume_y = None
        resume_x = None
        tile_counter = 0

        if checkpoint_file.exists():
            print(f"\nFound checkpoint: {checkpoint_file}")

            with open(checkpoint_file, "r") as f:
                checkpoint = json.load(f)

            resume_z = checkpoint["block_idx"]
            resume_y = checkpoint["y_start"]
            resume_x = checkpoint["x_start"]
            tile_counter = checkpoint["tile_counter"]

            # Restore accumulated HFEN values
            for volume_path in volume_files:
                volume_name = volume_path.name

                if volume_name in checkpoint["volumes"]:
                    accumulators[volume_path]["hfen_sum_sq_diff"] = (
                        checkpoint["volumes"][volume_name]["hfen_sum_sq_diff"]
                    )

                    accumulators[volume_path]["hfen_sum_sq_gt"] = (
                        checkpoint["volumes"][volume_name]["hfen_sum_sq_gt"]
                    )

            resume = True

            print(
                f"Resuming after tile {tile_counter}: "
                f"z={resume_z}, y={resume_y}, x={resume_x}"
            )

        print(f"\n===== Evaluating against GT =====")

        z_ranges = list(range(0, Z, args.chunk_z))
        for z_start in tqdm(z_ranges, desc="Processing Blocks"):
            z_end = min(Z, z_start + args.chunk_z)

            # Use Z-specific halo
            z_read_start = max(0, z_start - halo_z)
            z_read_end = min(Z, z_end + halo_z)

            valid_z_start = z_start - z_read_start
            valid_z_end = valid_z_start + (z_end - z_start)

            for y_start in range(0, Y, args.tile_y):
                y_end = min(Y, y_start + args.tile_y)

                # Use Y-specific halo
                y_read_start = max(0, y_start - halo_y)
                y_read_end = min(Y, y_end + halo_y)

                valid_y_start = y_start - y_read_start
                valid_y_end = valid_y_start + (y_end - y_start)

                for x_start in range(0, X, args.tile_x):
                    x_end = min(X, x_start + args.tile_x)

                    # Skip tiles that were already processed
                    if resume:
                        if z_start < resume_z:
                            continue

                        if z_start == resume_z and y_start < resume_y:
                            continue

                        if (
                            z_start == resume_z
                            and y_start == resume_y
                            and x_start <= resume_x
                        ):
                            continue

                    # Use X-specific halo
                    x_read_start = max(0, x_start - halo_x)
                    x_read_end = min(X, x_end + halo_x)

                    valid_x_start = x_start - x_read_start
                    valid_x_end = valid_x_start + (x_end - x_start)

                    profile = z_start == 0 and y_start == 0 and x_start == 0

                    if profile:
                        print("\n" + "=" * 70)
                        print("TIMING FIRST TILE")
                        print("=" * 70)

                    t_total = time.perf_counter()
                    t0 = time.perf_counter()

                    gt_tile = np.asarray(
                        gt_ds[
                            z_read_start:z_read_end,
                            y_read_start:y_read_end,
                            x_read_start:x_read_end,
                        ],
                        dtype=np.float32,
                    )

                    if profile:
                        t1 = time.perf_counter()
                        print(f"1. Read GT tile: {t1 - t0:.3f} s")

                    for volume_path, pred_ds in pred_datasets.items():
                        if profile:
                            print(f"\nPrediction: {volume_path.name}")

                        t_prediction = time.perf_counter()
                        t0 = time.perf_counter()

                        pred_tile = np.asarray(
                            pred_ds[
                                z_read_start:z_read_end,
                                y_read_start:y_read_end,
                                x_read_start:x_read_end,
                            ],
                            dtype=np.float32,
                        )

                        if profile:
                            t1 = time.perf_counter()
                            print(f"2. Read prediction: {t1 - t0:.3f} s")

                        update_metrics(
                            accumulators[volume_path],
                            gt_tile,
                            pred_tile,
                            valid_z_start,
                            valid_z_end,
                            valid_y_start,
                            valid_y_end,
                            valid_x_start,
                            valid_x_end,
                            sigmas=sigmas,     # <--- Pass the anisotropic sigmas here
                            profile=profile,
                        )
                        if profile:
                            t_prediction_end = time.perf_counter()
                            print(f"4. Total prediction: {t_prediction_end - t_prediction:.3f} s")

                    if profile:
                        t_total_end = time.perf_counter()
                        print("\n" + "-" * 70)
                        print(f"TOTAL FIRST TILE: {t_total_end - t_total:.3f} s")
                        print("=" * 70)
                    tile_counter += 1

                    if tile_counter % 5 == 0:
                        save_checkpoint(
                            accumulators,
                            checkpoint_file,
                            z_start,
                            y_start,
                            x_start,
                            tile_counter,
                        )

        for volume_path in volume_files:
            hfen = finalize_metrics(accumulators[volume_path])

            print(f"\nFinished: {volume_path.name}")
            print(f"  HFEN : {hfen:.6f}")

            results.append(
                {
                    "volume": volume_path.stem,
                    "HFEN": hfen,
                }
            )

            pred_handles[volume_path].close()

    output_file = Path("mousebrain_results_hfen_only.json")

    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved metrics to {output_file}")


if __name__ == "__main__":
    main()