"""
Large-scale block-wise evaluation of PSNR, SSIM, and HFEN for Mousebrain HDF5 volumes.

Input:
    Ground-truth Mousebrain HDF5 volumes and reconstructed HDF5 volumes.

Output:
    JSON file containing PSNR, SSIM, and HFEN for each reconstruction.

Usage:
    python calculate_mousebrain_chunk.py

    Optional arguments:
        --folder <PATH_TO_RECONSTRUCTION_FOLDER>
        --chunk_z <Z_BLOCK_SIZE>
        --tile_y <Y_TILE_SIZE>
        --tile_x <X_TILE_SIZE>
        --with_cord
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_laplace, uniform_filter
from tqdm import tqdm

# =========================================================
# METRIC ACCUMULATORS
# =========================================================


def initialize_metrics():
    """Initialize accumulators for streaming PSNR, SSIM, and HFEN calculation."""

    return {
        "psnr_sum_sq_err": 0.0,
        "psnr_total_pixels": 0,
        "ssim_sum": 0.0,
        "ssim_pixels": 0,
        "hfen_sum_sq_diff": 0.0,
        "hfen_sum_sq_gt": 0.0,
    }


# =========================================================
# SSIM CALCULATION
# =========================================================


def calculate_ssim_tile_sum(
    gt,
    pred,
    pad_y_top,
    pad_y_bottom,
    pad_x_left,
    pad_x_right,
    is_top_edge,
    is_bottom_edge,
    is_left_edge,
    is_right_edge,
):
    """
    Calculate the SSIM contribution of a 3D tile.

    Args:
        gt: Ground-truth tile including the XY halo.
        pred: Prediction tile including the XY halo.
        pad_y_top: Number of valid-region pixels before the SSIM region along Y.
        pad_y_bottom: Number of valid-region pixels after the SSIM region along Y.
        pad_x_left: Number of valid-region pixels before the SSIM region along X.
        pad_x_right: Number of valid-region pixels after the SSIM region along X.
        is_top_edge: Whether the tile touches the top image boundary.
        is_bottom_edge: Whether the tile touches the bottom image boundary.
        is_left_edge: Whether the tile touches the left image boundary.
        is_right_edge: Whether the tile touches the right image boundary.

    Returns:
        Tuple containing the SSIM sum and number of valid SSIM pixels.
    """

    # Use float32 precision to match the original metric calculation.
    im1 = gt.astype(np.float32, copy=False)
    im2 = pred.astype(np.float32, copy=False)

    win_size = 7
    pad = 3

    K1 = 0.01
    K2 = 0.03
    R = 1.0

    C1 = (K1 * R) ** 2
    C2 = (K2 * R) ** 2

    # Match skimage's sample covariance normalization.
    NP = win_size**2
    cov_norm = NP / (NP - 1)

    # Apply the 7x7 SSIM window independently to each XY slice.
    ux = uniform_filter(im1, size=(1, win_size, win_size), mode="reflect")
    uy = uniform_filter(im2, size=(1, win_size, win_size), mode="reflect")

    uxx = uniform_filter(im1 * im1, size=(1, win_size, win_size), mode="reflect")
    uyy = uniform_filter(im2 * im2, size=(1, win_size, win_size), mode="reflect")
    uxy = uniform_filter(im1 * im2, size=(1, win_size, win_size), mode="reflect")

    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)

    A1 = 2.0 * ux * uy + C1
    A2 = 2.0 * vxy + C2

    B1 = ux * ux + uy * uy + C1
    B2 = vx + vy + C2

    D = B1 * B2
    S = (A1 * A2) / D

    # Remove the SSIM window border while preserving global image boundaries.
    y_start_idx = pad_y_top + (pad if is_top_edge else 0)
    y_stop_idx = S.shape[1] - pad_y_bottom - (pad if is_bottom_edge else 0)
    x_start_idx = pad_x_left + (pad if is_left_edge else 0)
    x_stop_idx = S.shape[2] - pad_x_right - (pad if is_right_edge else 0)

    S_valid = S[:, y_start_idx:y_stop_idx, x_start_idx:x_stop_idx]

    ssim_sum = np.sum(S_valid, dtype=np.float64)
    ssim_pixels = S_valid.size

    return ssim_sum, ssim_pixels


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
    ssim_y_start,
    ssim_y_end,
    ssim_x_start,
    ssim_x_end,
    is_top_edge,
    is_bottom_edge,
    is_left_edge,
    is_right_edge,
    profile=False,
):
    """
    Update PSNR, SSIM, and HFEN accumulators for one 3D tile.

    Args:
        acc: Metric accumulator dictionary.
        gt_tile: Ground-truth tile including the HFEN halo.
        pred_tile: Prediction tile including the HFEN halo.
        valid_z_start: Start of the valid Z region within the tile.
        valid_z_end: End of the valid Z region within the tile.
        valid_y_start: Start of the valid Y region within the tile.
        valid_y_end: End of the valid Y region within the tile.
        valid_x_start: Start of the valid X region within the tile.
        valid_x_end: End of the valid X region within the tile.
        ssim_y_start: Start of the SSIM region within the tile.
        ssim_y_end: End of the SSIM region within the tile.
        ssim_x_start: Start of the SSIM region within the tile.
        ssim_x_end: End of the SSIM region within the tile.
        is_top_edge: Whether the tile touches the top image boundary.
        is_bottom_edge: Whether the tile touches the bottom image boundary.
        is_left_edge: Whether the tile touches the left image boundary.
        is_right_edge: Whether the tile touches the right image boundary.
        profile: Whether to print timing information for each metric.
    """

    # =====================================================
    # CENTRAL VALID REGION
    # =====================================================

    gt_valid = gt_tile[
        valid_z_start:valid_z_end, valid_y_start:valid_y_end, valid_x_start:valid_x_end
    ]

    pred_valid = pred_tile[
        valid_z_start:valid_z_end, valid_y_start:valid_y_end, valid_x_start:valid_x_end
    ]

    # =====================================================
    # PSNR
    # =====================================================

    t0 = time.perf_counter()

    diff = gt_valid - pred_valid

    acc["psnr_sum_sq_err"] += np.sum(diff * diff, dtype=np.float64)
    acc["psnr_total_pixels"] += gt_valid.size

    t1 = time.perf_counter()

    if profile:
        print(f"      PSNR:              " f"{t1 - t0:.3f} s")

    del diff

    # =====================================================
    # SSIM
    # =====================================================

    t0 = time.perf_counter()

    # Extract the valid region together with the 3-pixel XY SSIM halo.
    gt_ssim = gt_tile[
        valid_z_start:valid_z_end, ssim_y_start:ssim_y_end, ssim_x_start:ssim_x_end
    ]

    pred_ssim = pred_tile[
        valid_z_start:valid_z_end, ssim_y_start:ssim_y_end, ssim_x_start:ssim_x_end
    ]

    pad_y_top = valid_y_start - ssim_y_start
    pad_y_bottom = ssim_y_end - valid_y_end
    pad_x_left = valid_x_start - ssim_x_start
    pad_x_right = ssim_x_end - valid_x_end

    ssim_sum, ssim_pixels = calculate_ssim_tile_sum(
        gt_ssim,
        pred_ssim,
        pad_y_top,
        pad_y_bottom,
        pad_x_left,
        pad_x_right,
        is_top_edge,
        is_bottom_edge,
        is_left_edge,
        is_right_edge,
    )

    acc["ssim_sum"] += ssim_sum
    acc["ssim_pixels"] += ssim_pixels

    t1 = time.perf_counter()

    if profile:
        print(f"      SSIM:              " f"{t1 - t0:.3f} s")

    del gt_ssim
    del pred_ssim

    # =====================================================
    # HFEN
    # =====================================================

    t0 = time.perf_counter()

    # Apply the Laplacian-of-Gaussian to the halo region so that
    # the central region matches a full-volume calculation.
    gt_lap = gaussian_laplace(gt_tile, sigma=1.5, mode="reflect")
    pred_lap = gaussian_laplace(pred_tile, sigma=1.5, mode="reflect")

    gt_lap_valid = gt_lap[
        valid_z_start:valid_z_end, valid_y_start:valid_y_end, valid_x_start:valid_x_end
    ]

    pred_lap_valid = pred_lap[
        valid_z_start:valid_z_end, valid_y_start:valid_y_end, valid_x_start:valid_x_end
    ]

    hfen_diff = gt_lap_valid - pred_lap_valid

    acc["hfen_sum_sq_diff"] += np.sum(hfen_diff * hfen_diff, dtype=np.float64)
    acc["hfen_sum_sq_gt"] += np.sum(gt_lap_valid * gt_lap_valid, dtype=np.float64)

    t1 = time.perf_counter()

    if profile:
        print(f"      HFEN:              " f"{t1 - t0:.3f} s")

    del gt_lap
    del pred_lap
    del gt_lap_valid
    del pred_lap_valid
    del hfen_diff


# =========================================================
# FINALIZE METRICS
# =========================================================


def finalize_metrics(acc):
    """Convert accumulated errors into final PSNR, SSIM, and HFEN values."""

    # -----------------------------------------------------
    # PSNR
    # -----------------------------------------------------

    mse = acc["psnr_sum_sq_err"] / acc["psnr_total_pixels"]

    MAX_I = 1.0

    final_psnr = 10.0 * np.log10((MAX_I**2) / (mse + 1e-8))

    # -----------------------------------------------------
    # SSIM
    # -----------------------------------------------------

    final_ssim = acc["ssim_sum"] / acc["ssim_pixels"]

    # -----------------------------------------------------
    # HFEN
    # -----------------------------------------------------

    final_hfen = np.sqrt(acc["hfen_sum_sq_diff"]) / (
        np.sqrt(acc["hfen_sum_sq_gt"]) + 1e-8
    )

    return (float(final_psnr), float(final_ssim), float(final_hfen))


# =========================================================
# MAIN
# =========================================================


def main():
    """Evaluate large HDF5 reconstruction volumes block-wise and save the metrics."""

    parser = argparse.ArgumentParser(
        description="Streaming HDF5 Volume Metric Evaluator"
    )

    parser.add_argument(
        "--folder",
        default="/media/rishabh/Extreme SSD/XU2024/test/reconstruction",
        help="Path to reconstructed HDF5 volumes.",
    )

    parser.add_argument(
        "--chunk_z", type=int, default=512, help="Z block size. Default: 512."
    )

    parser.add_argument(
        "--tile_y", type=int, default=512, help="Y tile size. Default: 512."
    )

    parser.add_argument(
        "--tile_x", type=int, default=512, help="X tile size. Default: 512."
    )

    parser.add_argument(
        "--with_cord",
        action="store_true",
        help="Evaluate coordinate-based reconstructions.",
    )

    args = parser.parse_args()

    folder = Path(args.folder)

    # =====================================================
    # FIND RECONSTRUCTION FILES
    # =====================================================

    volume_files = sorted(folder.glob("*.h5"))

    groups = defaultdict(list)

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

    # =====================================================
    # PRINT GROUPS
    # =====================================================

    print("\nGrouped reconstruction files:")

    for volume_id, files in groups.items():
        print(f"\nVolume ID: {volume_id}")

        for f in files:
            print(f"   {f.name}")

    # =====================================================
    # DIRECTORIES
    # =====================================================

    base_dir = folder.parent
    full_dir = base_dir / "full"

    results = []

    # =====================================================
    # PROCESS EACH VOLUME
    # =====================================================

    for volume_id, files in groups.items():
        full_path = full_dir / f"{volume_id}_normalized.h5"

        if not full_path.exists():
            print(f"GT not found: {full_path}")
            continue

        # =================================================
        # OPEN GROUND TRUTH
        # =================================================

        with h5py.File(full_path, "r") as f_gt:
            gt_ds = f_gt["image"]

            Z, Y, X = gt_ds.shape

            print(f"\nGT shape: " f"{Z} x {Y} x {X}")

            # Calculate the Gaussian Laplacian halo required for sigma=1.5.
            sigma = 1.5
            halo = int(np.ceil(4 * sigma))

            print(f"HFEN halo: {halo}")

            print(
                f"Evaluation blocks: "
                f"Z={args.chunk_z}, "
                f"Y={args.tile_y}, "
                f"X={args.tile_x}"
            )

            # =================================================
            # OPEN PREDICTIONS
            # =================================================

            pred_handles = {}
            pred_datasets = {}
            accumulators = {}

            for volume_path in files:
                f_pred = h5py.File(volume_path, "r")

                pred_handles[volume_path] = f_pred
                pred_datasets[volume_path] = f_pred["image"]
                accumulators[volume_path] = initialize_metrics()

            print(f"\n===== Evaluating Group: " f"{volume_id} =====")

            # =================================================
            # Z BLOCKS
            # =================================================

            z_ranges = list(range(0, Z, args.chunk_z))

            for z_start in tqdm(z_ranges, desc=f"Processing {volume_id}"):
                z_end = min(Z, z_start + args.chunk_z)

                # Add the HFEN halo to the Z read range.
                z_read_start = max(0, z_start - halo)
                z_read_end = min(Z, z_end + halo)

                valid_z_start = z_start - z_read_start
                valid_z_end = valid_z_start + (z_end - z_start)

                # =================================================
                # Y TILES
                # =================================================

                for y_start in range(0, Y, args.tile_y):
                    y_end = min(Y, y_start + args.tile_y)

                    y_read_start = max(0, y_start - halo)
                    y_read_end = min(Y, y_end + halo)

                    valid_y_start = y_start - y_read_start
                    valid_y_end = valid_y_start + (y_end - y_start)

                    # SSIM requires a 3-pixel XY halo because of its 7x7 window.
                    ssim_halo = 3

                    ssim_y_read_start = max(0, y_start - ssim_halo)
                    ssim_y_read_end = min(Y, y_end + ssim_halo)

                    ssim_y_start = ssim_y_read_start - y_read_start
                    ssim_y_end = ssim_y_read_end - y_read_start

                    is_top_edge = y_start == 0
                    is_bottom_edge = y_end == Y

                    # =================================================
                    # X TILES
                    # =================================================

                    for x_start in range(0, X, args.tile_x):
                        x_end = min(X, x_start + args.tile_x)

                        x_read_start = max(0, x_start - halo)
                        x_read_end = min(X, x_end + halo)

                        valid_x_start = x_start - x_read_start
                        valid_x_end = valid_x_start + (x_end - x_start)

                        ssim_x_read_start = max(0, x_start - ssim_halo)
                        ssim_x_read_end = min(X, x_end + ssim_halo)

                        ssim_x_start = ssim_x_read_start - x_read_start
                        ssim_x_end = ssim_x_read_end - x_read_start

                        is_left_edge = x_start == 0
                        is_right_edge = x_end == X

                        # =================================================
                        # READ GROUND-TRUTH TILE
                        # =================================================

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

                        t1 = time.perf_counter()

                        if profile:
                            print(f"1. Read GT tile: " f"{t1 - t0:.3f} s")

                        # =================================================
                        # PROCESS EACH PREDICTION
                        # =================================================

                        for volume_path, pred_ds in pred_datasets.items():
                            if profile:
                                print(f"\nPrediction: " f"{volume_path.name}")

                            t_prediction = time.perf_counter()

                            # Read the corresponding prediction tile.
                            t0 = time.perf_counter()

                            pred_tile = np.asarray(
                                pred_ds[
                                    z_read_start:z_read_end,
                                    y_read_start:y_read_end,
                                    x_read_start:x_read_end,
                                ],
                                dtype=np.float32,
                            )

                            t1 = time.perf_counter()

                            if profile:
                                print(f"2. Read prediction: " f"{t1 - t0:.3f} s")

                            # Update the streaming metric accumulators.
                            t0 = time.perf_counter()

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
                                ssim_y_start,
                                ssim_y_end,
                                ssim_x_start,
                                ssim_x_end,
                                is_top_edge,
                                is_bottom_edge,
                                is_left_edge,
                                is_right_edge,
                                profile=profile,
                            )

                            t1 = time.perf_counter()

                            if profile:
                                print(f"3. Metrics: " f"{t1 - t0:.3f} s")

                            del pred_tile

                            t_prediction_end = time.perf_counter()

                            if profile:
                                print(
                                    f"4. Total prediction: "
                                    f"{t_prediction_end - t_prediction:.3f} s"
                                )

                        del gt_tile

                        t_total_end = time.perf_counter()

                        if profile:
                            print("\n" + "-" * 70)
                            print(
                                f"TOTAL FIRST TILE: " f"{t_total_end - t_total:.3f} s"
                            )
                            print("=" * 70)

            # =================================================
            # FINALIZE
            # =================================================

            for volume_path in files:

                psnr, ssim_score, hfen = finalize_metrics(accumulators[volume_path])

                print(f"\nFinished: " f"{volume_path.name}")
                print(f"  PSNR : {psnr:.4f}")
                print(f"  SSIM : {ssim_score:.6f}")
                print(f"  HFEN : {hfen:.6f}")

                results.append(
                    {
                        "volume": volume_path.stem,
                        "PSNR": psnr,
                        "SSIM": ssim_score,
                        "HFEN": hfen,
                    }
                )

                pred_handles[volume_path].close()

    # =====================================================
    # SAVE RESULTS
    # =====================================================

    if args.with_cord:
        output_file = Path("mousebrain_results_with_cord.json")
    else:
        output_file = Path("mousebrain_results.json")

    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved metrics to " f"{output_file}")


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()

# Example commands:
"""python a.py \
    --with_cord \
    --folder "/media/rishabh/Extreme SSD/XU2024/test/reconstruction" \
    --chunk_z 512 \
    --tile_y 512 \
    --tile_x 512"""
