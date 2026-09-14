"""
Large-scale HDF5 volume metric evaluation using PSNR, SSIM, and HFEN z chunk wise for mousebrain.

Main stages:
1. Group reconstructed volumes by their base volume ID.
2. Load the corresponding ground-truth volume.
3. Process the volumes in Z-axis chunks with a halo for HFEN.
4. Accumulate PSNR, SSIM, and HFEN metrics for each reconstruction.
5. Save the final metrics as a JSON file.

Input:
    HDF5 ground-truth and reconstructed volumes containing an "image" dataset.

Output:
    JSON file containing PSNR, SSIM, and HFEN results for each reconstruction.

Usage:
    python calculate_mousebrain.py --folder <PATH_TO_RECONSTRUCTION> \
        --chunk_z <NUMBER_OF_Z_SLICES>

    Optional arguments:
        --folder <PATH_TO_RECONSTRUCTION>
        --chunk_z <NUMBER_OF_Z_SLICES>
        --with_cord
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

# =========================================================
# METRIC ABSTRACTIONS
# =========================================================


def initialize_metrics():
    """Initialize accumulators for PSNR, SSIM, and HFEN."""
    return {
        "psnr_sum_sq_err": 0.0,
        "psnr_total_pixels": 0,
        "ssim_sum": 0.0,
        "hfen_sum_sq_diff": 0.0,
        "hfen_sum_sq_gt": 0.0,
    }


def update_metrics(
    acc,
    gt_halo_chunk,
    gt_lap,
    pred_halo_chunk,
    valid_start,
    valid_end,
    sigma=1.5,
    profile=False,
):
    """Update the metric accumulators for a single prediction chunk."""
    # Extract the valid central region from the haloed chunks.
    gt_normal = gt_halo_chunk[valid_start:valid_end]
    pred_normal = pred_halo_chunk[valid_start:valid_end]

    # Accumulate the sum of squared errors used for PSNR.
    t0 = time.perf_counter()
    diff = gt_normal - pred_normal
    acc["psnr_sum_sq_err"] += np.sum(diff * diff, dtype=np.float64)
    acc["psnr_total_pixels"] += gt_normal.size
    t1 = time.perf_counter()

    if profile:
        print(f"   PSNR calculation:     {t1-t0:.3f} s")

    # Compute SSIM independently for each Z-slice.
    t0 = time.perf_counter()
    for i in range(gt_normal.shape[0]):
        acc["ssim_sum"] += ssim(gt_normal[i], pred_normal[i], data_range=1)
    t1 = time.perf_counter()

    if profile:
        print(f"   SSIM calculation:     {t1-t0:.3f} s")

    # Apply the 3D Laplacian of Gaussian to the full haloed chunk.
    t0 = time.perf_counter()
    pred_lap = gaussian_laplace(pred_halo_chunk, sigma=sigma, mode="reflect")
    t1 = time.perf_counter()

    if profile:
        print(f"   Pred gaussian_laplace: {t1-t0:.3f} s")

    # Accumulate HFEN over the valid central region.
    t0 = time.perf_counter()
    gt_valid = gt_lap[valid_start:valid_end]
    pred_valid = pred_lap[valid_start:valid_end]

    acc["hfen_sum_sq_diff"] += np.sum((gt_valid - pred_valid) ** 2, dtype=np.float64)
    acc["hfen_sum_sq_gt"] += np.sum(gt_valid**2, dtype=np.float64)
    t1 = time.perf_counter()

    if profile:
        print(f"   HFEN accumulation:    {t1-t0:.3f} s")


def finalize_metrics(acc, Z):
    """Compute the final PSNR, SSIM, and HFEN scores."""
    # Finalize PSNR.
    mse = acc["psnr_sum_sq_err"] / acc["psnr_total_pixels"]
    MAX_I = 1.0
    final_psnr = 10 * np.log10((MAX_I**2) / (mse + 1e-8))

    # Average the slice-wise SSIM scores over the full Z-axis.
    final_ssim = acc["ssim_sum"] / Z

    # Finalize HFEN from the accumulated filtered differences.
    final_hfen = np.sqrt(acc["hfen_sum_sq_diff"]) / (
        np.sqrt(acc["hfen_sum_sq_gt"]) + 1e-8
    )

    return float(final_psnr), float(final_ssim), float(final_hfen)


# =========================================================
# MAIN PIPELINE
# =========================================================


def main():
    """Evaluate reconstructed volumes and save the resulting metrics."""
    parser = argparse.ArgumentParser(
        description="Streaming HDF5 Volume Metric Evaluator"
    )

    parser.add_argument(
        "--folder",
        default="/media/rishabh/SSD_1/XU2024/test/reconstruction",
        help="Path to the reconstructed volumes HDF5 file.",
    )

    parser.add_argument(
        "--chunk_z",
        type=int,
        default=18,
        help="Number of Z-slices to process per chunk for evaluation (default: 18).",
    )
    parser.add_argument(
        "--with_cord",
        action="store_true",
        help="Evaluate coordinate-based reconstructions",
    )

    args = parser.parse_args()
    folder = Path(args.folder)

    volume_files = sorted(folder.glob("*.h5"))

    groups = defaultdict(list)

    # Group prediction files by their base volume ID.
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

        # Open the ground-truth volume for the current reconstruction group.
        with h5py.File(full_path, "r") as f_gt:
            gt_ds = f_gt["image"]
            Z = gt_ds.shape[0]

            # Define the LoG scale and corresponding Z-axis halo.
            sigma = 1.5
            halo = int(np.ceil(4 * sigma))

            # Initialize file handles and metric accumulators for all predictions.
            pred_handles = {}
            pred_datasets = {}
            accumulators = {}

            for volume_path in files:
                f_pred = h5py.File(volume_path, "r")
                pred_handles[volume_path] = f_pred
                pred_datasets[volume_path] = f_pred["image"]
                accumulators[volume_path] = initialize_metrics()

            print(f"\n===== Evaluating Group: {volume_id} =====")

            # =========================================================
            # ITERATE OVER Z CHUNKS
            # =========================================================
            for z_start in tqdm(
                range(0, Z, args.chunk_z), desc=f"Processing {volume_id}", leave=False
            ):
                z_end = min(Z, z_start + args.chunk_z)
                profile = z_start == 0
                if profile:
                    print("\n" + "=" * 70)
                    print("TIMING FIRST CHUNK")
                    print("=" * 70)
                chunk_total_start = time.perf_counter()

                # Calculate the read boundaries including the HFEN halo.
                read_start = max(0, z_start - halo)
                read_end = min(Z, z_end + halo)

                # Read the ground-truth halo chunk once for all predictions.
                t0 = time.perf_counter()
                gt_halo_chunk = np.asarray(gt_ds[read_start:read_end], dtype=np.float32)
                t1 = time.perf_counter()
                if profile:
                    print(f"1. Read GT:              {t1-t0:.3f} s")

                # Compute the ground-truth LoG once for the current chunk.
                t0 = time.perf_counter()
                gt_lap = gaussian_laplace(gt_halo_chunk, sigma=sigma, mode="reflect")
                t1 = time.perf_counter()

                if profile:
                    print(f"2. GT gaussian_laplace:  {t1-t0:.3f} s")

                valid_start = z_start - read_start
                valid_end = valid_start + (z_end - z_start)

                # Process all prediction files for the current Z-axis chunk.
                for volume_path, pred_ds in pred_datasets.items():
                    if profile:
                        print(f"\n--- Prediction: {volume_path.name} ---")
                    prediction_total_start = time.perf_counter()

                    # Read the corresponding prediction halo chunk.
                    t0 = time.perf_counter()
                    pred_halo_chunk = np.asarray(
                        pred_ds[read_start:read_end], dtype=np.float32
                    )
                    t1 = time.perf_counter()

                    if profile:
                        print(f"3. Read prediction:      {t1-t0:.3f} s")

                    # Update the metrics for the current prediction chunk.
                    t0 = time.perf_counter()
                    update_metrics(
                        accumulators[volume_path],
                        gt_halo_chunk,
                        gt_lap,
                        pred_halo_chunk,
                        valid_start,
                        valid_end,
                        sigma=sigma,
                        profile=profile,
                    )
                    t1 = time.perf_counter()

                    if profile:
                        print(f"4. update_metrics:       {t1-t0:.3f} s")

                    # Release the prediction chunk before loading the next one.
                    del pred_halo_chunk
                    prediction_total_end = time.perf_counter()

                    if profile:
                        print(
                            f"   Total prediction:     "
                            f"{prediction_total_end-prediction_total_start:.3f} s"
                        )

                # Release the ground-truth chunk before loading the next one.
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

            # =========================================================
            # FINALIZE METRICS AND CLOSE FILES
            # =========================================================
            for volume_path in files:
                psnr, ssim_score, hfen = finalize_metrics(accumulators[volume_path], Z)
                print(f"\nFinished: {volume_path.name}")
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

                # Close the prediction file after evaluation is complete.
                pred_handles[volume_path].close()

    # Select the output filename based on the reconstruction type.
    if args.with_cord:
        output_file = Path("mousebrain_results_with_cord.json")
    else:
        output_file = Path("mousebrain_results.json")
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\nSaved metrics to {output_file}")


if __name__ == "__main__":
    main()


# Example command:
# python calculate_mousebrain.py --with_cord --folder "/media/rishabh/Extreme SSD/XU2024/test/reconstruction"
