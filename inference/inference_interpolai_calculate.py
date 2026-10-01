
#!/usr/bin/env python3
"""
InterpolAI sparse-slice reconstruction and evaluation for 3D H&E volumes.

Main stages:
1. Load the original ground-truth H and E volumes from HDF5 files.
2. Create sparse H and E volumes by retaining every nth z-slice.
3. Run pretrained InterpolAI on the sparse H and E volumes.
4. Reconstruct the missing z-slices while keeping observed slices unchanged.
5. Compare the reconstructed volumes with the original ground-truth volumes.
6. Calculate PSNR, SSIM, and HFEN metrics.
7. Save per-volume results and summary statistics.

Input:
    Ground-truth HDF5 volumes containing H and E datasets.

Output:
    Per-volume CSV/Parquet results and a JSON summary of evaluation metrics.

Usage:
    python inference_interpolAI_calculate_all_volumes.py

    Optional arguments:
        --volume_dir <PATH_TO_GROUND_TRUTH_VOLUMES>
        --volume_dir_out <PATH_TO_OUTPUT>
        --sparse_step <SPARSE_SAMPLING_STEP>
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm
import os



# =========================================================
# INTERPOLAI INFERENCE
# =========================================================
import numpy as np
import tensorflow as tf
from tqdm import tqdm

def pad_and_tile_image(image: np.ndarray, tile_size: tuple):
    """Erwartet image der Form (H, W, C)."""
    h, w, _ = image.shape
    tile_height, tile_width = tile_size
    
    pad_h = (tile_height - h % tile_height) % tile_height
    pad_w = (tile_width - w % tile_width) % tile_width
    
    padded_image = np.pad(image, pad_width=[(0, pad_h), (0, pad_w), (0, 0)], mode='constant', constant_values=0)
    padded_height, padded_width, _ = padded_image.shape
    
    tiled_array = padded_image.reshape(padded_height // tile_height,
                                       tile_height,
                                       padded_width // tile_width,
                                       tile_width,
                                       -1)
    tiled_array = tiled_array.swapaxes(1, 2)
    return tiled_array, (pad_h, pad_w)

def stitch_tiles(tiles: np.ndarray, pad_h: int, pad_w: int, tile_size: tuple):
    tile_height, tile_width = tile_size
    tile_rows, tile_cols, _, _, _ = tiles.shape
    
    stitched_image = tiles.swapaxes(1, 2).reshape(tile_rows * tile_height, tile_cols * tile_width, -1)
    
    if pad_h > 0 or pad_w > 0:
        stitched_image = stitched_image[:-pad_h or None, :-pad_w or None]

    return stitched_image

def run_interpolai(gt_volume, sparse_step, model, volume_id, channel):
    """
    Run InterpolAI directly on the dense volume while using
    every nth z-slice as an observed slice.

    Args:
        gt_volume: Ground-truth 3D volume with shape (Z, Y, X).
        sparse_step: Sampling interval along the z-axis.
        model: Loaded InterpolAI model.

    Returns:
        Reconstructed 3D volume with shape (Z, Y, X).
    """

    z_max, y_max, x_max = gt_volume.shape

    tile_size = (y_max, x_max)

    reconstructed = np.zeros_like(
        gt_volume,
        dtype=np.float32,
    )
    
    # number of missing lsices between to slices
    skip_num = sparse_step - 1
    times = np.linspace(0, 1, skip_num + 2)[1:-1]
    
    # iterate over all slices 
    for z in tqdm(
        range(0, z_max - sparse_step, sparse_step),
        desc=f"{volume_id} | {channel}",
        unit="interval",
        leave=True,
    ):
        # 1. add orginial slices in recosntructed volume 
        slice0 = gt_volume[z]
        slice1 = gt_volume[z + sparse_step]
        reconstructed[z] = slice0
        reconstructed[z + sparse_step] = slice1
        
        # 2. add channel dimnesions (H, W) -> (H, W, 3)
        image1 = np.repeat(
            slice0[..., None],
            3,
            axis=-1,
        )

        image2 = np.repeat(
            slice1[..., None],
            3,
            axis=-1,
        )
        
        # 3. check if tiling is needed
        if (
                image1.shape[0] > tile_size[0]
                or image1.shape[1] > tile_size[1]
                or image2.shape[0] > tile_size[0]
                or image2.shape[1] > tile_size[1]
            ):
            tiles1, (pad_h, pad_w) = pad_and_tile_image(image1, tile_size)
            tiles2, _ = pad_and_tile_image(image2, tile_size)
            tile_rows, tile_cols, tile_height, tile_width, num_channels = tiles1.shape
            
            for idx, time_value in enumerate(times):
                tiles_dict = []
                for tile_row in range(tile_rows):
                    for tile_col in range(tile_cols):
                        tile1 = tiles1[tile_row, tile_col]
                        tile2 = tiles2[tile_row, tile_col]
                        
                        input_data = {
                            'time': np.array([[time_value]], dtype=np.float32),
                            'x0': np.expand_dims(tile1, axis=0),
                            'x1': np.expand_dims(tile2, axis=0)
                        }
                        
                        mid_frame = model(input_data)
                        generated_tile = mid_frame['image'][0].numpy()
                        # keep as float
                        tiles_dict.append(generated_tile)
                
                interpolated_tiles_np = np.array(tiles_dict).reshape(tile_rows, tile_cols, tile_height, tile_width, num_channels)
                stitched_image = stitch_tiles(interpolated_tiles_np, pad_h, pad_w, tile_size)
                
                # Convert the model output from pseudo-RGB to a single-channel image by averaging the three output channels.
                reconstructed[z + 1 + idx] = np.mean(
                    stitched_image,
                    axis=-1,
                )
                
        else:
            # without tiling 
            for idx, time_value in enumerate(times):
                input_data = {
                    'time': np.array([[time_value]], dtype=np.float32),
                    'x0': np.expand_dims(image1, axis=0),
                    'x1': np.expand_dims(image2, axis=0)
                }
                mid_frame = model(input_data)
                generated_image = mid_frame['image'][0].numpy()
                
               # Convert the model output from pseudo-RGB to a single-channel image by averaging the three output channels.
                reconstructed[z + 1 + idx] = np.mean(
                generated_image,
                axis=-1,
            )

    # Extrapolate remaining slices after the last observed slice.
    last_observed_z = ((z_max - 1) // sparse_step) * sparse_step

    if last_observed_z < z_max - 1:
        previous_observed_z = last_observed_z - sparse_step

        slice0 = gt_volume[previous_observed_z]
        slice1 = gt_volume[last_observed_z]

        image1 = np.repeat(
            slice0[..., None],
            3,
            axis=-1,
        )

        image2 = np.repeat(
            slice1[..., None],
            3,
            axis=-1,
        )

        remaining_slices = range(last_observed_z + 1, z_max)

        for z in remaining_slices:
            time_value = (z - previous_observed_z) / sparse_step

            input_data = {
                'time': np.array([[time_value]], dtype=np.float32),
                'x0': np.expand_dims(image1, axis=0),
                'x1': np.expand_dims(image2, axis=0),
            }

            mid_frame = model(input_data)
            generated_image = mid_frame['image'][0].numpy()

            reconstructed[z] = np.mean(
                generated_image,
                axis=-1,
            )

    return reconstructed


# =========================================================
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    """
    Calculate the Peak Signal-to-Noise Ratio.

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        max_val: Maximum value used for PSNR calculation. If None,
            the maximum ground-truth value is used.

    Returns:
        PSNR value.
    """
    mse = np.mean((gt - pred) ** 2)

    if max_val is None:
        max_val = gt.max()

    return 10 * np.log10(
        (max_val**2) / (mse + 1e-8)
    )


def ssim_3d(gt, pred):
    """
    Calculate slice-wise SSIM along the z-axis.

    Args:
        gt: Ground-truth 3D volume.
        pred: Predicted 3D volume.

    Returns:
        Mean SSIM across all z-slices.
    """
    scores = []

    for z in range(gt.shape[0]):
        gt_slice = gt[z]
        pred_slice = pred[z]

        scores.append(
            ssim(
                gt_slice,
                pred_slice,
                data_range=1,
            )
        )

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the High Frequency Error Norm.

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        sigma: Standard deviation of the Gaussian filter.

    Returns:
        Normalized HFEN value.
    """
    gt_log = gaussian_laplace(
        gt,
        sigma=sigma,
    )

    pred_log = gaussian_laplace(
        pred,
        sigma=sigma,
    )

    return np.linalg.norm(
        gt_log - pred_log
    ) / (
        np.linalg.norm(gt_log) + 1e-8
    )


# =========================================================
# HDF5 LOADING
# =========================================================
def load_h5_channels(volume_path):
    """
    Load H and E channels from a ground-truth HDF5 volume.

    Args:
        volume_path: Path to the HDF5 volume.

    Returns:
        Tuple containing the H and E volumes.
    """
    with h5py.File(volume_path, "r") as f:
        h = f["H"][:].astype(np.float32)
        e = f["E"][:].astype(np.float32)

    return h, e


# =========================================================
# SINGLE VOLUME PROCESSING
# =========================================================
def process_volume(volume_path, args,model):
    """
    Run sparse sampling, InterpolAI reconstruction, and evaluation
    for one ground-truth volume.

    Args:
        volume_path: Path to the ground-truth HDF5 volume.
        args: Parsed command-line arguments.

    Returns:
        Dictionary containing all evaluation metrics.
    """

    # =====================================================
    # IDENTIFY VOLUME
    # =====================================================
    volume_id = volume_path.stem

    tqdm.write(
        f"Processing {volume_id}"
    )

    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================
    gt_h, gt_e = load_h5_channels(
        volume_path
    )

    # =====================================================
    # VALIDATE INPUT
    # =====================================================
    if gt_h.shape != gt_e.shape:
        raise ValueError(
            f"H/E shape mismatch for {volume_id}: "
            f"H={gt_h.shape}, "
            f"E={gt_e.shape}"
        )



    # =====================================================
    # RUN INTERPOLAI ON H
    # =====================================================
    tqdm.write(
        f"Running InterpolAI on H channel: {volume_id}"
    )

    reconstruction_h = run_interpolai(
        gt_h,
        args.sparse_step,
        model,
        volume_id,
        "H",
    )

    # =====================================================
    # RUN INTERPOLAI ON E
    # =====================================================
    tqdm.write(
        f"Running InterpolAI on E channel: {volume_id}"
    )

    reconstruction_e = run_interpolai(
        gt_e,
        args.sparse_step,
        model,
        volume_id,
        "E",
    )

    # =====================================================
    # VALIDATE RECONSTRUCTIONS
    # =====================================================
    if reconstruction_h.shape != gt_h.shape:
        raise ValueError(
            f"Reconstructed H shape mismatch for {volume_id}: "
            f"reconstruction={reconstruction_h.shape}, "
            f"ground_truth={gt_h.shape}"
        )

    if reconstruction_e.shape != gt_e.shape:
        raise ValueError(
            f"Reconstructed E shape mismatch for {volume_id}: "
            f"reconstruction={reconstruction_e.shape}, "
            f"ground_truth={gt_e.shape}"
        )

    # =====================================================
    # CALCULATE H METRICS
    # =====================================================
    tqdm.write(
        f"Calculating H metrics: {volume_id}"
    )

    psnr_h = psnr(
        gt_h,
        reconstruction_h,
    )
    print(f"PSNR H: {psnr_h}")

    ssim_h = ssim_3d(
        gt_h,
        reconstruction_h,
    )
    print(f"SSIM H: {ssim_h}")
    hfen_h = hfen_3d(
        gt_h,
        reconstruction_h,
    )
    print(f"HFEN H: {hfen_h}")
    # =====================================================
    # CALCULATE E METRICS
    # =====================================================
    tqdm.write(
        f"Calculating E metrics: {volume_id}"
    )

    psnr_e = psnr(
        gt_e,
        reconstruction_e,
    )
    print(f"PSNR E: {psnr_e}")
    ssim_e = ssim_3d(
        gt_e,
        reconstruction_e,
    )
    print(f"SSIM E: {ssim_e}")
    hfen_e = hfen_3d(
        gt_e,
        reconstruction_e,
    )
    print(f"HFEN E: {hfen_e}")
    # =====================================================
    # CALCULATE H&E MEAN
    # =====================================================
    psnr_mean = (
        psnr_h + psnr_e
    ) / 2

    ssim_mean = (
        ssim_h + ssim_e
    ) / 2

    hfen_mean = (
        hfen_h + hfen_e
    ) / 2

    # =====================================================
    # RETURN RESULTS
    # =====================================================
    return {
        "volume_id": volume_id,
        "psnr_h": psnr_h,
        "ssim_h": ssim_h,
        "hfen_h": hfen_h,
        "psnr_e": psnr_e,
        "ssim_e": ssim_e,
        "hfen_e": hfen_e,
        "psnr_mean": psnr_mean,
        "ssim_mean": ssim_mean,
        "hfen_mean": hfen_mean,
    }


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    """
    Run sparse sampling, InterpolAI reconstruction, evaluation,
    and result aggregation.

    Input:
        Command-line arguments specifying ground-truth volumes,
        output directory, and sparse sampling interval.

    Output:
        Per-volume CSV/Parquet results and a JSON summary of
        evaluation metrics.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--volume_dir",
        default=(
            "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full"
        ),
    )

    parser.add_argument(
        "--volume_dir_out",
        default=(
            "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results"
        ),
    )

    parser.add_argument(
        "--model_path",
        default=(
            "/home/rishabh/Desktop/InterpolAI/interpolation/model"
        ),
    )

    parser.add_argument(
        "--sparse_step",
        type=int,
        default=5,
    )

    args = parser.parse_args()

    # =====================================================
    # LOAD MODEL
    # =====================================================
    model_path = args.model_path

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}"
        )

    model = tf.saved_model.load(model_path)

    # =====================================================
    # OUTPUT DIRECTORY
    # =====================================================
    output_dir = Path(
        args.volume_dir_out
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_path = (
        output_dir / "results_interpolAI.parquet"
    )

    # =====================================================
    # LOAD EXISTING RESULTS
    # =====================================================
    if results_path.exists():
        print(
            f"Loading existing results from:\n"
            f"{results_path}"
        )

        existing_df = pd.read_parquet(
            results_path
        )

        print(
            f"Existing results: "
            f"{len(existing_df)} volumes"
        )

    else:
        print(
            "No existing results file found. "
            "Starting from scratch."
        )

        existing_df = pd.DataFrame()

    # =====================================================
    # FIND ALL GROUND-TRUTH VOLUMES
    # =====================================================
    volume_dir = Path(
        args.volume_dir
    )

    volume_paths = sorted(
        volume_dir.glob("*.h5")
    )

    print(
        f"Found {len(volume_paths)} HDF5 volumes "
        f"in {volume_dir}"
    )

    if not volume_paths:
        raise RuntimeError(
            f"No HDF5 volumes found in "
            f"{volume_dir}"
        )

    # =====================================================
    # IDENTIFY ALREADY PROCESSED VOLUMES
    # =====================================================
    if (
        not existing_df.empty
        and "volume_id" in existing_df.columns
    ):
        processed_volume_ids = set(
            existing_df["volume_id"].astype(str)
        )
    else:
        processed_volume_ids = set()

    # =====================================================
    # SELECT ONLY NEW VOLUMES
    # =====================================================
    volume_paths_to_process = [
        volume_path
        for volume_path in volume_paths
        if volume_path.stem
        not in processed_volume_ids
    ]

    print(
        f"Already processed: "
        f"{len(processed_volume_ids)} volumes"
    )

    print(
        f"Remaining to process: "
        f"{len(volume_paths_to_process)} volumes"
    )

    # =====================================================
    # PROCESS NEW VOLUMES
    # =====================================================
    new_results = []

    for volume_path in tqdm(
        volume_paths_to_process,
        desc="Processing volumes",
        unit="volume",
    ):
        try:
            result = process_volume(
                volume_path=volume_path,
                args=args,
                model=model,
            )

            new_results.append(result)

        except Exception as exc:
            tqdm.write(
                f"ERROR processing "
                f"{volume_path.stem}: {exc}"
            )

    # =====================================================
    # CREATE DATAFRAME FOR NEW RESULTS
    # =====================================================
    new_df = pd.DataFrame(
        new_results
    )

    # =====================================================
    # COMBINE OLD AND NEW RESULTS
    # =====================================================
    if existing_df.empty:
        df = new_df.copy()

    elif new_df.empty:
        df = existing_df.copy()

    else:
        df = pd.concat(
            [
                existing_df,
                new_df,
            ],
            ignore_index=True,
        )

    # =====================================================
    # REMOVE DUPLICATES
    # =====================================================
    if "volume_id" in df.columns:
        df = df.drop_duplicates(
            subset=["volume_id"],
            keep="last",
        )

    # =====================================================
    # SORT RESULTS
    # =====================================================
    if "volume_id" in df.columns:
        df = df.sort_values(
            "volume_id"
        ).reset_index(
            drop=True
        )

    # =====================================================
    # SAVE RESULTS
    # =====================================================
    df.to_parquet(
        results_path,
        index=False,
    )

    df.to_csv(
        output_dir
        / "results_interpolAI.csv",
        index=False,
    )

    print(
        f"\nSaved results for "
        f"{len(df)} volumes."
    )

    # =====================================================
    # SUMMARY STATISTICS
    # =====================================================
    summary = {}

    metrics = [
        "psnr_h",
        "psnr_e",
        "psnr_mean",
        "ssim_h",
        "ssim_e",
        "ssim_mean",
        "hfen_h",
        "hfen_e",
        "hfen_mean",
    ]

    for metric in metrics:
        summary[
            f"{metric}_mean"
        ] = float(
            df[metric].mean()
        )

        summary[
            f"{metric}_std"
        ] = float(
            df[metric].std()
        )

    # =====================================================
    # SAVE SUMMARY
    # =====================================================
    with open(
        output_dir
        / "summary_interpolAI.json",
        "w",
    ) as f:
        json.dump(
            summary,
            f,
            indent=4,
        )

    # =====================================================
    # PRINT SUMMARY
    # =====================================================
    print(
        "\n=== InterpolAI ==="
    )

    print("\nH Channel")

    print(
        f"PSNR : "
        f"{summary['psnr_h_mean']:.2f} "
        f"± "
        f"{summary['psnr_h_std']:.2f}"
    )

    print(
        f"SSIM : "
        f"{summary['ssim_h_mean']:.4f} "
        f"± "
        f"{summary['ssim_h_std']:.4f}"
    )

    print(
        f"HFEN : "
        f"{summary['hfen_h_mean']:.4f} "
        f"± "
        f"{summary['hfen_h_std']:.4f}"
    )

    print("\nE Channel")

    print(
        f"PSNR : "
        f"{summary['psnr_e_mean']:.2f} "
        f"± "
        f"{summary['psnr_e_std']:.2f}"
    )

    print(
        f"SSIM : "
        f"{summary['ssim_e_mean']:.4f} "
        f"± "
        f"{summary['ssim_e_std']:.4f}"
    )

    print(
        f"HFEN : "
        f"{summary['hfen_e_mean']:.4f} "
        f"± "
        f"{summary['hfen_e_std']:.4f}"
    )

    print("\nMean (H+E)")

    print(
        f"PSNR : "
        f"{summary['psnr_mean_mean']:.2f} "
        f"± "
        f"{summary['psnr_mean_std']:.2f}"
    )

    print(
        f"SSIM : "
        f"{summary['ssim_mean_mean']:.4f} "
        f"± "
        f"{summary['ssim_mean_std']:.4f}"
    )

    print(
        f"HFEN : "
        f"{summary['hfen_mean_mean']:.4f} "
        f"± "
        f"{summary['hfen_mean_std']:.4f}"
    )


if __name__ == "__main__":
    main()




# =========================================================
# EXAMPLE COMMAND
# =========================================================
#
# python inference_interpolAI_calculate_all_volumes.py \
#     --volume_dir \
#     /media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full \
#     --volume_dir_out \
#     /home/rishabh/Desktop/3D_sparse_sampling_inpainting/results \
#     --sparse_step 5
