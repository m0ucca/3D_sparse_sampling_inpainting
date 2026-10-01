"""
Multi-GPU DenseNet and DenseNet+Global inference and evaluation for 3D H&E volumes.

Main stages:
1. Load local, global, and interpolation input volumes.
2. Add optional normalized spatial coordinate channels.
3. Run local and global DenseNet inference on overlapping patches.
4. Reconstruct volumes using Gaussian-weighted patch blending.
5. Calculate PSNR, SSIM, and HFEN metrics.
6. Save per-volume results and summary statistics.

Input:
    HDF5 volumes, local and global DenseNet checkpoints, and patch
    coordinate metadata.

Output:
    Per-model CSV/Parquet results and a JSON summary of evaluation metrics.

Usage:
    python inference_densenet_calculate_all_volumes.py

    Optional arguments:
        --model_path_local <PATH_TO_LOCAL_CHECKPOINT>
        --model_path_global <PATH_TO_GLOBAL_CHECKPOINT>
        --volume_dir <PATH_TO_INPUT_VOLUMES>
        --volume_dir_out <PATH_TO_OUTPUT>
        --coords_path <PATH_TO_COORDS>
        --with_cord
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.append(os.path.abspath(".."))
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from src.model_densenet import (DenseNet, DenseNet_Cord, DenseNet_with_global,
                                DenseNet_with_global_cord)

# =========================================================
# CONFIGURATION
# =========================================================

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",  # Supports H, E, or HE channels.
    "n_heads": 4,
}


# =========================================================
# GAUSSIAN WEIGHTS
# =========================================================
def gaussian_1d(length, sigma=None):
    """
    Create a 1D Gaussian window for smooth patch blending.

    Input:
        length: Length of the Gaussian window.
        sigma: Gaussian standard deviation. If None, length / 6 is used.

    Output:
        1D NumPy array containing the Gaussian weights.
    """
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g


def gaussian_3d(dz, dy, dx):
    """
    Create a 3D Gaussian weight volume for patch blending.

    Input:
        dz: Patch size along the z-axis.
        dy: Patch size along the y-axis.
        dx: Patch size along the x-axis.

    Output:
        3D float32 NumPy array containing Gaussian weights.
    """
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# ADD COORDINATE CHANNELS
# =========================================================
def add_coordinate_channels(patch, start_coord, volume_shape):
    """
    Add normalized spatial coordinate channels to an input patch.

    Input:
        patch: Input patch with shape (C, D, H, W).
        start_coord: Global starting coordinate (z, y, x) of the patch.
        volume_shape: Full volume dimensions (Z, Y, X).

    Output:
        Patch with three additional normalized coordinate channels.
    """
    z0, y0, x0 = start_coord
    Z, Y, X = volume_shape

    dz, dy, dx = patch.shape[1:]

    # Generate normalized coordinates in the global volume coordinate system.
    z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)
    y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)
    x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

    # Create a coordinate grid matching the spatial dimensions of the patch.
    zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

    coord = torch.stack([zz, yy, xx], dim=0).numpy().astype(np.float32)

    # Append z, y, and x coordinates as additional input channels.
    return np.concatenate([patch, coord], axis=0)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol, device):
    """
    Run inference for a single input patch.

    Input:
        model: DenseNet model used for inference.
        patch: Input patch as a NumPy array.
        g_vol: Optional global volume tensor for the global model.
        device: CUDA device used for inference.

    Output:
        Predicted patch as a NumPy array.
    """
    # Convert the patch to a batched tensor and move it to the target GPU.
    if g_vol is None:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)

        with torch.inference_mode():
            with torch.autocast(device_type="cuda"):
                pred = model(patch)
    else:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.autocast(device_type="cuda"):
                pred = model(patch, g_vol)

    return pred[0].cpu().numpy()


# =========================================================
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    """
    Calculate the Peak Signal-to-Noise Ratio.

    Input:
        gt: Ground-truth volume.
        pred: Predicted volume.
        max_val: Maximum value used for PSNR calculation. If None,
            the maximum ground-truth value is used.

    Output:
        PSNR value.
    """
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate slice-wise SSIM along the z-axis.

    Input:
        gt: Ground-truth 3D volume.
        pred: Predicted 3D volume.

    Output:
        Mean SSIM across all z-slices.
    """
    scores = []

    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]

        scores.append(ssim(gt_z, pr_z, data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the High Frequency Error Norm using a Laplacian of Gaussian.

    Input:
        gt: Ground-truth 3D volume.
        pred: Predicted 3D volume.
        sigma: Standard deviation of the Gaussian filter.

    Output:
        Normalized HFEN value.
    """
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =====================================================
# PROCESSING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path, model_local, model_global, args, meta, device):
    """
    Run local and global inference and evaluate one volume.

    Input:
        volume_path: Path to the interpolated input volume.
        model_local: Local DenseNet model.
        model_global: Global DenseNet model.
        args: Parsed command-line arguments.
        meta: Patch coordinate metadata.
        device: CUDA device used for inference.

    Output:
        Dictionary containing local, global, and optional interpolation metrics.
    """

    # =====================================================
    # IDENTIFY VOLUME ID
    # =====================================================
    volume_id = volume_path.stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")
    # =====================================================
    # PATH SETUP
    # =====================================================
    volume_dir = volume_path.parent
    base_dir = volume_dir.parent

    interp_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"
    global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"
    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================
    # Load the H, E, or both channels from the full-resolution volume.
    with h5py.File(full_path, "r") as f_gt:
        if model_config["channels"] == "H":
            gt = f_gt["H"][:]
        elif model_config["channels"] == "E":
            gt = f_gt["E"][:]
        elif model_config["channels"] == "HE":
            gt = np.stack([f_gt["H"][:], f_gt["E"][:]], axis=0)

    gt = gt.astype(np.float32)
    Z, Y, X = gt.shape[-3:]

    # =====================================================
    # LOAD INTERPOLATION
    # =====================================================
    # Load the interpolated input volume used as the local model input.
    with h5py.File(interp_path, "r") as f_interp:
        if model_config["channels"] == "H":
            interp = f_interp["H"][:].astype(np.float32)
        elif model_config["channels"] == "E":
            interp = f_interp["E"][:].astype(np.float32)
        elif model_config["channels"] == "HE":
            interp = np.stack([f_interp["H"][:], f_interp["E"][:]], axis=0).astype(
                np.float32
            )

    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================

    # Select only the patch coordinates belonging to the current volume.
    volume_meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(volume_meta) == 0:
        raise ValueError("No patches found for this volume")

    # =====================================================
    # LOAD DOWNSAMPLED GLOBAL VOLUME
    # =====================================================
    # Load the low-resolution global context and its confidence channel.
    with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

        if model_config["channels"] == "H":
            h = f["H"][:]
            confidence = f["confidence"][:]

            g_vol = np.stack([h, confidence], axis=0)
        elif model_config["channels"] == "E":
            e = f["E"][:]
            confidence = f["confidence"][:]

            g_vol = np.stack([e, confidence], axis=0)
        elif model_config["channels"] == "HE":

            h = f["H"][:]
            e = f["E"][:]

            confidence = f["confidence"][:]

            g_vol = np.stack([h, e, confidence], axis=0)

        # Add the batch dimension and move the global volume to the GPU.
        g_vol = torch.from_numpy(g_vol.astype(np.float32)).unsqueeze(0).to(device)

    # =====================================================
    # DETERMINE VOLUME SIZE
    # =====================================================
    # Determine the reconstruction dimensions from the patch metadata.
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in volume_meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in volume_meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in volume_meta)

    out_ch = 2 if model_config["channels"] == "HE" else 1

    # =====================================================
    # ALLOCATE OUTPUT ARRAYS
    # =====================================================
    # Store accumulated predictions and Gaussian weights for both models.
    recon_global = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_global = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)
    recon_local = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_local = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    # =====================================================
    # CREATE GAUSSIAN BLENDING WINDOW
    # =====================================================
    # Use the same Gaussian weighting for all overlapping patches.
    dz, dy, dx = volume_meta[0]["patch_size"]
    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    # =====================================================
    # RECONSTRUCT VOLUMES FROM PATCHES
    # =====================================================
    tqdm.write("Running patch inference...")
    for item in tqdm(
        volume_meta,
        total=len(volume_meta),
        desc="Reconstructing volume",
        unit="patch",
        leave=False,
    ):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        # Extract the current patch from the interpolated input volume.
        patch = interp[:, z : z + dz, y : y + dy, x : x + dx]

        # Optionally provide normalized global spatial coordinates to both models.
        if args.with_cord:
            patch = add_coordinate_channels(patch, (z, y, x), (Z, Y, X))

        # Run local inference without global context and global inference with
        # the downsampled global volume.
        pred_local = run_model(model_local, patch, None, device)
        pred_global = run_model(model_global, patch, g_vol, device)

        # Accumulate overlapping predictions using Gaussian blending weights.
        recon_global[:, z : z + dz, y : y + dy, x : x + dx] += pred_global * w_exp
        recon_local[:, z : z + dz, y : y + dy, x : x + dx] += pred_local * w_exp

        weight_global[:, z : z + dz, y : y + dy, x : x + dx] += w
        weight_local[:, z : z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZE RECONSTRUCTIONS
    # =====================================================
    # Divide the accumulated predictions by the accumulated blending weights.
    recon_global = recon_global / (weight_global + 1e-8)
    recon_local = recon_local / (weight_local + 1e-8)

    # =====================================================
    # CALCULATE METRICS
    # =====================================================
    tqdm.write(f"Calculate metrics for {volume_id}")

    def eval(pred):
        """
        Calculate all evaluation metrics for H and E channels.

        Input:
            pred: Predicted H&E volume.

        Output:
            Tuple containing channel-wise and mean PSNR, SSIM, and HFEN values.
        """
        # Calculate the six channel-specific metrics concurrently.
        with ThreadPoolExecutor(max_workers=6) as executor:
            f_psnr_h = executor.submit(psnr, gt[0], pred[0])
            f_ssim_h = executor.submit(ssim_3d, gt[0], pred[0])
            f_hfen_h = executor.submit(hfen_3d, gt[0], pred[0])

            f_psnr_e = executor.submit(psnr, gt[1], pred[1])
            f_ssim_e = executor.submit(ssim_3d, gt[1], pred[1])
            f_hfen_e = executor.submit(hfen_3d, gt[1], pred[1])

            psnr_h = f_psnr_h.result()
            ssim_h = f_ssim_h.result()
            hfen_h = f_hfen_h.result()

            psnr_e = f_psnr_e.result()
            ssim_e = f_ssim_e.result()
            hfen_e = f_hfen_e.result()

        # Calculate the mean metric across the H and E channels.
        psnr_mean = (psnr_h + psnr_e) / 2
        ssim_mean = (ssim_h + ssim_e) / 2
        hfen_mean = (hfen_h + hfen_e) / 2

        return (
            psnr_h,
            ssim_h,
            hfen_h,
            psnr_e,
            ssim_e,
            hfen_e,
            psnr_mean,
            ssim_mean,
            hfen_mean,
        )

    # Evaluate the local and global reconstructions independently.
    psnr_h, ssim_h, hfen_h, psnr_e, ssim_e, hfen_e, psnr_mean, ssim_mean, hfen_mean = (
        eval(recon_local)
    )
    (
        psnr_h_global,
        ssim_h_global,
        hfen_h_global,
        psnr_e_global,
        ssim_e_global,
        hfen_e_global,
        psnr_mean_global,
        ssim_mean_global,
        hfen_mean_global,
    ) = eval(recon_global)

    # Evaluate the interpolation baseline only for the non-coordinate models.
    if not args.with_cord:
        (
            interp_psnr_h,
            interp_ssim_h,
            interp_hfen_h,
            interp_psnr_e,
            interp_ssim_e,
            interp_hfen_e,
            interp_psnr_mean,
            interp_ssim_mean,
            interp_hfen_mean,
        ) = eval(interp)

    result = {
        "volume_id": volume_id,
        "model_local_psnr_h": psnr_h,
        "model_local_ssim_h": ssim_h,
        "model_local_hfen_h": hfen_h,
        "model_local_psnr_e": psnr_e,
        "model_local_ssim_e": ssim_e,
        "model_local_hfen_e": hfen_e,
        "model_local_psnr_mean": psnr_mean,
        "model_local_ssim_mean": ssim_mean,
        "model_local_hfen_mean": hfen_mean,
        "model_global_psnr_h": psnr_h_global,
        "model_global_ssim_h": ssim_h_global,
        "model_global_hfen_h": hfen_h_global,
        "model_global_psnr_e": psnr_e_global,
        "model_global_ssim_e": ssim_e_global,
        "model_global_hfen_e": hfen_e_global,
        "model_global_psnr_mean": psnr_mean_global,
        "model_global_ssim_mean": ssim_mean_global,
        "model_global_hfen_mean": hfen_mean_global,
    }

    # Add interpolation metrics only when coordinate channels are not used.
    if not args.with_cord:
        result.update(
            {
                "interp_psnr_h": interp_psnr_h,
                "interp_ssim_h": interp_ssim_h,
                "interp_hfen_h": interp_hfen_h,
                "interp_psnr_e": interp_psnr_e,
                "interp_ssim_e": interp_ssim_e,
                "interp_hfen_e": interp_hfen_e,
                "interp_psnr_mean": interp_psnr_mean,
                "interp_ssim_mean": interp_ssim_mean,
                "interp_hfen_mean": interp_hfen_mean,
            }
        )

    return result


# =========================================================
# WORKER PROCESSES
# =========================================================
def worker(gpu_id, volume_list, args, meta):
    """
    Run inference for a subset of volumes on one GPU.

    Input:
        gpu_id: GPU index assigned to the worker.
        volume_list: Volumes assigned to this worker.
        args: Parsed command-line arguments.
        meta: Patch coordinate metadata.

    Output:
        List of result dictionaries for the assigned volumes.
    """
    device = torch.device(f"cuda:{gpu_id}")
    print(f"GPU {gpu_id}: processing {len(volume_list)} volumes")

    # Select coordinate-aware or standard model architectures.
    if args.with_cord:
        print("Models with coordinates")
        model_global = DenseNet_with_global_cord(
            num_dense_blocks=model_config["num_dense_blocks"],
            num_layers_per_block=model_config["num_layers_per_block"],
            channels=model_config["channels"],
            number_of_channels=model_config["number_of_channels"],
            n_heads=model_config["n_heads"],
        ).to(device)
        model_local = DenseNet_Cord(
            num_dense_blocks=model_config["num_dense_blocks"],
            num_layers_per_block=model_config["num_layers_per_block"],
            channels=model_config["channels"],
            number_of_channels=model_config["number_of_channels"],
            n_heads=model_config["n_heads"],
        ).to(device)
    else:
        print("Models without coordinates")

        model_global = DenseNet_with_global(
            num_dense_blocks=model_config["num_dense_blocks"],
            num_layers_per_block=model_config["num_layers_per_block"],
            channels=model_config["channels"],
            number_of_channels=model_config["number_of_channels"],
            n_heads=model_config["n_heads"],
        ).to(device)

        model_local = DenseNet(
            num_dense_blocks=model_config["num_dense_blocks"],
            num_layers_per_block=model_config["num_layers_per_block"],
            channels=model_config["channels"],
            number_of_channels=model_config["number_of_channels"],
            n_heads=model_config["n_heads"],
        ).to(device)

    # Load the EMA weights of both trained models.
    ckpt_global = torch.load(args.model_path_global, map_location=device)
    model_global.load_state_dict(ckpt_global["ema_model"])
    model_global.eval()

    ckpt_local = torch.load(args.model_path_local, map_location=device)
    model_local.load_state_dict(ckpt_local["ema_model"])
    model_local.eval()

    # Process all volumes assigned to this GPU.
    results = []
    for volume_path in tqdm(
        volume_list,
        total=len(volume_list),
        desc=f"GPU {gpu_id}",
        position=gpu_id,
        leave=True,
    ):

        result = process_volume(
            volume_path, model_local, model_global, args, meta, device
        )

        results.append(result)

    return results


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    """
    Run multi-GPU inference, evaluation, and result aggregation.

    Input:
        Command-line arguments specifying model checkpoints, input volumes,
        output directory, patch metadata, and coordinate usage.

    Output:
        Per-model CSV/Parquet files and a JSON summary of evaluation metrics.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path_local",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--model_path_global",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--volume_dir",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated",
    )
    parser.add_argument(
        "--volume_dir_out",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results",
    )

    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json",
    )
    parser.add_argument(
        "--with_cord", action="store_true"
    )  # Enables inference with spatial coordinate channels.

    args = parser.parse_args()

    # Add a filename suffix when coordinate-aware models are evaluated.
    if args.with_cord:
        model_suffix = "_with_cord"
    else:
        model_suffix = ""

    volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))
    # volume_paths = volume_paths[:4]

    print(f"Found {len(volume_paths)} volumes")

    # Split the workload across all available GPUs.
    if torch.cuda.device_count() == 0:
        raise RuntimeError("No CUDA GPUs found")

    n_gpus = torch.cuda.device_count()

    print(f"Found {n_gpus} GPUs")
    volume_splits = [volume_paths[i::n_gpus] for i in range(n_gpus)]

    # =====================================================
    # LOAD PATCH COORDINATES
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    # =====================================================
    # RUN MULTI-GPU INFERENCE
    # =====================================================
    all_results = []

    with ProcessPoolExecutor(max_workers=n_gpus) as executor:

        futures = []

        # Start one worker process for each available GPU.
        for gpu_id in range(n_gpus):

            futures.append(
                executor.submit(worker, gpu_id, volume_splits[gpu_id], args, meta)
            )

        # Collect the results returned by all worker processes.
        for future in futures:
            all_results.extend(future.result())

    print("Finished all volumes")

    # =====================================================
    # SAVE RESULTS AND SUMMARY
    # =====================================================
    output_dir = Path(args.volume_dir_out)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_results)

    # Extract the overlap identifier from the patch coordinate filename.
    coord_name = Path(args.coords_path).stem
    suffix = coord_name.split("_")[-2] + "_" + coord_name.split("_")[-1]

    # =====================================================
    # PREPARE MODEL RESULTS
    # =====================================================
    df_model_local = df[
        ["volume_id"] + [c for c in df.columns if c.startswith("model_local")]
    ].copy()
    df_model_global = df[
        ["volume_id"] + [c for c in df.columns if c.startswith("model_global")]
    ].copy()

    # Remove the model-specific column prefixes for the output tables.
    df_model_local.rename(
        columns={
            c: c.replace("model_local_", "")
            for c in df_model_local.columns
            if c.startswith("model_local")
        },
        inplace=True,
    )

    df_model_global.rename(
        columns={
            c: c.replace("model_global_", "")
            for c in df_model_global.columns
            if c.startswith("model_global")
        },
        inplace=True,
    )

    # Save local and global model results in both Parquet and CSV formats.
    df_model_local.to_parquet(
        output_dir / f"results_model_local{model_suffix}_{suffix}.parquet", index=False
    )

    df_model_global.to_parquet(
        output_dir / f"results_model_global{model_suffix}_{suffix}.parquet", index=False
    )

    df_model_local.to_csv(
        output_dir / f"results_model_local{model_suffix}_{suffix}.csv", index=False
    )

    df_model_global.to_csv(
        output_dir / f"results_model_global{model_suffix}_{suffix}.csv", index=False
    )

    # Save interpolation results only for the standard non-coordinate evaluation.
    if not args.with_cord:

        df_interp = df[
            ["volume_id"] + [c for c in df.columns if c.startswith("interp_")]
        ].copy()

        df_interp.rename(
            columns={
                c: c.replace("interp_", "")
                for c in df_interp.columns
                if c.startswith("interp_")
            },
            inplace=True,
        )

        df_interp.to_parquet(
            output_dir / f"results_interpolation_{suffix}.parquet", index=False
        )

        df_interp.to_csv(
            output_dir / f"results_interpolation_{suffix}.csv", index=False
        )

    # =====================================================
    # CALCULATE SUMMARY STATISTICS
    # =====================================================
    summary = {}

    summary_datasets = [
        ("model_local", df_model_local),
        ("model_global", df_model_global),
    ]

    if not args.with_cord:
        summary_datasets.append(("interp", df_interp))

    # Calculate mean and standard deviation for every evaluation metric.
    for prefix, d in summary_datasets:

        for metric in [
            "psnr_h",
            "psnr_e",
            "psnr_mean",
            "ssim_h",
            "ssim_e",
            "ssim_mean",
            "hfen_h",
            "hfen_e",
            "hfen_mean",
        ]:

            summary[f"{prefix}_{metric}_mean"] = float(d[metric].mean())
            summary[f"{prefix}_{metric}_std"] = float(d[metric].std())

    def print_summary(name, prefix):
        """
        Print aggregated evaluation statistics for one result dataset.

        Input:
            name: Display name of the evaluated dataset.
            prefix: Prefix used for the corresponding summary metrics.

        Output:
            None. Prints formatted statistics to the console.
        """

        print(f"\n=== {name} ===")

        print("\nH Channel")
        print(
            f"PSNR : {summary[f'{prefix}_psnr_h_mean']:.2f} ± {summary[f'{prefix}_psnr_h_std']:.2f}"
        )
        print(
            f"SSIM : {summary[f'{prefix}_ssim_h_mean']:.4f} ± {summary[f'{prefix}_ssim_h_std']:.4f}"
        )
        print(
            f"HFEN : {summary[f'{prefix}_hfen_h_mean']:.4f} ± {summary[f'{prefix}_hfen_h_std']:.4f}"
        )

        print("\nE Channel")
        print(
            f"PSNR : {summary[f'{prefix}_psnr_e_mean']:.2f} ± {summary[f'{prefix}_psnr_e_std']:.2f}"
        )
        print(
            f"SSIM : {summary[f'{prefix}_ssim_e_mean']:.4f} ± {summary[f'{prefix}_ssim_e_std']:.4f}"
        )
        print(
            f"HFEN : {summary[f'{prefix}_hfen_e_mean']:.4f} ± {summary[f'{prefix}_hfen_e_std']:.4f}"
        )

        print("\nMean (H+E)")
        print(
            f"PSNR : {summary[f'{prefix}_psnr_mean_mean']:.2f} ± {summary[f'{prefix}_psnr_mean_std']:.2f}"
        )
        print(
            f"SSIM : {summary[f'{prefix}_ssim_mean_mean']:.4f} ± {summary[f'{prefix}_ssim_mean_std']:.4f}"
        )
        print(
            f"HFEN : {summary[f'{prefix}_hfen_mean_mean']:.4f} ± {summary[f'{prefix}_hfen_mean_std']:.4f}"
        )

    # Print summaries for all evaluated methods.
    print_summary("LOCAL MODEL", "model_local")
    print_summary("GLOBAL MODEL", "model_global")

    if not args.with_cord:
        print_summary("INTERPOLATION", "interp")

    # Save all summary statistics as a JSON file.
    with open(output_dir / f"summary{model_suffix}_{suffix}.json", "w") as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    # Use the spawn method to safely initialize multiprocessing workers.
    multiprocessing.set_start_method("spawn", force=True)
    main()

#Example commands:
# python inference_densenet_calculate_all_volumes.py
# python inference_densenet_calculate_all_volumes.py --with_cord --model_path_local "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_cord_exps_new/best_model.pth" --model_path_global "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_cord_exps_new/best_model.pth"