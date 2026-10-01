#!/usr/bin/env python3
"""
Multi-GPU DenseNet inference and evaluation for 3D H&E volumes.

Main stages:
1. Load input, ground-truth, global volumes, and patch metadata.
2. Run local and global DenseNet inference on overlapping patches.
3. Reconstruct volumes using Gaussian-weighted patch fusion.
4. Calculate PSNR, SSIM, and HFEN metrics.
5. Save per-volume results and summary statistics.

Input:
    HDF5 volumes, model checkpoints, global volumes, and patch metadata.

Output:
    Per-volume CSV/Parquet results and JSON summary statistics.

Usage:
    python inference_densenet_calculate_all_volumes_future_work.py \
        --experiment <degradation|zdown>

    Optional arguments:
        --model_path_local <PATH_TO_LOCAL_CHECKPOINT>
        --model_path_global <PATH_TO_GLOBAL_CHECKPOINT>
        --volume_dir <PATH_TO_INPUT_VOLUMES>
        --full_dir <PATH_TO_GROUND_TRUTH_VOLUMES>
        --global_dir <PATH_TO_GLOBAL_VOLUMES>
        --volume_dir_out <PATH_TO_OUTPUT>
        --coords_path <PATH_TO_COORDINATES>
        --with_cord
        --experiment <degradation|zdown>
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
    "channels": "HE",  # supports H, E, HE
    "n_heads": 4,
}


# =========================================================
# GAUSSIAN WEIGHTS (for patch blending)
# =========================================================
def gaussian_1d(length, sigma=None):
    """
    Create a one-dimensional Gaussian weighting window.

    Args:
        length: Number of elements in the window.
        sigma: Gaussian standard deviation. If None, length / 6 is used.

    Returns:
        One-dimensional Gaussian weighting array.
    """
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g


def gaussian_3d(dz, dy, dx):
    """
    Create a three-dimensional Gaussian weighting volume.

    Args:
        dz: Patch size along the Z-axis.
        dy: Patch size along the Y-axis.
        dx: Patch size along the X-axis.

    Returns:
        Three-dimensional Gaussian weighting array.
    """
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# ADD COORDINATES
# =========================================================
def add_coordinate_channels(patch, start_coord, volume_shape):
    """
    Add normalized spatial coordinate channels to an input patch.

    Args:
        patch: Input patch with shape (C, D, H, W).
        start_coord: Starting Z, Y, and X coordinates of the patch.
        volume_shape: Full volume dimensions as (Z, Y, X).

    Returns:
        Patch with three additional normalized coordinate channels.
    """
    #patch: (C,D,H,W)

    z0, y0, x0 = start_coord
    Z, Y, X = volume_shape

    dz, dy, dx = patch.shape[1:]

    z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)
    y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)
    x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

    zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

    coord = torch.stack([zz, yy, xx], dim=0).numpy().astype(np.float32)

    return np.concatenate([patch, coord], axis=0)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol, device):
    """
    Run inference for a single input patch.

    Args:
        model: DenseNet model used for inference.
        patch: Input image patch.
        g_vol: Global volume tensor or None for the local model.
        device: Device used for inference.

    Returns:
        Model prediction as a NumPy array.
    """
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

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        max_val: Maximum intensity value. If None, gt.max() is used.

    Returns:
        PSNR value.
    """
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate SSIM independently for each Z-slice.

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.

    Returns:
        Mean SSIM across all Z-slices.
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

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        sigma: Gaussian standard deviation.

    Returns:
        HFEN value.
    """
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =====================================================
# PROCESSING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path, model_local, model_global, args, meta, device):
    """
    Process one volume using local and global DenseNet models.

    Args:
        volume_path: Path to the input interpolated volume.
        model_local: Local DenseNet model.
        model_global: Global DenseNet model.
        args: Command-line arguments.
        meta: Patch-coordinate metadata.
        device: CUDA device used for inference.

    Returns:
        Dictionary containing the calculated reconstruction metrics.
    """

    # =====================================================
    # IDENTIFY VOLUME ID
    # =====================================================
    volume_id = volume_path.stem

    if args.experiment == "degradation":
        suffix = "_degraded_interpolated"
        global_suffix = "_degraded_sparse_downsampled"

    elif args.experiment == "zdown":
        suffix = "_zdown_interpolated"
        global_suffix = "_zdown_downsampled"

    if volume_id.endswith(suffix):
        volume_id = volume_id[: -len(suffix)]

    print(f"Volume ID: {volume_id}")

    # =====================================================
    # PATH SETUP
    # =====================================================
    interp_path = volume_path

    full_path = Path(args.full_dir) / f"{volume_id}.h5"

    global_path = Path(args.global_dir) / f"{volume_id}{global_suffix}.h5"

    print(f"Input:  {interp_path}")
    print(f"GT:     {full_path}")
    print(f"Global: {global_path}")

    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================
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

    volume_meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(volume_meta) == 0:
        raise ValueError("No patches found for this volume")

    # =====================================================
    # LOAD DOWNSAMPLED GLOBAL VOLUME
    # =====================================================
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
        g_vol = torch.from_numpy(g_vol.astype(np.float32)).unsqueeze(0).to(device)

    # =====================================================
    # VOLUME SIZE
    # =====================================================
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in volume_meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in volume_meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in volume_meta)

    out_ch = 2 if model_config["channels"] == "HE" else 1

    # =====================================================
    # ALLOCATE OUTPUT
    # =====================================================
    recon_global = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_global = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)
    recon_local = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_local = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    # =====================================================
    # GAUSSIAN WINDOW
    # =====================================================
    dz, dy, dx = volume_meta[0]["patch_size"]
    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    # =====================================================
    # RECONSTRUCTION LOOP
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

        patch = interp[:, z : z + dz, y : y + dy, x : x + dx]
        if args.with_cord:
            patch = add_coordinate_channels(patch, (z, y, x), (Z, Y, X))
        pred_local = run_model(model_local, patch, None, device)
        pred_global = run_model(model_global, patch, g_vol, device)

        recon_global[:, z : z + dz, y : y + dy, x : x + dx] += pred_global * w_exp
        recon_local[:, z : z + dz, y : y + dy, x : x + dx] += pred_local * w_exp

        weight_global[:, z : z + dz, y : y + dy, x : x + dx] += w
        weight_local[:, z : z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZATION
    # =====================================================
    recon_global = recon_global / (weight_global + 1e-8)
    recon_local = recon_local / (weight_local + 1e-8)

    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    tqdm.write(f"Calculate metrics for {volume_id}")

    def eval(pred):
        """
        Calculate all image-quality metrics for both H and E channels.

        Args:
            pred: Predicted H&E volume.

        Returns:
            Tuple containing channel-wise and mean PSNR, SSIM, and HFEN values.
        """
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
# WORKERS
# =========================================================
def worker(gpu_id, volume_list, args, meta):
    """
    Run inference for a group of volumes on one GPU.

    Args:
        gpu_id: GPU index used by the worker.
        volume_list: List of input volume paths.
        args: Command-line arguments.
        meta: Patch-coordinate metadata.

    Returns:
        List of metric dictionaries for the processed volumes.
    """
    device = torch.device(f"cuda:{gpu_id}")
    print(f"GPU {gpu_id}: processing {len(volume_list)} volumes")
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

    ckpt_global = torch.load(args.model_path_global, map_location=device)
    model_global.load_state_dict(ckpt_global["ema_model"])
    model_global.eval()

    ckpt_local = torch.load(args.model_path_local, map_location=device)
    model_local.load_state_dict(ckpt_local["ema_model"])
    model_local.eval()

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
    Parse arguments, distribute volumes across GPUs, run inference,
    save per-volume results, and generate summary statistics.

    Returns:
        None.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path_local",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new_val_500/best_model.pth",
    )
    parser.add_argument(
        "--model_path_global",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--volume_dir",
        default="/media/rishabh/Extreme SSD/Inference_experiments/only_degradation_inpainting/degraded_interpolated",
    )
    parser.add_argument(
        "--full_dir",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full",
    )
    parser.add_argument(
        "--global_dir",
        default="/media/rishabh/Extreme SSD/Inference_experiments/only_degradation_inpainting/downsampled",
    )
    parser.add_argument(
        "--volume_dir_out",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results/future_work",
    )

    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json",
    )
    parser.add_argument(
        "--with_cord", action="store_true"
    )  # without this argument it is inference without coord information
    parser.add_argument(
        "--experiment", choices=["degradation", "zdown"], default="degradation"
    )

    args = parser.parse_args()
    if args.with_cord:
        model_suffix = "_with_cord"
    else:
        model_suffix = ""

    volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))
    # volume_paths = volume_paths[:4]

    print(f"Found {len(volume_paths)} volumes")
    # split task on 2 gpus
    if torch.cuda.device_count() == 0:
        raise RuntimeError("No CUDA GPUs found")

    n_gpus = torch.cuda.device_count()

    print(f"Found {n_gpus} GPUs")
    volume_splits = [volume_paths[i::n_gpus] for i in range(n_gpus)]

    # =====================================================
    # LOAD COORDINATES
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    # =====================================================
    # MAIN LOOP
    # =====================================================
    all_results = []

    with ProcessPoolExecutor(max_workers=n_gpus) as executor:

        futures = []

        for gpu_id in range(n_gpus):

            futures.append(
                executor.submit(worker, gpu_id, volume_splits[gpu_id], args, meta)
            )

        for future in futures:
            all_results.extend(future.result())

    print("Finished all volumes")

    # =====================================================
    # SAVING AND SUMMARY
    # =====================================================
    output_dir = Path(args.volume_dir_out)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_results)

    # Extract the overlap information from the coordinate filename.
    coord_name = Path(args.coords_path).stem
    suffix = coord_name.split("_")[-2] + "_" + coord_name.split("_")[-1]
    experiment_prefix = args.experiment

    df_model_local = df[
        ["volume_id"] + [c for c in df.columns if c.startswith("model_local")]
    ].copy()
    df_model_global = df[
        ["volume_id"] + [c for c in df.columns if c.startswith("model_global")]
    ].copy()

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

    df_model_local.to_parquet(
        output_dir
        / f"{experiment_prefix}_results_model_local{model_suffix}_{suffix}.parquet",
        index=False,
    )

    df_model_global.to_parquet(
        output_dir
        / f"{experiment_prefix}_results_model_global{model_suffix}_{suffix}.parquet",
        index=False,
    )

    df_model_local.to_csv(
        output_dir
        / f"{experiment_prefix}_results_model_local{model_suffix}_{suffix}.csv",
        index=False,
    )

    df_model_global.to_csv(
        output_dir
        / f"{experiment_prefix}_results_model_global{model_suffix}_{suffix}.csv",
        index=False,
    )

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
            output_dir / f"{experiment_prefix}_results_interpolation_{suffix}.parquet",
            index=False,
        )

        df_interp.to_csv(
            output_dir / f"{experiment_prefix}_results_interpolation_{suffix}.csv",
            index=False,
        )

    summary = {}

    summary_datasets = [
        ("model_local", df_model_local),
        ("model_global", df_model_global),
    ]

    if not args.with_cord:
        summary_datasets.append(("interp", df_interp))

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
        Print mean and standard deviation for all evaluation metrics.

        Args:
            name: Display name of the evaluated method.
            prefix: Prefix used for the corresponding summary entries.

        Returns:
            None.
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

    print_summary("LOCAL MODEL", "model_local")
    print_summary("GLOBAL MODEL", "model_global")

    if not args.with_cord:
        print_summary("INTERPOLATION", "interp")

    with open(
        output_dir / f"{experiment_prefix}_summary{model_suffix}_{suffix}.json", "w"
    ) as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()

# Example commands:
# python inference_densenet_calculate_all_volumes_future_work.py --experiment degradation
# python inference_densenet_calculate_all_volumes_future_work.py --experiment zdown --volume_dir "/media/rishabh/Extreme SSD/Inference_experiments/only_downsampled_z/upsampled" --global_dir "/media/rishabh/Extreme SSD/Inference_experiments/only_downsampled_z/downsampled"

# CUDA_VISIBLE_DEVICES=0 python inference_densenet_calculate_all_volumes_future_work.py --experiment zdown --volume_dir "/media/rishabh/SSD_1/Inference_experiments/only_downsampled_z/upsampled" --global_dir "/media/rishabh/SSD_1/Inference_experiments/only_downsampled_z/downsampled"