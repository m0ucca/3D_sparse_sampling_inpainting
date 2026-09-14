"""
Multi-GPU DenseNet inference and evaluation for 3D H&E volumes.

Main stages:
1. Configure the DenseNet model.
2. Load ground-truth and interpolated H&E volumes.
3. Run patch-based DenseNet inference with Gaussian blending.
4. Calculate PSNR, SSIM, and HFEN metrics.
5. Save per-volume results and summary statistics.

Input:
    HDF5 volumes, a DenseNet checkpoint, and patch coordinate metadata.

Output:
    Per-volume CSV/Parquet results and a JSON summary.

Usage:
    python inference_densenet_calculate_all_volumes_local_only.py

    Optional arguments:
        --model_path_local <PATH_TO_LOCAL_CHECKPOINT>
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

from src.model_densenet import DenseNet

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
        sigma: Standard deviation of the Gaussian window. If None,
            length / 6 is used.

    Output:
        A 1D NumPy array containing the Gaussian weights.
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
        A 3D float32 NumPy array containing Gaussian weights.
    """
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, device):
    """
    Run DenseNet inference for a single input patch.

    Input:
        model: DenseNet model used for inference.
        patch: Input patch as a NumPy array.
        device: CUDA device used for inference.

    Output:
        Predicted patch as a NumPy array.
    """
    patch = torch.from_numpy(patch).unsqueeze(0).to(device)

    with torch.inference_mode():
        with torch.autocast(device_type="cuda"):
            pred = model(patch)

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
        max_val: Maximum data value used for PSNR calculation. If None,
            the maximum value of the ground truth is used.

    Output:
        PSNR value as a float.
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
        sigma: Standard deviation of the Gaussian used by the LoG filter.

    Output:
        Normalized HFEN value.
    """
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =====================================================
# PROCESSING FOR EACH VOLUME
# =====================================================
def process_volume(volume_path, model_local, args, meta, device):
    """
    Reconstruct and evaluate a single volume using patch-based inference.

    Input:
        volume_path: Path to the interpolated input volume.
        model_local: Local DenseNet model used for inference.
        args: Parsed command-line arguments.
        meta: Patch coordinate metadata.
        device: CUDA device used for inference.

    Output:
        Dictionary containing the volume identifier and calculated metrics.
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
    # DETERMINE VOLUME SIZE
    # =====================================================
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in volume_meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in volume_meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in volume_meta)

    out_ch = 2 if model_config["channels"] == "HE" else 1

    # =====================================================
    # ALLOCATE RECONSTRUCTION ARRAYS
    # =====================================================
    recon_local = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_local = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    # =====================================================
    # CREATE GAUSSIAN BLENDING WINDOW
    # =====================================================
    dz, dy, dx = volume_meta[0]["patch_size"]
    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    # =====================================================
    # RECONSTRUCT VOLUME FROM PATCHES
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
        pred_local = run_model(model_local, patch, device)
        recon_local[:, z : z + dz, y : y + dy, x : x + dx] += pred_local * w_exp

        weight_local[:, z : z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZE RECONSTRUCTION
    # =====================================================
    recon_local = recon_local / (weight_local + 1e-8)

    # =====================================================
    # CALCULATE METRICS
    # =====================================================
    tqdm.write(f"Calculate metrics for {volume_id}")

    def eval(pred):
        """
        Calculate all evaluation metrics for H and E channels.

        Input:
            pred: Reconstructed H&E volume.

        Output:
            Tuple containing channel-wise and mean PSNR, SSIM, and HFEN.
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

    return {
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
    }


# =========================================================
# WORKER PROCESS
# =========================================================
def worker(gpu_id, volume_list, args, meta):
    """
    Process a subset of volumes on a single GPU.

    Input:
        gpu_id: GPU index assigned to the worker.
        volume_list: List of volumes assigned to the worker.
        args: Parsed command-line arguments.
        meta: Patch coordinate metadata.

    Output:
        List of metric dictionaries for the assigned volumes.
    """
    device = torch.device(f"cuda:{gpu_id}")
    print(f"GPU {gpu_id}: processing {len(volume_list)} volumes")

    model_local = DenseNet(
        num_dense_blocks=model_config["num_dense_blocks"],
        num_layers_per_block=model_config["num_layers_per_block"],
        channels=model_config["channels"],
        number_of_channels=model_config["number_of_channels"],
        n_heads=model_config["n_heads"],
    ).to(device)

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

        result = process_volume(volume_path, model_local, args, meta, device)

        results.append(result)

    return results


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    """
    Run multi-GPU inference and evaluation for all input volumes.

    Input:
        Command-line arguments specifying the model, input volumes,
        output directory, and patch coordinate metadata.

    Output:
        Saved CSV/Parquet evaluation results and a JSON summary.
    """

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path_local",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new_val_500/best_model.pth",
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

    args = parser.parse_args()

    volume_paths = sorted(Path(args.volume_dir).glob("*.h5"))
    # volume_paths = volume_paths[:4]

    print(f"Found {len(volume_paths)} volumes")
    # Split the workload across available GPUs.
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

        for gpu_id in range(n_gpus):

            futures.append(
                executor.submit(worker, gpu_id, volume_splits[gpu_id], args, meta)
            )

        for future in futures:
            all_results.extend(future.result())
    print("Finished all volumes")
    # =====================================================
    # SAVE RESULTS AND SUMMARY
    # =====================================================
    output_dir = Path(args.volume_dir_out)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_results)
    # Extract the overlap percentage from the coordinate metadata filename.
    coord_name = Path(args.coords_path).stem
    suffix = coord_name.split("_")[-2] + "_" + coord_name.split("_")[-1]

    df_model_local = df[
        ["volume_id"] + [c for c in df.columns if c.startswith("model_local")]
    ].copy()

    df_model_local.rename(
        columns={
            c: c.replace("model_local_", "")
            for c in df_model_local.columns
            if c.startswith("model_local")
        },
        inplace=True,
    )

    df_model_local.to_parquet(
        output_dir / f"results_model_local_val_500_{suffix}.parquet", index=False
    )

    df_model_local.to_csv(
        output_dir / f"results_model_local_val_500_{suffix}.csv", index=False
    )

    summary = {}

    for prefix, d in [("model_local", df_model_local)]:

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
        Print aggregated evaluation statistics for one model.

        Input:
            name: Display name of the evaluated model.
            prefix: Prefix used for the corresponding summary metrics.

        Output:
            None. Prints formatted metric statistics to the console.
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
    with open(output_dir / f"summary_{suffix}.json", "w") as f:
        json.dump(summary, f, indent=4)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn", force=True)
    main()

# Example commands:
# python inference_densenet_calculate_all_volumes_local_only.py
