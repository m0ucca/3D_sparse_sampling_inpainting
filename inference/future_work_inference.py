#!/usr/bin/env python3
"""
DenseNet inference and evaluation for 3D H&E volumes.

Main stages:
1. Load input, ground-truth, and global volumes.
2. Run local and global DenseNet inference on overlapping patches.
3. Reconstruct volumes using Gaussian-weighted fusion.
4. Calculate PSNR, SSIM, and HFEN metrics.
5. Save tagged metrics as a JSON file.
6. Visualize the results in Napari.

Input:
    HDF5 volumes, model checkpoints, and patch metadata.

Output:
    Tagged JSON metrics file and interactive Napari visualization.

Usage:
    python future_work_inference.py --volume <INPUT_VOLUME> \
        --downsampled_path <GLOBAL_VOLUME> --tag <TAG>

    Optional arguments:
        --model_path_local <PATH_TO_LOCAL_CHECKPOINT>
        --model_path_global <PATH_TO_GLOBAL_CHECKPOINT>
        --volume <PATH_TO_INPUT_VOLUME>
        --coords_path <PATH_TO_COORDINATES>
        --downsampled_path <PATH_TO_GLOBAL_VOLUME>
        --tag <TAG>
        --sparse
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import h5py
import napari
import numpy as np
import torch

sys.path.append(os.path.abspath(".."))
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from src.model_densenet import DenseNet, DenseNet_with_global

# =========================================================
# CONFIGURATION
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",  # supports H, E, HE
    "n_heads": 4,
}


# =========================================================
# GAUSSIAN WEIGHTS (for overlap fusion)
# =========================================================
def gaussian_1d(length, sigma=None):
    """
    Generate one-dimensional Gaussian weights.

    Args:
        length: Number of elements.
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
    Generate a three-dimensional Gaussian weighting volume.

    Args:
        dz: Z dimension of the patch.
        dy: Y dimension of the patch.
        dx: X dimension of the patch.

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
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    """
    Calculate the Peak Signal-to-Noise Ratio.

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        max_val: Maximum intensity value. If None, the maximum of gt is used.

    Returns:
        PSNR value.
    """
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate SSIM slice-wise along the Z-axis.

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
        sigma: Standard deviation of the Gaussian filter.

    Returns:
        HFEN value.
    """
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol):
    """
    Run inference for a single input patch.

    Args:
        model: DenseNet model used for inference.
        patch: Input image patch as a NumPy array.
        g_vol: Global volume tensor or None for the local model.

    Returns:
        Model prediction as a NumPy array.
    """
    if g_vol is None:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)

        with torch.inference_mode():
            with torch.cuda.amp.autocast():
                pred = model(patch)
    else:
        patch = torch.from_numpy(patch).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.cuda.amp.autocast():
                pred = model(patch, g_vol)

    return pred[0].cpu().numpy()


# =========================================================
# MAIN
# =========================================================
def main():
    """
    Load data and models, reconstruct the volume, calculate metrics,
    save the results, and visualize the reconstructions.

    Returns:
        None.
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
        "--volume", default="/home/rishabh/Desktop/future_work_data/xxx.h5"
    )
    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json",
    )
    parser.add_argument(
        "--downsampled_path",
        default="/media/rishabh/home/Desktop/future_work_data/xxx.h5",
    )
    parser.add_argument("--tag", type=str, required=True)
    parser.add_argument("--sparse", action="store_true")

    args = parser.parse_args()

    print(f"Device: {device}")

    # =====================================================
    # IDENTIFY VOLUME
    # =====================================================
    volume_path = Path(args.volume)
    volume_id = "c002_B_subvol_006"

    print(f"Volume ID: {volume_id}")

    # =====================================================
    # PATHS
    # =====================================================
    input_path = volume_path
    full_path = "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/c002_B_subvol_006.h5"
    global_path = Path(args.downsampled_path)
    print(f"Input: {input_path}")
    print(f"Full GT: {full_path}")
    print(f"Global: {global_path}")

    # =====================================================
    # LOAD FULL GROUND TRUTH VOLUME
    # =====================================================
    print(f"Loading GT volume from: {full_path}")

    with h5py.File(full_path, "r") as f_gt:
        if model_config["channels"] == "H":
            gt = f_gt["H"][:]  # shape: (Z, Y, X)

        elif model_config["channels"] == "E":
            gt = f_gt["E"][:]

        elif model_config["channels"] == "HE":
            gt_h = f_gt["H"][:]
            gt_e = f_gt["E"][:]
            gt = np.stack([gt_h, gt_e], axis=0)  # (2, Z, Y, X)

        else:
            raise ValueError("Invalid channels config")
    gt = gt.astype(np.float32)
    print(f"GT shape: {gt.shape}")

    # =====================================================
    # LOAD INPUT VOLUME
    # =====================================================
    with h5py.File(input_path, "r") as f_input:
        if model_config["channels"] == "H":
            input = f_input["H"][:].astype(np.float32)

        elif model_config["channels"] == "E":
            input = f_input["E"][:].astype(np.float32)

        elif model_config["channels"] == "HE":
            h = f_input["H"][:]
            e = f_input["E"][:]
            input = np.stack([h, e], axis=0).astype(np.float32)

    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    # =====================================================
    # LOAD MODELS
    # =====================================================
    print("Loading model...")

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
    # DETERMINE FULL VOLUME SIZE
    # =====================================================
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in meta)

    channels = model_config["channels"]
    out_ch = 2 if channels == "HE" else 1

    # =====================================================
    # ALLOCATION
    # =====================================================
    recon_global = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_global = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)
    recon_local = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight_local = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    # =====================================================
    # RECONSTRUCTION LOOP
    # =====================================================
    print(f"Reconstructing {len(meta)} patches...")

    dz, dy, dx = meta[0]["patch_size"]

    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    for item in tqdm(meta, total=len(meta), desc="Reconstructing volume", unit="patch"):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        patch = input[:, z : z + dz, y : y + dy, x : x + dx]
        pred_local = run_model(model_local, patch, None)
        pred_global = run_model(model_global, patch, g_vol)

        recon_global[:, z : z + dz, y : y + dy, x : x + dx] += pred_global * w_exp
        recon_local[:, z : z + dz, y : y + dy, x : x + dx] += pred_local * w_exp

        weight_global[:, z : z + dz, y : y + dy, x : x + dx] += w
        weight_local[:, z : z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZATION
    # =====================================================
    print("Normalizing final volumes...")
    recon_global = recon_global / (weight_global + 1e-8)
    recon_local = recon_local / (weight_local + 1e-8)

    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    print("\n===== METRICS =====")

    def eval_all(name, pred):
        """
        Calculate PSNR, SSIM, and HFEN for both H and E channels.

        Args:
            name: Name of the evaluated volume.
            pred: Predicted volume.

        Returns:
            Dictionary containing channel-wise and mean metrics.
        """
        print(f"\n{name}")
        print("\nH channel:")
        psnr_h = psnr(gt[0], pred[0])
        print("PSNR:", psnr_h)
        ssim_h = ssim_3d(gt[0], pred[0])
        print("SSIM:", ssim_h)
        hfen_h = hfen_3d(gt[0], pred[0])
        print("HFEN:", hfen_h)

        print("\nE channel:")
        psnr_e = psnr(gt[1], pred[1])
        print("PSNR:", psnr_e)
        ssim_e = ssim_3d(gt[1], pred[1])
        print("SSIM:", ssim_e)
        hfen_e = hfen_3d(gt[1], pred[1])
        print("HFEN:", hfen_e)

        print("\nMEAN:")
        psnr_mean = (psnr_h + psnr_e) / 2
        ssim_mean = (ssim_h + ssim_e) / 2
        hfen_mean = (hfen_h + hfen_e) / 2

        print("PSNR:", psnr_mean)
        print("SSIM:", ssim_mean)
        print("HFEN:", hfen_mean)
        return {
            "H_PSNR": float(psnr_h),
            "H_SSIM": float(ssim_h),
            "H_HFEN": float(hfen_h),
            "E_PSNR": float(psnr_e),
            "E_SSIM": float(ssim_e),
            "E_HFEN": float(hfen_e),
            "MEAN_PSNR": float(psnr_mean),
            "MEAN_SSIM": float(ssim_mean),
            "MEAN_HFEN": float(hfen_mean),
        }

    metrics_local = eval_all("LOCAL", recon_local)
    metrics_global = eval_all("GLOBAL", recon_global)
    metrics_input = eval_all("INPUT", input)
    safe_tag = args.tag.replace(" ", "_").replace("/", "_")
    output_dir = volume_path.parent

    metrics_filename = output_dir / f"metrics_{volume_id}_{safe_tag}.json"

    final_metrics_dict = {
        "volume_id": volume_id,
        "tag": args.tag,
        "is_sparse": args.sparse,
        "INPUT": metrics_input,
        "LOCAL_MODEL": metrics_local,
        "GLOBAL_MODEL": metrics_global,
    }

    with open(metrics_filename, "w") as f_json:
        json.dump(final_metrics_dict, f_json, indent=4)
    print(f"\n[+] Metrics saved under: {metrics_filename}")

    # =====================================================
    # VISUALIZATION
    # =====================================================
    print("Launching Napari...")

    viewer = napari.Viewer(ndisplay=2)
    viewer.dims.axis_labels = ["Z", "Y", "X"]
    voxel_size = (0.896, 0.896, 0.896)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "µm"
    if args.sparse:
        input_voxel_size = (voxel_size[0] * 4, voxel_size[1], voxel_size[2])
    else:
        input_voxel_size = voxel_size

    # HE
    if model_config["channels"] == "HE":
        viewer.add_image(
            gt[0],
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            gt[1],
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        # Input volume
        viewer.add_image(
            input[0],
            name="Input H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=input_voxel_size,
        )

        viewer.add_image(
            input[1],
            name="Input E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=input_voxel_size,
        )
        # PREDICTION LOCAL
        viewer.add_image(
            recon_local[0],
            name="Pred DenseUnet H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            recon_local[1],
            name="Pred DenseUnet E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        # PREDICTION GLOBAL
        viewer.add_image(
            recon_global[0],
            name="Pred DenseUnet+Global H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            recon_global[1],
            name="Pred DenseUnet+Global E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
    elif model_config["channels"] == "H":
        viewer.add_image(
            gt,
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            input,
            name="Interpolation H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=input_voxel_size,
        )
        viewer.add_image(
            recon_local[0],
            name="Pred DenseUnet H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            recon_global[0],
            name="Pred DenseUnet+Global H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
    elif model_config["channels"] == "E":
        viewer.add_image(
            gt,
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            input,
            name="Interpolation E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=input_voxel_size,
        )
        viewer.add_image(
            recon_local[0],
            name="Pred DenseUnet E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            recon_global[0],
            name="Pred DenseUnet+Global E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
    else:
        raise ValueError("Invalid channel config")

    napari.run()


if __name__ == "__main__":
    main()

# Example commands:
# python future_work_inference.py --volume "/home/rishabh/Desktop/future_work_data/only_downsampled_z/c002_B_subvol_006_simulation_results_upscaled.h5" --downsampled_path "/home/rishabh/Desktop/future_work_data/only_downsampled_z/c002_B_subvol_006_simulation_results_downsampled.h5" --tag "only downsampled"

# python future_work_inference.py --volume "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5" --downsampled_path "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse_downsampled.h5" --tag "only degradation"
# python future_work_inference.py --volume "/home/rishabh/Desktop/future_work_data/only_degradation_inpainting/c002_B_subvol_006_simulation_results_no_sparse_sparse_interpolated.h5" --downsampled_path "/home/rishabh/Desktop/future_work_data/only_degradation_inpainting/c002_B_subvol_006_simulation_results_no_sparse_sparse_downsampled.h5" --tag "only degradation inpainting"

# python future_work_inference.py --volume "/home/rishabh/Desktop/future_work_data/degradation_and_downsampled/c002_B_subvol_006_simulation_results_sparse_upscaled.h5" --downsampled_path "/home/rishabh/Desktop/future_work_data/degradation_and_downsampled/c002_B_subvol_006_simulation_results_sparse_downsampled.h5" --tag "degradation_and_downsampling"
# python future_work_inference.py --model_path_global "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_anti_degradation/best_model.pth" --volume "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5" --downsampled_path "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse_downsampled.h5" --tag "only degradation trained"