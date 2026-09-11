"""
Multi-patch DenseNet inference and evaluation for 3D H&E volumes that calculates the metrics for one volume.

Main stages:
1. Load ground-truth, interpolated, and optional global volumes.
2. Load patch coordinates and the selected DenseNet architecture.
3. Run inference on overlapping patches with optional coordinate channels.
4. Reconstruct the full volume using Gaussian-weighted patch blending.
5. Calculate PSNR, SSIM, and HFEN for the model and interpolation baseline.

Input:
    HDF5 volumes, model checkpoints, and patch-coordinate metadata.

Output:
    Console output containing reconstruction and metric results.

Usage:
    python inference_densenet_calculate.py --model_path <PATH_TO_MODEL> \
        --volume <PATH_TO_VOLUME> --coords_path <PATH_TO_COORDS>

    Optional arguments:
        --model_path <PATH_TO_MODEL>
        --volume <PATH_TO_VOLUME>
        --coords_path <PATH_TO_COORDS>
        --index <PATCH_INDEX>
        --with_global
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
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from src.model_densenet import (DenseNet, DenseNet_Cord, DenseNet_with_global,
                                DenseNet_with_global_cord)

# =========================================================
# CONFIG
# =========================================================
# Use CUDA when available and otherwise fall back to CPU.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Shared architecture configuration for all supported model variants.
model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",  # Supports H, E, or HE.
    "n_heads": 4,
}


# =========================================================
# GAUSSIAN WEIGHTS (for patch blending)
# =========================================================
def gaussian_1d(length, sigma=None):
    """
    Create a 1D Gaussian window for smooth patch blending.

    Args:
        length: Number of elements in the Gaussian window.
        sigma: Standard deviation of the Gaussian. If None, it is
            derived from the window length.

    Returns:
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
    Create a separable 3D Gaussian weight volume.

    Args:
        dz, dy, dx: Size of the weight volume along z, y, and x.

    Returns:
        3D float32 NumPy array containing Gaussian blending weights.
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
        start_coord: Starting z, y, and x coordinates of the patch.
        volume_shape: Full volume dimensions (Z, Y, X).

    Returns:
        Patch with three additional normalized coordinate channels.
    """
    z0, y0, x0 = start_coord
    Z, Y, X = volume_shape

    dz, dy, dx = patch.shape[1:]

    # Normalize absolute voxel coordinates to the range [0, 1].
    z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)
    y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)
    x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

    # Create a 3D coordinate grid matching the spatial dimensions of the patch.
    zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

    coord = torch.stack([zz, yy, xx], dim=0).numpy().astype(np.float32)

    return np.concatenate([patch, coord], axis=0)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol):
    """
    Run inference for a single patch.

    Args:
        model: Loaded DenseNet model.
        patch: Input patch with shape (C, D, H, W).
        g_vol: Optional global volume tensor for global model variants.

    Returns:
        Model prediction as a NumPy array without the batch dimension.
    """
    # Add the batch dimension and move the patch to the inference device.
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
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    """
    Calculate the Peak Signal-to-Noise Ratio.

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        max_val: Maximum intensity value. If None, the maximum value
            of the ground truth is used.

    Returns:
        PSNR value in decibels.
    """
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate mean slice-wise SSIM along the z-axis.

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.

    Returns:
        Mean SSIM over all z-slices.
    """
    scores = []

    # Calculate 2D SSIM independently for every z-slice.
    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]

        scores.append(ssim(gt_z, pr_z, data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """
    Calculate the High-Frequency Error Norm (HFEN).

    Args:
        gt: Ground-truth volume.
        pred: Predicted volume.
        sigma: Standard deviation of the Laplacian-of-Gaussian filter.

    Returns:
        Normalized HFEN value.
    """
    # Apply a Laplacian-of-Gaussian filter to emphasize high-frequency
    # structural differences between the two volumes.
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    """
    Run multi-patch DenseNet inference and evaluate the reconstruction.

    Loads the ground-truth and interpolated volumes, selects the requested
    model variant, reconstructs the volume from overlapping patch predictions,
    and compares the reconstruction against the ground truth and interpolation
    baseline.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new_val_500/best_model.pth",
    )

    parser.add_argument(
        "--volume",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5",
    )

    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json",
    )

    parser.add_argument("--index", type=int, default=0)
    parser.add_argument(
        "--with_global", action="store_true"
    )  # Without this argument, inference does not use global information.
    parser.add_argument(
        "--with_cord", action="store_true"
    )  # Without this argument, inference does not use coordinate information.

    args = parser.parse_args()

    print(f"Device: {device}")

    # =====================================================
    # IDENTIFY VOLUME ID
    # =====================================================
    # Extract the common volume identifier from the input filename.
    volume_path = Path(args.volume)
    volume_id = volume_path.stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

    print(f"Volume ID: {volume_id}")

    # =====================================================
    # PATH SETUP
    # =====================================================
    # Construct paths for the interpolated input, ground truth,
    # and optional downsampled global volume.
    volume_dir = volume_path.parent
    base_dir = volume_dir.parent

    interp_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"
    global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"

    print(f"Interpolated: {interp_path}")
    print(f"GT: {full_path}")
    print(f"Global: {global_path}")

    # =====================================================
    # LOAD GROUND TRUTH
    # =====================================================
    # Load the required H&E channels according to the model configuration.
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
    # Load the corresponding interpolated volume used as model input.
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
    # Load patch coordinates and retain only entries belonging to this volume.
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError("No patches found for this volume")

    # =====================================================
    # LOAD MODEL
    # =====================================================
    print("Loading model...")
    path_parts = Path(args.model_path).parts

    # Select the appropriate architecture based on the global and coordinate
    # information flags and verify that the checkpoint path matches the model.
    if args.with_global:
        if args.with_cord:
            if "densenet_with_global_cord_exps_new" not in path_parts:
                raise ValueError(
                    f"model_path must be inside a 'densenet_with_global_cord_exps_new' directory. "
                    f"Got: {args.model_path}"
                )
            model = DenseNet_with_global_cord(
                num_dense_blocks=model_config["num_dense_blocks"],
                num_layers_per_block=model_config["num_layers_per_block"],
                channels=model_config["channels"],
                number_of_channels=model_config["number_of_channels"],
                n_heads=model_config["n_heads"],
            ).to(device)
            print("Model: DenseNet_with_global_cord")
        else:
            if "densenet_with_global_exps_new" not in path_parts:
                raise ValueError(
                    f"model_path must be inside a 'densenet_with_global_exps_new' directory. "
                    f"Got: {args.model_path}"
                )
            model = DenseNet_with_global(
                num_dense_blocks=model_config["num_dense_blocks"],
                num_layers_per_block=model_config["num_layers_per_block"],
                channels=model_config["channels"],
                number_of_channels=model_config["number_of_channels"],
                n_heads=model_config["n_heads"],
            ).to(device)
            print("Model: DenseNet_with_global")
    else:
        if args.with_cord:
            if "densenet_cord_exps_new" not in path_parts:
                raise ValueError(
                    f"model_path must be inside a 'densenet_cord_exps_new' directory. "
                    f"Got: {args.model_path}"
                )

            model = DenseNet_Cord(
                num_dense_blocks=model_config["num_dense_blocks"],
                num_layers_per_block=model_config["num_layers_per_block"],
                channels=model_config["channels"],
                number_of_channels=model_config["number_of_channels"],
                n_heads=model_config["n_heads"],
            ).to(device)
            print("Model: DenseNet_cord")

        else:
            if (
                "densenet_exps_new" not in path_parts
                and "densenet_exps_new_val_500" not in path_parts
            ):
                raise ValueError(
                    f"model_path must be inside a 'densenet_exps_new' directory. "
                    f"Got: {args.model_path}"
                )

            model = DenseNet(
                num_dense_blocks=model_config["num_dense_blocks"],
                num_layers_per_block=model_config["num_layers_per_block"],
                channels=model_config["channels"],
                number_of_channels=model_config["number_of_channels"],
                n_heads=model_config["n_heads"],
            ).to(device)
            print("Model: DenseNet")

    # Load the EMA weights stored in the checkpoint and switch to evaluation mode.
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # LOAD DOWNSAMPLED GLOBAL VOLUME
    # =====================================================
    if args.with_global:
        # Load the global H&E information together with the confidence map.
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

            # Add the batch dimension and move the global volume to the device.
            g_vol = torch.from_numpy(g_vol.astype(np.float32)).unsqueeze(0).to(device)
    else:
        g_vol = None

    # =====================================================
    # VOLUME SIZE
    # =====================================================
    # Determine the reconstruction size from the spatial extent of all patches.
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in meta)

    out_ch = 2 if model_config["channels"] == "HE" else 1

    # =====================================================
    # ALLOCATE OUTPUT
    # =====================================================
    # Store both the weighted predictions and accumulated blending weights.
    recon = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    # =====================================================
    # GAUSSIAN WINDOW
    # =====================================================
    # Generate a spatially varying weight that gives patch centers higher
    # importance than patch boundaries during reconstruction.
    dz, dy, dx = meta[0]["patch_size"]
    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    # =====================================================
    # RECONSTRUCTION LOOP
    # =====================================================
    print("Running patch inference...")

    # Run inference for every patch and accumulate the weighted predictions.
    for item in tqdm(meta, total=len(meta), desc="Reconstructing volume", unit="patch"):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        patch = interp[:, z : z + dz, y : y + dy, x : x + dx]

        # Append normalized spatial coordinates when using the coordinate-aware model.
        if args.with_cord:
            patch = add_coordinate_channels(patch, (z, y, x), (Z, Y, X))

        pred = run_model(model, patch, g_vol)

        # Blend overlapping predictions using Gaussian weights.
        recon[:, z : z + dz, y : y + dy, x : x + dx] += pred * w_exp
        weight[:, z : z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZATION
    # =====================================================
    # Normalize the accumulated predictions by the accumulated blending weights.
    recon = recon / (weight + 1e-8)

    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    print("\n===== METRICS =====")

    def eval_all(name, pred):
        """
        Calculate and print H&E reconstruction metrics.

        Args:
            name: Name of the evaluated method.
            pred: Predicted or baseline H&E volume.

        Returns:
            None. The calculated metrics are printed to the console.
        """
        print(f"\n{name}")

        # Evaluate the hematoxylin channel.
        print("\nH channel:")
        psnr_h = psnr(gt[0], pred[0])
        print("PSNR:", psnr_h)
        ssim_h = ssim_3d(gt[0], pred[0])
        print("SSIM:", ssim_h)
        hfen_h = hfen_3d(gt[0], pred[0])
        print("HFEN:", hfen_h)

        # Evaluate the eosin channel.
        print("\nE channel:")
        psnr_e = psnr(gt[1], pred[1])
        print("PSNR:", psnr_e)
        ssim_e = ssim_3d(gt[1], pred[1])
        print("SSIM:", ssim_e)
        hfen_e = hfen_3d(gt[1], pred[1])
        print("HFEN:", hfen_e)

        # Calculate the mean metric across the H&E channels.
        print("\nMEAN:")
        psnr_mean = (psnr_h + psnr_e) / 2
        ssim_mean = (ssim_h + ssim_e) / 2
        hfen_mean = (hfen_h + hfen_e) / 2

        print("PSNR:", psnr_mean)
        print("SSIM:", ssim_mean)
        print("HFEN:", hfen_mean)

    eval_all("MODEL", recon)
    eval_all("INTERPOLATION", interp)


if __name__ == "__main__":
    main()


# Example commands:
# python inference_densenet_calculate.py
# python inference_densenet_calculate.py --with_global --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth"
# python inference_densenet_calculate.py --with_cord --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_cord_exps_new/best_model.pth"
# python inference_densenet_calculate.py --with_global --with_cord --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_cord_exps_new/best_model.pth"