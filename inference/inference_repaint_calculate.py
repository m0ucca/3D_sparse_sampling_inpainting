"""
RePaint 3D Volume Reconstruction and Evaluation
------------------------------------------------
Reconstructs H&E volumes from sparse HDF5 inputs using a trained RePaint
diffusion model with overlapping patches and Gaussian blending.

Input:
    - Sparse HDF5 volume containing H and E channels.
    - Full HDF5 ground-truth volume.
    - JSON file containing patch coordinates.
    - Trained RePaint model checkpoint.

Output:
    - Reconstructed H&E volume evaluated using PSNR, SSIM, and HFEN.
    - Printed per-channel and mean H&E metrics.

Usage:
    python inference_repaint_calculate.py

    Optional arguments:
        --model_path <PATH_TO_MODEL_CHECKPOINT>
        --volume <PATH_TO_SPARSE_VOLUME>
        --coords_path <PATH_TO_PATCH_COORDINATES>
        --index <PATCH_INDEX>
"""

import argparse
import json
import re
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

from src.gaussian_diffusion_repaint import (
    GaussianDiffusion,
    LossType,
    ModelMeanType,
    ModelVarType,
    get_named_beta_schedule,
)
from src.model_repaint import Diff

# =========================================================
# CONFIGURATION
# =========================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "channels": "HE",  # Supports H, E, or HE input channels.
    "image_size": 128,
    "model_channels": 32,
    "num_res_blocks": 2,
    "dropout": 0,
    "channel_mult": (1, 1, 2, 3, 4),
    "use_scale_shift_norm": True,
    "diffusion_steps": 1000,
    "num_heads": 8,
}


class Config(dict):
    """
    Dictionary with attribute-style access for nested configuration values.

    Nested dictionaries are automatically converted to Config objects when
    accessed through attributes.
    """

    def __getattr__(self, key):
        try:
            value = self[key]
            if isinstance(value, dict):
                # Convert nested dictionaries to Config objects on access.
                return Config(value)
            return value
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value

    def get(self, key, default=None):
        return super().get(key, default)

    def pget(self, path, default=None):
        """
        Retrieve a nested configuration value using a dot-separated path.

        Args:
            path: Dot-separated path to the requested configuration value.
            default: Value returned if the path does not exist.

        Returns:
            Configuration value at the requested path, or the default value.
        """
        cur = self

        for part in path.split("."):
            if isinstance(cur, dict):
                cur = cur.get(part)
            else:
                return default

            if cur is None:
                return default

        return cur


conf = Config(
    {
        "inpa_inj_sched_prev": True,
        "inpa_inj_sched_prev_cumnoise": False,
        "schedule_jump_params": {
            "t_T": 250,
            "n_sample": 1,
            "jump_length": 10,
            "jump_n_sample": 2,
        },
        "inpa_inj_time_shift": 1,
        "debug": {"num_timesteps": 0},
    }
)


# =========================================================
# CALCULATE MASK
# =========================================================


def create_mask(z_start, depth, height, width, channels, stride=5):
    """
    Create a mask identifying the known sparse Z-slices within a patch.

    Args:
        z_start: Global Z-coordinate at which the patch starts.
        depth: Number of Z-slices in the patch.
        height: Patch height in voxels.
        width: Patch width in voxels.
        channels: Number of image channels.
        stride: Sampling interval of the sparse input.

    Returns:
        Float32 mask of shape (C, Z, Y, X), with 1 for known slices
        and 0 for missing slices.
    """
    mask = np.zeros((channels, depth, height, width), dtype=np.float32)

    # Mark slices whose global Z-coordinate corresponds to a known slice.
    for local_z in range(depth):
        global_z = z_start + local_z

        if global_z % stride == 0:
            mask[:, local_z, :, :] = 1.0

    return mask


# =========================================================
# GAUSSIAN WEIGHTS
# =========================================================


def gaussian_1d(length, sigma=None):
    """
    Create a normalized Gaussian-shaped weighting vector.

    Args:
        length: Number of elements in the weighting vector.
        sigma: Standard deviation of the Gaussian. Defaults to length / 6.

    Returns:
        One-dimensional Gaussian weighting array.
    """
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2

    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def gaussian_3d(dz, dy, dx):
    """
    Create separable 3D Gaussian blending weights for a patch.

    Args:
        dz: Patch depth along the Z-axis.
        dy: Patch height along the Y-axis.
        dx: Patch width along the X-axis.

    Returns:
        Float32 array of shape (dz, dy, dx) containing Gaussian weights.
    """
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    # Combine independent 1D Gaussian weights into a 3D weighting volume.
    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# LOAD PATCH
# =========================================================


def load_patch(f, z, y, x, dz, dy, dx, channels):
    """
    Load a 3D H&E patch from an open HDF5 file.

    Args:
        f: Open HDF5 file handle.
        z: Starting Z-coordinate of the patch.
        y: Starting Y-coordinate of the patch.
        x: Starting X-coordinate of the patch.
        dz: Patch depth along the Z-axis.
        dy: Patch height along the Y-axis.
        dx: Patch width along the X-axis.
        channels: Channel configuration: H, E, or HE.

    Returns:
        Float32 patch with shape (Z, Y, X) for a single channel or
        (C, Z, Y, X) for the HE configuration.
    """
    if channels == "H":
        return f["H"][z : z + dz, y : y + dy, x : x + dx].astype(np.float32)

    elif channels == "E":
        return f["E"][z : z + dz, y : y + dy, x : x + dx].astype(np.float32)

    elif channels == "HE":
        h = f["H"][z : z + dz, y : y + dy, x : x + dx]
        e = f["E"][z : z + dz, y : y + dy, x : x + dx]

        return np.stack([h, e], axis=0).astype(np.float32)


# =========================================================
# MODEL INFERENCE
# =========================================================


def run_model(model, diffusion, patch_tensor, mask_tensor):
    """
    Run RePaint diffusion inference for a single input patch.

    Args:
        model: Trained RePaint diffusion model.
        diffusion: Configured Gaussian diffusion process.
        patch_tensor: Sparse input patch normalized to [-1, 1].
        mask_tensor: Binary mask identifying known input slices.

    Returns:
        Reconstructed patch as a NumPy array normalized to [0, 1].
    """
    result = diffusion.p_sample_loop(
        model,
        shape=patch_tensor.shape,
        model_kwargs={"gt": patch_tensor, "gt_keep_mask": mask_tensor},
        device=device,
        progress=True,
        return_all=False,
        conf=conf,
    )

    # Remove the batch dimension and convert the model output to NumPy.
    pred = result.detach().cpu().numpy()
    pred = pred[0]  # removes batch dim
    # [-1,1] -> [0,1]
    pred = (pred + 1.0) / 2.0
    pred = np.clip(pred, 0, 1)

    return pred


# =========================================================
# EVALUATION METRICS
# =========================================================


def psnr(gt, pred, max_val=None):
    """
    Calculate Peak Signal-to-Noise Ratio (PSNR).

    Args:
        gt: Ground-truth image or volume.
        pred: Predicted image or volume.
        max_val: Maximum intensity value used for PSNR. Defaults to gt.max().

    Returns:
        PSNR value in decibels.
    """
    mse = np.mean((gt - pred) ** 2)

    if max_val is None:
        max_val = gt.max()

    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate mean 2D SSIM slice-by-slice along the Z-axis.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with shape (Z, Y, X).

    Returns:
        Mean SSIM across all Z-slices.
    """
    scores = []

    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]

        scores.append(ssim(gt_z, pr_z, data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.0):
    """
    Calculate the High-Frequency Error Norm (HFEN).

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with shape (Z, Y, X).
        sigma: Standard deviation of the Laplacian-of-Gaussian filter.

    Returns:
        HFEN value measuring the relative high-frequency reconstruction error.
    """
    # Apply the Laplacian-of-Gaussian filter to emphasize high-frequency structures.
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# MAIN
# =========================================================


def main():
    """Reconstruct a sparse H&E volume and evaluate the resulting volume."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/diff_exps_new/best_model.pth",
    )

    parser.add_argument(
        "--volume",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/sparse/c002_B_subvol_006_sparse5.h5",
    )

    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_25.json",
    )

    parser.add_argument("--index", type=int, default=0)

    args = parser.parse_args()

    print(f"Device: {device}")

    # =====================================================
    # IDENTIFY VOLUME
    # =====================================================

    volume_path = Path(args.volume)
    volume_id = Path(volume_path).stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)

    print(f"Volume ID: {volume_id}")

    # =====================================================
    # DEFINE PATHS
    # =====================================================

    base_dir = volume_path.parent.parent
    sparse_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"

    print(f"Sparse: {sparse_path}")
    print(f"Full GT:       {full_path}")

    # =====================================================
    # LOAD FULL GROUND-TRUTH VOLUME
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
    # LOAD SPARSE INPUT VOLUME
    # =====================================================

    with h5py.File(sparse_path, "r") as f_sparse:
        if model_config["channels"] == "H":
            sparse = f_sparse["H"][:].astype(np.float32)

        elif model_config["channels"] == "E":
            sparse = f_sparse["E"][:].astype(np.float32)

        elif model_config["channels"] == "HE":
            h = f_sparse["H"][:]
            e = f_sparse["E"][:]
            sparse = np.stack([h, e], axis=0).astype(np.float32)

    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================

    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    # =====================================================
    # LOAD MODEL
    # =====================================================

    print("Loading model...")

    model = Diff(
        image_size=model_config["image_size"],
        channels=model_config["channels"],
        model_channels=model_config["model_channels"],
        num_res_blocks=model_config["num_res_blocks"],
        dropout=model_config["dropout"],
        channel_mult=model_config["channel_mult"],
        conv_resample=True,
        dims=3,
        use_checkpoint=False,
        use_fp16=False,
        use_scale_shift_norm=model_config["use_scale_shift_norm"],
        resblock_updown=False,
        diffusion_steps=model_config["diffusion_steps"],
        num_heads=model_config["num_heads"],
    ).to(device)

    # Load the EMA weights used for inference.
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # DETERMINE OUTPUT VOLUME SIZE
    # =====================================================

    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in meta)

    channels = model_config["channels"]
    out_ch = 2 if channels == "HE" else 1

    # =====================================================
    # ALLOCATE RECONSTRUCTION ARRAYS
    # =====================================================

    recon = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    # =====================================================
    # CREATE DIFFUSION PROCESS
    # =====================================================

    betas = get_named_beta_schedule(
        "linear", model_config["diffusion_steps"], use_scale=True
    )

    diffusion = GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.LEARNED,
        loss_type=LossType.MSE,
        conf=conf,
    )

    # =====================================================
    # RECONSTRUCT VOLUME
    # =====================================================

    print(f"Reconstructing {len(meta)} patches...")

    dz, dy, dx = meta[0]["patch_size"]

    # Generate Gaussian weights used to blend overlapping patch predictions.
    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    for item in tqdm(meta, total=len(meta), desc="Reconstructing volume", unit="patch"):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        # Extract the sparse patch using the stored patch coordinates.
        patch = sparse[:, z : z + dz, y : y + dy, x : x + dx]

        patch_tensor = torch.from_numpy(patch).unsqueeze(0).to(device)

        # Convert normalized input values from [0, 1] to the model range [-1, 1].
        patch_tensor = patch_tensor * 2.0 - 1.0

        C, D, H, W = patch.shape
        mask = create_mask(z_start=z, depth=D, height=H, width=W, channels=C, stride=5)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(device)

        # Reconstruct the current patch with the RePaint diffusion model.
        pred = run_model(model, diffusion, patch_tensor, mask_tensor)

        # Accumulate the prediction and its Gaussian blending weights.
        recon[:, z : z + dz, y : y + dy, x : x + dx] += pred * w_exp
        weight[:, z : z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZE RECONSTRUCTION
    # =====================================================

    print("Normalizing final volume...")

    # Divide by the accumulated blending weights to obtain the fused volume.
    recon = recon / (weight + 1e-8)

    # =====================================================
    # EVALUATE RECONSTRUCTION
    # =====================================================

    print("\n===== METRICS =====")

    def eval_all(name, pred):
        """
        Calculate and print PSNR, SSIM, and HFEN for the reconstructed volume.

        Args:
            name: Name of the reconstruction shown in the output.
            pred: Predicted volume in channel-first format.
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

        # Average the H and E metrics to obtain a single H&E score.
        psnr_mean = (psnr_h + psnr_e) / 2
        ssim_mean = (ssim_h + ssim_e) / 2
        hfen_mean = (hfen_h + hfen_e) / 2

        print("PSNR:", psnr_mean)
        print("SSIM:", ssim_mean)
        print("HFEN:", hfen_mean)

    eval_all("MODEL", recon)


if __name__ == "__main__":
    main()

# Example commands:
# python inference_repaint_calculate.py
