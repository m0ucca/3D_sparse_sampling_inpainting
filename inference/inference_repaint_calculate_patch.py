"""
Diffusion Reconstruction Evaluation singel patch
------------------------------------
Runs a trained diffusion model repaint) on a selected 3D H&E patch and evaluates the
reconstruction against the corresponding ground-truth patch using PSNR, SSIM,
and HFEN.

Input:
    - Trained diffusion model checkpoint.
    - Sparse H&E HDF5 volume.
    - Corresponding full ground-truth H&E HDF5 volume.
    - JSON file containing patch coordinates and sizes.

Output:
    - Reconstructed patch.
    - Printed PSNR, SSIM, and HFEN values for H, E, and mean H&E channels.

Usage:
    python inference_repaint_calculate_patch.py

    Optional arguments:
        --model_path <PATH_TO_MODEL_CHECKPOINT>
        --volume <PATH_TO_SPARSE_VOLUME>
        --coords_path <PATH_TO_PATCH_METADATA>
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
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "channels": "HE",  # Supports H, E, and HE channels.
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
    """Dictionary-based configuration object with attribute-style access."""

    def __getattr__(self, key):
        try:
            value = self[key]
            if isinstance(value, dict):
                return Config(value)
            return value
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value

    def get(self, key, default=None):
        return super().get(key, default)

    def pget(self, path, default=None):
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
            "jump_n_sample": 10,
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
    Create a mask indicating the known z-slices in a sparse volume.

    Args:
        z_start: Global z-coordinate of the patch start.
        depth: Number of z-slices in the patch.
        height: Height of the patch.
        width: Width of the patch.
        channels: Number of image channels.
        stride: Sampling interval between known z-slices.

    Returns:
        Float32 mask with shape (channels, depth, height, width), where known
        slices contain ones and missing slices contain zeros.
    """
    mask = np.zeros((channels, depth, height, width), dtype=np.float32)
    for local_z in range(depth):
        global_z = z_start + local_z
        if global_z % stride == 0:
            mask[:, local_z, :, :] = 1.0
    return mask


# =========================================================
# LOAD PATCH
# =========================================================


def load_patch(f, z, y, x, dz, dy, dx, channels):
    """
    Load a 3D patch from an HDF5 file.

    Args:
        f: Open HDF5 file handle containing H and E datasets.
        z: Starting z-coordinate of the patch.
        y: Starting y-coordinate of the patch.
        x: Starting x-coordinate of the patch.
        dz: Patch depth along the z-axis.
        dy: Patch height along the y-axis.
        dx: Patch width along the x-axis.
        channels: Channel selection, either H, E, or HE.

    Returns:
        H, E, or stacked H&E patch as a float32 NumPy array.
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
    Run diffusion inference for a single 3D patch.

    Args:
        model: Trained diffusion model.
        diffusion: Configured Gaussian diffusion process.
        patch_tensor: Input patch tensor normalized to [-1, 1].
        mask_tensor: Mask identifying the known input voxels.

    Returns:
        Reconstructed patch as a NumPy array with values clipped to [0, 1].
    """
    result = diffusion.p_sample_loop(
        model,
        shape=patch_tensor.shape,
        model_kwargs={"gt": patch_tensor, "gt_keep_mask": mask_tensor},
        device=device,
        progress=True,  # Keep the progress bar for the diffusion steps.
        return_all=False,
        conf=conf,
    )

    pred = result.detach().cpu().numpy()
    pred = pred[0]  # Remove batch dimension.

    # Convert the model output from [-1, 1] back to the normalized [0, 1] range.
    pred = (pred + 1.0) / 2.0
    pred = np.clip(pred, 0, 1)

    return pred


# =========================================================
# METRICS
# =========================================================


def psnr(gt, pred, max_val=None):
    """Calculate the peak signal-to-noise ratio between ground truth and prediction."""
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """
    Calculate the mean slice-wise structural similarity over the z-axis.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with the same shape as the ground truth.

    Returns:
        Mean SSIM across all z-slices.
    """
    scores = []
    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]
        scores.append(ssim(gt_z, pr_z, data_range=1))
    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.0):
    """
    Calculate the high-frequency error norm using a Laplacian-of-Gaussian filter.

    Args:
        gt: Ground-truth volume with shape (Z, Y, X).
        pred: Predicted volume with the same shape as the ground truth.
        sigma: Standard deviation of the Gaussian kernel.

    Returns:
        HFEN value measuring the difference between high-frequency structures.
    """
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)
    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# MAIN
# =========================================================


def main():
    """Load a selected patch, run diffusion reconstruction, and calculate metrics."""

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
    parser.add_argument("--index", type=int, default=400)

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
    # PATHS
    # =====================================================
    base_dir = volume_path.parent.parent
    sparse_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"

    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    # Select patch metadata belonging to the current volume.
    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    if args.index >= len(meta):
        raise ValueError(
            f"Index {args.index} is out of bounds for volume {volume_id} (max {len(meta)-1})"
        )

    item = meta[args.index]
    z, y, x = item["start_coord"]
    dz, dy, dx = item["patch_size"]

    print(f"Selected Patch Index: {args.index} | Coordinates: Z={z}, Y={y}, X={x}")

    # =====================================================
    # LOAD SPECIFIC PATCH FROM FULL GT AND SPARSE
    # =====================================================
    print("Loading Ground Truth and Sparse Patch...")
    with h5py.File(full_path, "r") as f_gt:
        gt_patch = load_patch(f_gt, z, y, x, dz, dy, dx, model_config["channels"])

    with h5py.File(sparse_path, "r") as f_sparse:
        sparse_patch = load_patch(
            f_sparse, z, y, x, dz, dy, dx, model_config["channels"]
        )

    print(f"Patch shape: {gt_patch.shape}")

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

    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # CREATE DIFFUSION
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
    # RECONSTRUCT SINGLE PATCH
    # =====================================================
    print(f"\nReconstructing patch...")

    patch_tensor = torch.from_numpy(sparse_patch).unsqueeze(0).to(device)

    # Convert the normalized input from [0, 1] to the model range [-1, 1].
    patch_tensor = patch_tensor * 2.0 - 1.0

    C, D, H, W = sparse_patch.shape
    mask = create_mask(z_start=z, depth=D, height=H, width=W, channels=C, stride=5)
    mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(device)

    # Run diffusion reconstruction while displaying the sampling progress.
    pred_patch = run_model(model, diffusion, patch_tensor, mask_tensor)

    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    print("\n===== METRICS =====")

    def eval_all(name, pred, gt):
        """
        Calculate and print evaluation metrics for a reconstructed patch.

        Args:
            name: Name of the reconstruction being evaluated.
            pred: Predicted patch.
            gt: Ground-truth patch.

        Returns:
            None. Metrics are printed to the console.
        """
        print(f"\n{name}")

        if model_config["channels"] == "HE":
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
            print("PSNR:", (psnr_h + psnr_e) / 2)
            print("SSIM:", (ssim_h + ssim_e) / 2)
            print("HFEN:", (hfen_h + hfen_e) / 2)
        else:
            print(f"\n{model_config['channels']} channel:")
            print("PSNR:", psnr(gt[0], pred[0]))
            print("SSIM:", ssim_3d(gt[0], pred[0]))
            print("HFEN:", hfen_3d(gt[0], pred[0]))

    eval_all("SINGLE PATCH MODEL", pred_patch, gt_patch)


if __name__ == "__main__":
    main()
