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

from src.gaussian_diffusion_repaint import (GaussianDiffusion, LossType,
                                            ModelMeanType, ModelVarType,
                                            get_named_beta_schedule)
from src.model_repaint import Diff

# =========================================================
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "channels": "HE",  # IMPORTANT: now supports H, E, HE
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
    def __getattr__(self, key):
        try:
            value = self[key]
            # nested dict -> auto wrap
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

    mask = np.zeros((channels, depth, height, width), dtype=np.float32)

    for local_z in range(depth):

        global_z = z_start + local_z

        if global_z % stride == 0:
            mask[:, local_z, :, :] = 1.0

    return mask


# =========================================================
# GAUSSIAN WEIGHTS (for overlap fusion)
# =========================================================
def gaussian_1d(length, sigma=None):
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g


def gaussian_3d(dz, dy, dx):
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# LOAD PATCH
# =========================================================
def load_patch(f, z, y, x, dz, dy, dx, channels):
    """
    Loads a 3D patch from H5 file.
    Supports H, E, HE channels.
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
    Runs inference for a single patch.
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

    pred = result.detach().cpu().numpy()
    pred = pred[0]  # removes batch dim
    # [-1,1] -> [0,1]
    pred = (pred + 1.0) / 2.0
    pred = np.clip(pred, 0, 1)

    return pred


# =========================================================
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    """Peak Signal-to-Noise Ratio."""
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val**2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """Computes SSIM slice-wise along Z-axis."""
    scores = []

    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]

        scores.append(ssim(gt_z, pr_z, data_range=1))

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.0):
    """High Frequency Error Norm using Laplacian of Gaussian."""
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# MAIN
# =========================================================
def main():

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
    # PATHS
    # =====================================================

    base_dir = volume_path.parent.parent  # test/
    sparse_path = volume_path  # already given full file

    full_path = base_dir / "full" / f"{volume_id}.h5"

    print(f"Sparse: {sparse_path}")
    print(f"Full GT:       {full_path}")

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
    # LOAD SPARSE MODEL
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

    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()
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
    recon = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)
    # =====================================================
    # CREATE DIFFUSION
    # =====================================================
    betas = get_named_beta_schedule(
        "linear", model_config["diffusion_steps"], use_scale=True
    )

    diffusion = GaussianDiffusion(
        betas=betas,
        model_mean_type=ModelMeanType.EPSILON,
        model_var_type=ModelVarType.LEARNED,  # or FIXED_SMALL
        loss_type=LossType.MSE,
        conf=conf,
    )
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

        patch = sparse[:, z : z + dz, y : y + dy, x : x + dx]
        patch_tensor = torch.from_numpy(patch).unsqueeze(0).to(device)
        # [0,1] -> [-1,1]
        patch_tensor = patch_tensor * 2.0 - 1.0
        C, D, H, W = patch.shape
        mask = create_mask(z_start=z, depth=D, height=H, width=W, channels=C, stride=5)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0).to(device)
        pred = run_model(model, diffusion, patch_tensor, mask_tensor)
        recon[:, z : z + dz, y : y + dy, x : x + dx] += pred * w_exp
        weight[:, z : z + dz, y : y + dy, x : x + dx] += w
    # =====================================================
    # NORMALIZATION
    # =====================================================
    print("Normalizing final volume...")

    recon = recon / (weight + 1e-8)
    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    print("\n===== METRICS =====")

    def eval_all(name, pred):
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

    eval_all("MODEL", recon)


if __name__ == "__main__":
    main()

# python inference_repaint_calculate.py
