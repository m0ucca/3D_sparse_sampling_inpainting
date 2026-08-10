import torch
import numpy as np
import argparse
import h5py
import json
from pathlib import Path
import re
import sys
import os

sys.path.append(os.path.abspath(".."))
from src.model_densenet import DenseNet, DenseNet_with_global, DenseNet_Cord, DenseNet_with_global_cord
from tqdm import tqdm

from skimage.metrics import structural_similarity as ssim
from scipy.ndimage import gaussian_laplace


# =========================================================
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",   # supports H, E, HE
    "n_heads": 4
}


# =========================================================
# GAUSSIAN WEIGHTS (for patch blending)
# =========================================================
def gaussian_1d(length, sigma=None):
    """Creates a 1D Gaussian window for smooth blending."""
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g


def gaussian_3d(dz, dy, dx):
    """Creates a 3D Gaussian weight volume."""
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (
        gz[:, None, None] *
        gy[None, :, None] *
        gx[None, None, :]
    ).astype(np.float32)
# =========================================================
# ADD COORDINATES
# =========================================================
def add_coordinate_channels(patch, start_coord, volume_shape):
    """
    patch: (C,D,H,W)
    """

    z0, y0, x0 = start_coord
    Z, Y, X = volume_shape

    dz, dy, dx = patch.shape[1:]

    z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)
    y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)
    x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

    zz, yy, xx = torch.meshgrid(
        z_coord,
        y_coord,
        x_coord,
        indexing="ij"
    )

    coord = torch.stack([zz, yy, xx], dim=0).numpy().astype(np.float32)

    return np.concatenate([patch, coord], axis=0)
# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch,g_vol):
    """
    Runs inference for a single patch.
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
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    """Peak Signal-to-Noise Ratio."""
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val ** 2) / (mse + 1e-8))


def ssim_3d(gt, pred):
    """Computes SSIM slice-wise along Z-axis."""
    scores = []

    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]

        scores.append(
            ssim(gt_z, pr_z, data_range=1)
        )

    return float(np.mean(scores))


def hfen_3d(gt, pred, sigma=1.5):
    """High Frequency Error Norm using Laplacian of Gaussian."""
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)

    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--model_path",
                        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new_val_500/best_model.pth")

    parser.add_argument("--volume",
                        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5")

    parser.add_argument("--coords_path",
                        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json")

    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--with_global", action="store_true") # without this argument it is inference without global information
    parser.add_argument("--with_cord", action="store_true") # without this argument it is inference without coord information

    args = parser.parse_args()

    print(f"Device: {device}")


    # =====================================================
    # IDENTIFY VOLUME ID
    # =====================================================
    volume_path = Path(args.volume)
    volume_id = volume_path.stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

    print(f"Volume ID: {volume_id}")


    # =====================================================
    # PATH SETUP
    # =====================================================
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
            interp = np.stack([f_interp["H"][:], f_interp["E"][:]], axis=0).astype(np.float32)


    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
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
            n_heads=model_config["n_heads"]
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
            n_heads=model_config["n_heads"]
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
                n_heads=model_config["n_heads"]
                ).to(device)    
            print("Model: DenseNet_cord")

        else:
            if "densenet_exps_new" not in path_parts and "densenet_exps_new_val_500" not in path_parts:
                raise ValueError(
                    f"model_path must be inside a 'densenet_exps_new' directory. "
                    f"Got: {args.model_path}"
                )

            model = DenseNet(
                num_dense_blocks=model_config["num_dense_blocks"],
                num_layers_per_block=model_config["num_layers_per_block"],
                channels=model_config["channels"],
                number_of_channels=model_config["number_of_channels"],
                n_heads=model_config["n_heads"]
                ).to(device)    
            print("Model: DenseNet")
    
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # LOAD DOWNSAMPLED GLOBAEL VOLUME 
    # =====================================================
    if args.with_global: 
        with h5py.File(global_path, "r", swmr=True, libver="latest") as f:

            if model_config["channels"] == "H":
                h = f["H"][:]
                confidence = f["confidence"][:]   

                g_vol = np.stack(
                    [h, confidence],
                    axis=0
                )
            elif model_config["channels"] == "E":
                e = f["E"][:]
                confidence = f["confidence"][:]   

                g_vol = np.stack(
                    [e, confidence],
                    axis=0
                )
            elif model_config["channels"] == "HE":

                h = f["H"][:]
                e = f["E"][:]

                confidence = f["confidence"][:]   

                g_vol = np.stack(
                    [h, e, confidence],
                    axis=0
                )
            g_vol = torch.from_numpy(g_vol.astype(np.float32)).unsqueeze(0).to(device)
    else:
        g_vol=None
    # =====================================================
    # VOLUME SIZE
    # =====================================================
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in meta)
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in meta)

    out_ch = 2 if model_config["channels"] == "HE" else 1


    # =====================================================
    # ALLOCATE OUTPUT
    # =====================================================
    recon = np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
    weight = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)


    # =====================================================
    # GAUSSIAN WINDOW
    # =====================================================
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
    for item in tqdm(meta,total=len(meta), desc="Reconstructing volume", unit="patch"):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        patch = interp[:, z:z+dz, y:y+dy, x:x+dx]
        if args.with_cord:
            patch = add_coordinate_channels(
                patch,
                (z, y, x),
                (Z, Y, X)
            )

        pred = run_model(model, patch, g_vol)

        recon[:, z:z+dz, y:y+dy, x:x+dx] += pred * w_exp
        weight[:, z:z+dz, y:y+dy, x:x+dx] += w


    # =====================================================
    # NORMALIZATION
    # =====================================================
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
    eval_all("INTERPOLATION", interp)


if __name__ == "__main__":
    main()

#python inference_densenet_calculate.py 
#python inference_densenet_calculate.py --with_global --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth"
#python inference_densenet_calculate.py --with_cord --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_cord_exps_new/best_model.pth"
#python inference_densenet_calculate.py --with_global --with_cord --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_cord_exps_new/best_model.pth"