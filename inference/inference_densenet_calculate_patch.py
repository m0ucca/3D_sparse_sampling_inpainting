import torch
import numpy as np
import argparse
import h5py
import json
from pathlib import Path
import re
from src.model_densenet import DenseNet, DenseNet_with_global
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
# LOAD PATCH FROM VOLUME
# =========================================================
def load_patch(f, z, y, x, dz, dy, dx, channels):
    """
    Extracts a 3D patch from H5 volume.
    Always returns shape: (Channels, Depth, Height, Width)
    """
    if channels == "H":
        patch = f["H"][z:z+dz, y:y+dy, x:x+dx].astype(np.float32)
        return patch[None, ...] # Adds channel dim -> (1, D, H, W)
    elif channels == "E":
        patch = f["E"][z:z+dz, y:y+dy, x:x+dx].astype(np.float32)
        return patch[None, ...] # Adds channel dim -> (1, D, H, W)
    elif channels == "HE":
        h = f["H"][z:z+dz, y:y+dy, x:x+dx]
        e = f["E"][z:z+dz, y:y+dy, x:x+dx]
        return np.stack([h, e], axis=0).astype(np.float32) # (2, D, H, W)

# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol):
    """Runs forward pass for a single patch."""
    # patch shape: (C, D, H, W) -> unsqueeze(0) makes it (1, C, D, H, W)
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


    return pred[0].float().cpu().numpy() # Removes batch dim -> (C, D, H, W)

# =========================================================
# METRICS
# =========================================================
def psnr(gt, pred, max_val=None):
    mse = np.mean((gt - pred) ** 2)
    if max_val is None:
        max_val = gt.max()
    return 10 * np.log10((max_val ** 2) / (mse + 1e-8))

def ssim_3d(gt, pred):
    scores = []
    for z in range(gt.shape[0]):
        gt_z = gt[z]
        pr_z = pred[z]
        scores.append(ssim(gt_z, pr_z, data_range=1))
    return float(np.mean(scores))

def hfen_3d(gt, pred, sigma=1.0):
    gt_log = gaussian_laplace(gt, sigma=sigma)
    pr_log = gaussian_laplace(pred, sigma=sigma)
    return np.linalg.norm(gt_log - pr_log) / (np.linalg.norm(gt_log) + 1e-8)

# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new/best_model.pth")
    parser.add_argument("--volume", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5")
    parser.add_argument("--coords_path", default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_25.json")
    parser.add_argument("--index", type=int, default=400) 
    parser.add_argument("--with_global", action="store_true") # without this argument it is inference without globall information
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
    base_dir = volume_path.parent.parent
    interp_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"
    global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"
    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")
    
    if args.index >= len(meta):
        raise ValueError(f"Index {args.index} is out of bounds for volume {volume_id} (max {len(meta)-1})")

    item = meta[args.index]
    z, y, x = item["start_coord"]
    dz, dy, dx = item["patch_size"]
    
    print(f"Selected Patch Index: {args.index} | Coordinates: Z={z}, Y={y}, X={x}")

    # =====================================================
    # LOAD SPECIFIC PATCH FROM GT AND INTERPOLATED
    # =====================================================
    print("Loading Ground Truth and Interpolated Patch...")
    with h5py.File(full_path, "r") as f_gt:
        gt_patch = load_patch(f_gt, z, y, x, dz, dy, dx, model_config["channels"])
        
    with h5py.File(interp_path, "r") as f_interp:
        interp_patch = load_patch(f_interp, z, y, x, dz, dy, dx, model_config["channels"])

    print(f"Patch shape: {gt_patch.shape}")

    # =====================================================
    # LOAD MODEL
    # =====================================================
    print("Loading model...")
    path_parts = Path(args.model_path).parts

    if args.with_global:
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
        if "densenet_exps_new" not in path_parts:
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
    # SINGLE PATCH INFERENCE
    # =====================================================
    print("Running patch inference...")
    pred_patch = run_model(model, interp_patch, g_vol)

    # =====================================================
    # METRICS COMPARISON
    # =====================================================
    print("\n===== METRICS =====")

    def eval_all(name, pred, gt):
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

    eval_all("SINGLE PATCH DENSENET MODEL", pred_patch, gt_patch)
    eval_all("INTERPOLATION BASELINE", interp_patch, gt_patch)

if __name__ == "__main__":
    main()

#python inference_densenet_calculate_patch.py 
#python inference_densenet_calculate_patch.py --with_global --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth"