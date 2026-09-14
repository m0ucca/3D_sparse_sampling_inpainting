#!/usr/bin/env python3
"""
CPU inference and Napari visualization for local and global DenseNet models.

Main stages:
1. Load ground truth, interpolation, and global volumes.
2. Select patches within a central Z-range.
3. Run local and global model inference.
4. Fuse overlapping predictions using Gaussian weights.
5. Visualize the results in Napari.

Input:
    HDF5 volumes, model checkpoints, and patch-coordinate JSON metadata.

Output:
    Interactive Napari visualization of ground truth, interpolation,
    local predictions, and global predictions.

Usage:
    python cpu_inference.py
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
from tqdm import tqdm

from src.model_densenet import DenseNet, DenseNet_with_global

# =========================================================
# CONFIGURATION (CPU only)
# =========================================================
device = torch.device("cpu")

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
    Generate a one-dimensional Gaussian weighting function.

    Args:
        length: Number of elements in the weighting function.
        sigma: Standard deviation of the Gaussian. If None, length / 6 is used.

    Returns:
        A one-dimensional NumPy array containing Gaussian weights.
    """
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    g = np.exp(-0.5 * ((x - center) / sigma) ** 2)
    return g


def gaussian_3d(dz, dy, dx):
    """
    Generate a separable three-dimensional Gaussian weighting volume.

    Args:
        dz: Size of the Z dimension.
        dy: Size of the Y dimension.
        dx: Size of the X dimension.

    Returns:
        A three-dimensional NumPy array of Gaussian weights.
    """
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)

    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# MODEL INFERENCE (CPU)
# =========================================================
def run_model(model, patch, g_vol):
    """
    Run inference for a single patch on the CPU.

    Args:
        model: DenseNet model used for prediction.
        patch: Input image patch as a NumPy array.
        g_vol: Global volume tensor, or None for the local model.

    Returns:
        Model prediction as a NumPy array.
    """
    patch = torch.from_numpy(patch).unsqueeze(0).to(device)

    with torch.inference_mode():
        if g_vol is None:
            pred = model(patch)
        else:
            pred = model(patch, g_vol)

    return pred[0].numpy()


# =========================================================
# MAIN
# =========================================================
def main():
    """
    Load the required data and models, reconstruct selected patches,
    and visualize the results in Napari.

    Args:
        None.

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
        "--volume",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5",
    )

    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_0.json",
    )

    parser.add_argument("--index", type=int, default=0)

    args = parser.parse_args()

    print(f"Device forced to: {device}")

    # =====================================================
    # IDENTIFY VOLUME
    # =====================================================
    volume_path = Path(args.volume)
    volume_id = volume_path.stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")

    print(f"Volume ID: {volume_id}")

    # =====================================================
    # PATHS
    # =====================================================
    volume_dir = volume_path.parent
    base_dir = volume_dir.parent
    interp_path = volume_path
    full_path = base_dir / "full" / f"{volume_id}.h5"
    global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"

    print(f"Interpolated: {interp_path}")
    print(f"Full GT:      {full_path}")
    print(f"Global:        {global_path}")

    # =====================================================
    # CALCULATE Z RANGE & FILTER METADATA
    # =====================================================
    # Determine the total Z-depth from the ground-truth volume.
    with h5py.File(full_path, "r") as f_gt:
        key = "H" if "H" in f_gt else list(f_gt.keys())[0]
        z_total = f_gt[key].shape[0]

    center_z = z_total // 2
    z_start_target = max(0, center_z - 20)
    z_end_target = min(z_total, center_z + 20)

    print(
        f"Z-Total: {z_total} | Target Z-Range: [{z_start_target}:{z_end_target}] (Center: {center_z})"
    )

    # Load metadata and keep only patches belonging to the selected volume.
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    # Keep only patches that overlap with the target Z-range.
    meta = [
        m
        for m in meta
        if m["start_coord"][0] < z_end_target
        and (m["start_coord"][0] + m["patch_size"][0]) > z_start_target
    ]

    if len(meta) == 0:
        raise ValueError(
            f"No patches overlap with Z range [{z_start_target}:{z_end_target}]"
        )

    # Calculate the required Z-loading range including patch overlap.
    z_min_load = min(m["start_coord"][0] for m in meta)
    z_max_load = max(m["start_coord"][0] + m["patch_size"][0] for m in meta)

    print(f"Loading Z slice window for Patches: [{z_min_load}:{z_max_load}]")

    # =====================================================
    # LOAD GROUND TRUTH (Target range only)
    # =====================================================
    print(f"Loading GT volume Z-slice range [{z_start_target}:{z_end_target}]...")

    with h5py.File(full_path, "r") as f_gt:
        if model_config["channels"] == "H":
            gt = f_gt["H"][z_start_target:z_end_target]

        elif model_config["channels"] == "E":
            gt = f_gt["E"][z_start_target:z_end_target]

        elif model_config["channels"] == "HE":
            gt_h = f_gt["H"][z_start_target:z_end_target]
            gt_e = f_gt["E"][z_start_target:z_end_target]
            gt = np.stack([gt_h, gt_e], axis=0)

        else:
            raise ValueError("Invalid channels config")

    gt = gt.astype(np.float32)
    print(f"GT shape: {gt.shape}")

    # =====================================================
    # LOAD INTERPOLATION (Required patch range)
    # =====================================================
    print(f"Loading Interpolation volume Z-slice range [{z_min_load}:{z_max_load}]...")

    with h5py.File(interp_path, "r") as f_interp:
        if model_config["channels"] == "H":
            interp = f_interp["H"][z_min_load:z_max_load].astype(np.float32)[
                None, ...
            ]  # (1, Z, Y, X)

        elif model_config["channels"] == "E":
            interp = f_interp["E"][z_min_load:z_max_load].astype(np.float32)[
                None, ...
            ]  # (1, Z, Y, X)

        elif model_config["channels"] == "HE":
            h = f_interp["H"][z_min_load:z_max_load]
            e = f_interp["E"][z_min_load:z_max_load]
            interp = np.stack([h, e], axis=0).astype(np.float32)  # (2, Z, Y, X)

    # =====================================================
    # LOAD MODELS
    # =====================================================
    print("Loading models to CPU...")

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
    # ALLOCATION
    # =====================================================
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in meta)
    z_len_load = z_max_load - z_min_load

    channels = model_config["channels"]
    out_ch = 2 if channels == "HE" else 1

    recon_global = np.zeros((out_ch, z_len_load, max_y, max_x), dtype=np.float32)
    weight_global = np.zeros((1, z_len_load, max_y, max_x), dtype=np.float32)
    recon_local = np.zeros((out_ch, z_len_load, max_y, max_x), dtype=np.float32)
    weight_local = np.zeros((1, z_len_load, max_y, max_x), dtype=np.float32)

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

        # Relative Z-index within the loaded window.
        local_z = z - z_min_load

        patch = interp[:, local_z : local_z + dz, y : y + dy, x : x + dx]

        pred_local = run_model(model_local, patch, None)
        pred_global = run_model(model_global, patch, g_vol)

        recon_global[:, local_z : local_z + dz, y : y + dy, x : x + dx] += (
            pred_global * w_exp
        )
        recon_local[:, local_z : local_z + dz, y : y + dy, x : x + dx] += (
            pred_local * w_exp
        )

        weight_global[:, local_z : local_z + dz, y : y + dy, x : x + dx] += w
        weight_local[:, local_z : local_z + dz, y : y + dy, x : x + dx] += w

    # =====================================================
    # NORMALIZATION & CROPPING TO EXACT TARGET Z-RANGE
    # =====================================================
    print("Normalizing final volumes...")
    recon_global = recon_global / (weight_global + 1e-8)
    recon_local = recon_local / (weight_local + 1e-8)

    # Crop to the exact target Z-range [z_start_target : z_end_target].
    rel_start = z_start_target - z_min_load
    rel_end = z_end_target - z_min_load

    recon_global = recon_global[:, rel_start:rel_end, :, :]
    recon_local = recon_local[:, rel_start:rel_end, :, :]
    interp = interp[:, rel_start:rel_end, :, :]

    print(
        f"Final reconstructed shape (Z={z_end_target - z_start_target} slices): {recon_global.shape}"
    )

    # =====================================================
    # VISUALIZATION
    # =====================================================
    print("Launching Napari...")

    viewer = napari.Viewer(ndisplay=3)
    viewer.dims.axis_labels = ["Z", "Y", "X"]
    voxel_size = (0.896, 0.896, 0.896)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "µm"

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
        # Interpolation
        viewer.add_image(
            interp[0],
            name="Interpolation H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            interp[1],
            name="Interpolation E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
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
            interp[0],
            name="Interpolation H",
            rendering="iso",
            colormap="blue",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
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
            interp[0],
            name="Interpolation E",
            rendering="iso",
            colormap="pink",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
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
