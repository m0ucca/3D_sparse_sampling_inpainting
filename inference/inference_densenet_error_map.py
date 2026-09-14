"""
DenseNet inference, error-map generation, and 3D visualization for H&E volumes.

Main stages:
1. Load the interpolated input and ground-truth volumes.
2. Load the local and global DenseNet models.
3. Load the downsampled global volume and patch metadata.
4. Reconstruct local and global predictions from overlapping patches.
5. Calculate normalized error maps for interpolation and both models.
6. Visualize the ground truth, interpolation, predictions, and errors in Napari.

Input:
    HDF5 input, ground-truth, and downsampled global volumes, model
    checkpoints, and patch-coordinate metadata.

Output:
    Interactive Napari visualization of the input, predictions, and
    normalized error maps.

Usage:
    python inference_densenet_error_map.py

    Optional arguments:
        --model_path_local <PATH_TO_LOCAL_CHECKPOINT>
        --model_path_global <PATH_TO_GLOBAL_CHECKPOINT>
        --volume <PATH_TO_INPUT_VOLUME>
        --coords_path <PATH_TO_COORDINATES>
        --index <PATCH_INDEX>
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
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",  # Supports H, E, and HE.
    "n_heads": 4,
}


# =========================================================
# GAUSSIAN WEIGHTS (for overlap fusion)
# =========================================================
def gaussian_1d(length, sigma=None):
    """
    Create a one-dimensional Gaussian weighting window.

    Args:
        length: Number of elements in the weighting window.
        sigma: Standard deviation of the Gaussian. If None, length / 6 is used.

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
    Create a separable three-dimensional Gaussian weighting volume.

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
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol):
    """
    Run inference for a single input patch.

    Args:
        model: DenseNet model used for inference.
        patch: Input patch as a NumPy array.
        g_vol: Global volume tensor for the global model, or None for the local model.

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
    Load volumes and models, reconstruct the input volume, calculate
    error maps, and visualize the results in Napari.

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
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json",
    )

    parser.add_argument("--index", type=int, default=0)

    args = parser.parse_args()

    print(f"Device: {device}")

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
    print(f"Full GT:       {full_path}")
    print(f"Global: {global_path}")
    # =====================================================
    # LOAD FULL GROUND TRUTH VOLUME
    # =====================================================
    print(f"Loading GT volume from: {full_path}")

    with h5py.File(full_path, "r") as f_gt:
        if model_config["channels"] == "H":
            gt = f_gt["H"][:]  # Shape: (Z, Y, X).

        elif model_config["channels"] == "E":
            gt = f_gt["E"][:]

        elif model_config["channels"] == "HE":
            gt_h = f_gt["H"][:]
            gt_e = f_gt["E"][:]
            gt = np.stack([gt_h, gt_e], axis=0)  # Shape: (2, Z, Y, X).

        else:
            raise ValueError("Invalid channels config")
    gt = gt.astype(np.float32)
    print(f"GT shape: {gt.shape}")
    # =====================================================
    # LOAD INTERPOLATION MODEL
    # =====================================================
    with h5py.File(interp_path, "r") as f_interp:
        if model_config["channels"] == "H":
            interp = f_interp["H"][:].astype(np.float32)

        elif model_config["channels"] == "E":
            interp = f_interp["E"][:].astype(np.float32)

        elif model_config["channels"] == "HE":
            h = f_interp["H"][:]
            e = f_interp["E"][:]
            interp = np.stack([h, e], axis=0).astype(np.float32)
    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    # Keep only patches belonging to the selected volume.
    meta = [m for m in meta if m["volume_id"] == volume_id]

    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    # =====================================================
    # LOAD MODEL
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

    # Load the EMA weights used for inference.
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

    # Generate Gaussian weights for smooth fusion of overlapping patches.
    w = gaussian_3d(dz, dy, dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None, ...], out_ch, axis=0)
    else:
        w_exp = w[None, ...]

    for item in tqdm(meta, total=len(meta), desc="Reconstructing volume", unit="patch"):

        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]

        # Extract the current patch from the interpolated input volume.
        patch = interp[:, z : z + dz, y : y + dy, x : x + dx]

        # Run both the local and global models on the same input patch.
        pred_local = run_model(model_local, patch, None)
        pred_global = run_model(model_global, patch, g_vol)

        # Accumulate predictions and Gaussian weights for overlap fusion.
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
    # ERROR MAP
    # =====================================================

    # Calculate absolute errors for interpolation and both model predictions.
    error_interpol = np.abs(gt - interp)
    error_local = np.abs(gt - recon_local)
    error_global = np.abs(gt - recon_global)

    # Use one common maximum so all error maps have the same scale.
    global_max = (
        max(error_interpol.max(), error_local.max(), error_global.max()) + 1e-8
    )  # all equally scaled for comparison

    error_interpol /= global_max
    error_local /= global_max
    error_global /= global_max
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
        # Ground-truth H and E channels.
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
        # interpolation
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
        # error
        viewer.add_image(
            error_interpol[0],
            name="Error Interpolation H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            error_interpol[1],
            name="Error Interpolation E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            error_local[0],
            name="Error DenseUNet H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            error_local[1],
            name="Error DenseUNet E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            error_global[0],
            name="Error DenseUNet+Global H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        viewer.add_image(
            error_global[1],
            name="Error DenseUNet+Global E",
            rendering="iso",
            colormap="inferno",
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
            interp,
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
        viewer.add_image(
            error_interpol[0],
            name="Error Interpolation H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            error_local[0],
            name="Error DenseUnet H",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            error_global[0],
            name="Error DenseUnet+Global H",
            rendering="iso",
            colormap="inferno",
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
            interp,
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
        viewer.add_image(
            error_interpol[0],
            name="Error Interpolation E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            error_local[0],
            name="Error DenseUnet E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            error_global[0],
            name="Error DenseUnet+Global E",
            rendering="iso",
            colormap="inferno",
            opacity=1,
            iso_threshold=0.2,
            scale=voxel_size,
        )
    else:
        raise ValueError("Invalid channel config")
    viewer.grid.enabled = True
    viewer.dims.ndisplay = 2
    viewer.axes.visible = True
    viewer.text_overlay.visible = True
    napari.run()


if __name__ == "__main__":
    main()

# Example commands:
# python inference_densenet_error_map.py
