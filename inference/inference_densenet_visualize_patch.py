"""
Single-patch DenseNet inference and 3D visualization for H&E volumes.

Main stages:
1. Load patch metadata and select one 3D patch.
2. Load the corresponding ground-truth and interpolated patches.
3. Load the local or global DenseNet model.
4. Load the downsampled global volume when global inference is enabled.
5. Run inference on the selected patch.
6. Visualize the ground truth, interpolation, and prediction in Napari.

Input:
    HDF5 input and ground-truth volumes, a model checkpoint, patch-coordinate
    metadata, and optionally a downsampled global volume.

Output:
    Interactive Napari visualization of the selected patch.

Usage:
    python inference_densenet_visualize_patch.py

    Optional arguments:
        --model_path <PATH_TO_MODEL>
        --volume <PATH_TO_INPUT_VOLUME>
        --coords_path <PATH_TO_COORDINATES>
        --index <PATCH_INDEX>
        --with_global
"""

import argparse
import json
import re
from pathlib import Path

import h5py
import napari
import numpy as np
import torch
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim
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
# LOAD PATCH FROM VOLUME
# =========================================================
def load_patch(f, z, y, x, dz, dy, dx, channels):
    """
    Extract a 3D patch from an HDF5 volume.

    Args:
        f: Open HDF5 file containing the volume.
        z, y, x: Starting Z, Y, and X coordinates.
        dz, dy, dx: Patch size along Z, Y, and X.
        channels: Channel configuration ("H", "E", or "HE").

    Returns:
        Patch with shape (Channels, Depth, Height, Width).
    """
    if channels == "H":
        patch = f["H"][z : z + dz, y : y + dy, x : x + dx].astype(np.float32)
        return patch[None, ...]  # Adds channel dim -> (1, D, H, W)
    elif channels == "E":
        patch = f["E"][z : z + dz, y : y + dy, x : x + dx].astype(np.float32)
        return patch[None, ...]  # Adds channel dim -> (1, D, H, W)
    elif channels == "HE":
        h = f["H"][z : z + dz, y : y + dy, x : x + dx]
        e = f["E"][z : z + dz, y : y + dy, x : x + dx]
        return np.stack([h, e], axis=0).astype(np.float32)  # (2, D, H, W)


# =========================================================
# MODEL INFERENCE
# =========================================================
def run_model(model, patch, g_vol):
    """
    Run a forward pass for a single input patch.

    Args:
        model: DenseNet model used for inference.
        patch: Input patch with shape (C, D, H, W).
        g_vol: Global volume tensor for the global model, or None for the local model.

    Returns:
        Model prediction as a NumPy array with shape (C, D, H, W).
    """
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

    return pred[0].float().cpu().numpy()  # Removes batch dim -> (C, D, H, W)


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    """
    Load a selected patch, run DenseNet inference, and visualize the
    ground truth, interpolation, and prediction in Napari.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--volume",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5",
    )
    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_25.json",
    )
    parser.add_argument("--index", type=int, default=400)
    parser.add_argument(
        "--with_global", action="store_true"
    )  # Without this argument, inference is performed without global information.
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

    # Keep only patches belonging to the selected volume.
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
    # LOAD SPECIFIC PATCH FROM GT AND INTERPOLATED
    # =====================================================
    print("Loading Ground Truth and Interpolated Patch...")
    with h5py.File(full_path, "r") as f_gt:
        gt_patch = load_patch(f_gt, z, y, x, dz, dy, dx, model_config["channels"])

    with h5py.File(interp_path, "r") as f_interp:
        interp_patch = load_patch(
            f_interp, z, y, x, dz, dy, dx, model_config["channels"]
        )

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
            n_heads=model_config["n_heads"],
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
            n_heads=model_config["n_heads"],
        ).to(device)
        print("Model: DenseNet")

    # Load the EMA weights used for inference.
    ckpt = torch.load(args.model_path, map_location=device)
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    # =====================================================
    # LOAD DOWNSAMPLED GLOBAL VOLUME
    # =====================================================
    if args.with_global:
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
    else:
        g_vol = None

    # =====================================================
    # SINGLE PATCH INFERENCE
    # =====================================================
    print("Running patch inference...")
    pred_patch = run_model(model, interp_patch, g_vol)

    # =====================================================
    # VISUALIZATION
    # =====================================================
    print("\nLaunching Napari...")
    viewer = napari.Viewer(ndisplay=3)
    viewer.dims.axis_labels = ["Z", "Y", "X"]
    voxel_size = (0.896, 0.896, 0.896)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "µm"

    if model_config["channels"] == "HE":
        # GROUND TRUTH
        viewer.add_image(
            gt_patch[0],
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            gt_patch[1],
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        # INTERPOLATION
        viewer.add_image(
            interp_patch[0],
            name="Interp H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            interp_patch[1],
            name="Interp E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )

        # PREDICTION
        viewer.add_image(
            pred_patch[0],
            name="Pred H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            pred_patch[1],
            name="Pred E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )

    elif model_config["channels"] == "H":
        viewer.add_image(
            gt_patch[0],
            name="GT H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            interp_patch[0],
            name="Interp H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            pred_patch[0],
            name="Pred H",
            rendering="iso",
            colormap="blue",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )

    elif model_config["channels"] == "E":
        viewer.add_image(
            gt_patch[0],
            name="GT E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            interp_patch[0],
            name="Interp E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )
        viewer.add_image(
            pred_patch[0],
            name="Pred E",
            rendering="iso",
            colormap="pink",
            opacity=0.6,
            iso_threshold=0.2,
            scale=voxel_size,
        )

    else:
        raise ValueError("Invalid channel config")

    napari.run()


if __name__ == "__main__":
    main()

# Example commands:
# python inference_densenet_visualize_patch.py
# python inference_densenet_visualize_patch.py --with_global --model_path "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth"
