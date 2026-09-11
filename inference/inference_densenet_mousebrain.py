"""
Block-wise DenseNet inference and HDF5 reconstruction for 3D volumes of the Mouse brain.

Main stages:
1. Load patch metadata, model checkpoints, and the global volume.
2. Process the input volume in spatial 3D blocks to limit RAM usage.
3. Select patches overlapping each spatial block.
4. Run local and global DenseNet inference for each patch.
5. Fuse overlapping predictions using Gaussian weighting.
6. Write the reconstructed core region directly to HDF5.

Input:
    HDF5 interpolated volume, patch-coordinate metadata, model checkpoints,
    and a downsampled global volume.

Output:
    Two reconstructed HDF5 volumes containing the local and global model
    predictions.

Usage:
    python inference_densenet_mousebrain.py

    Optional arguments:
        --model_path_local <PATH_TO_LOCAL_CHECKPOINT>
        --model_path_global <PATH_TO_GLOBAL_CHECKPOINT>
        --volume <PATH_TO_INPUT_VOLUME>
        --coords_path <PATH_TO_COORDINATES>
        --block_size <Z> <Y> <X>
        --with_cord
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from tqdm import tqdm

sys.path.append(os.path.abspath(".."))
from src.model_densenet import (DenseNet, DenseNet_Cord, DenseNet_with_global,
                                DenseNet_with_global_cord)

# =========================================================
# CONFIG
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model_config = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "image",  # Supports "image" or "HE".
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
# ADD COORDINATES
# =========================================================
def add_coordinate_channels(patch, start_coord, volume_shape):
    """
    Append normalized spatial coordinate channels to an input patch.

    Args:
        patch: Input patch with shape (C, Z, Y, X).
        start_coord: Starting (Z, Y, X) coordinate of the patch.
        volume_shape: Full volume shape as (Z, Y, X).

    Returns:
        Patch with three additional normalized coordinate channels.
    """

    z0, y0, x0 = start_coord
    Z, Y, X = volume_shape

    dz, dy, dx = patch.shape[1:]

    z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)
    y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)
    x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

    zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")

    coord = torch.stack([zz, yy, xx], dim=0).numpy().astype(np.float32)

    return np.concatenate([patch, coord], axis=0)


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
    patch = torch.from_numpy(patch).float().to(device)

    if patch.ndim == 3:
        # Convert (Z, Y, X) to (1, 1, Z, Y, X).
        patch = patch[None, None]

    elif patch.ndim == 4:
        # Convert (C, Z, Y, X) to (1, C, Z, Y, X).
        patch = patch[None]

    else:
        raise ValueError(f"Unexpected patch shape: {patch.shape}")
    with torch.inference_mode():
        with torch.cuda.amp.autocast():
            if g_vol is None:
                pred = model(patch)
            else:
                pred = model(patch, g_vol)

    return pred[0].cpu().numpy()


# =========================================================
# MAIN
# =========================================================
def main():
    """
    Run block-wise DenseNet inference and reconstruct the full volume.

    The input volume is divided into spatial blocks. Only patches that
    overlap the current block are loaded and processed, which limits the
    amount of intermediate data kept in RAM.

    Returns:
        None.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model_path_local",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_mousebrain_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--model_path_global",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_mousebrain_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--volume",
        default="/media/rishabh/SSD_1/XU2024/test/interpolated/M271_MoE_P620_normalized_sparse5_interpolated.h5",
    )
    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/XU2024/test/patch_coordinates_test_overlap_10.json",
    )

    # Block sizes for spatial 3D chunking (adjust based on available RAM).
    parser.add_argument(
        "--block_size",
        type=int,
        nargs=3,
        default=[2048, 1024, 1024],
        help="Spatial block processing size in Z, Y, X",
    )
    parser.add_argument(
        "--with_cord", action="store_true"
    )  # Without this argument, inference is performed without coordinate information.
    args = parser.parse_args()
    if args.with_cord:
        model_suffix = "_with_cord"
    else:
        model_suffix = ""
    print(f"Device: {device}")

    # =====================================================
    # EXTRACT OVERLAP & IDENTIFY VOLUME
    # =====================================================
    coords_filename = Path(args.coords_path).name
    overlap_match = re.search(r"overlap_(\d+)", coords_filename)
    overlap_pct = int(overlap_match.group(1)) if overlap_match else "Unknown"
    print(f"Detected Overlap from Metadata Filename: {overlap_pct}%")

    volume_path = Path(args.volume)
    volume_id = volume_path.stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    volume_id = volume_id.replace("_interpolated", "").replace("_full", "")
    volume_id = volume_id.replace("_normalized", "")
    print(f"Volume ID: {volume_id}")

    # =====================================================
    # PATHS
    # =====================================================
    volume_dir = volume_path.parent
    base_dir = volume_dir.parent
    interp_path = volume_path
    global_path = (
        base_dir / "downsampled_256" / f"{volume_id}_normalized_downsampled.h5"
    )

    # =====================================================
    # LOAD PATCH METADATA
    # =====================================================
    with open(args.coords_path, "r") as f:
        meta = json.load(f)

    # Keep only patches belonging to the selected volume.
    meta = [m for m in meta if m["volume_id"] == volume_id]
    if len(meta) == 0:
        raise ValueError(f"No patches found for volume {volume_id}")

    print(f"Loaded {len(meta)} patches from metadata.")

    # =====================================================
    # LOAD MODELS
    # =====================================================
    print("Loading models...")
    if args.with_cord:
        model_global = DenseNet_with_global_cord(**model_config).to(device)
        model_local = DenseNet_Cord(**model_config).to(device)
    else:
        model_global = DenseNet_with_global(**model_config).to(device)
        model_local = DenseNet(**model_config).to(device)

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
        image = f["image"][:]
        confidence = f["confidence"][:]

        # Combine image and confidence into the global model input.
        g_vol = np.stack([image, confidence], axis=0)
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
    # SETUP OUTPUT HDF5 DATASETS
    # =====================================================
    output_dir = base_dir / "reconstruction"
    output_dir.mkdir(parents=True, exist_ok=True)

    global_output = output_dir / f"{volume_id}_reconstruction_global{model_suffix}.h5"
    local_output = output_dir / f"{volume_id}_reconstruction_local{model_suffix}.h5"

    f_out = h5py.File(global_output, "w")
    f_out_local = h5py.File(local_output, "w")

    # Create chunked and compressed output datasets so reconstructed blocks
    # can be written directly to disk without storing the full volume in RAM.
    dset_global = f_out.create_dataset(
        "image",
        shape=(max_z, max_y, max_x),
        dtype=np.float16,
        chunks=(512, 512, 512),
        compression="gzip",
        compression_opts=3,
    )

    dset_local = f_out_local.create_dataset(
        "image",
        shape=(max_z, max_y, max_x),
        dtype=np.float16,
        chunks=(512, 512, 512),
        compression="gzip",
        compression_opts=3,
    )

    # =====================================================
    # SINGLE-PASS 3D SPATIAL BLOCK RECONSTRUCTION
    # =====================================================
    bz, by, bx = args.block_size
    print(f"Processing in 3D Spatial Blocks of size: Z={bz}, Y={by}, X={bx}")
    n_blocks_z = math.ceil(max_z / bz)
    n_blocks_y = math.ceil(max_y / by)
    n_blocks_x = math.ceil(max_x / bx)

    total_blocks = n_blocks_z * n_blocks_y * n_blocks_x

    block_pbar = tqdm(total=total_blocks, desc="Reconstructing volume")

    # Open the input volume once so each spatial block can be streamed from disk.
    # Gaussian weights are reused for all patches with the same patch size.
    patch_dz, patch_dy, patch_dx = meta[0]["patch_size"]

    w = gaussian_3d(patch_dz, patch_dy, patch_dx)

    if out_ch > 1:
        w_exp = np.repeat(w[None], out_ch, axis=0)
    else:
        w_exp = w[None]
    with h5py.File(interp_path, "r") as f_interp:
        input_dset = f_interp["image"]
        if len(input_dset.shape) == 4:
            volume_shape = input_dset.shape[1:]
        else:
            volume_shape = input_dset.shape

        for z0 in range(0, max_z, bz):
            z1 = min(z0 + bz, max_z)

            for y0 in range(0, max_y, by):
                y1 = min(y0 + by, max_y)

                for x0 in range(0, max_x, bx):
                    x1 = min(x0 + bx, max_x)

                    # 1. Select patches that overlap the current core block.
                    block_meta = []
                    for m in meta:
                        pz, py, px = m["start_coord"]
                        dz, dy, dx = m["patch_size"]

                        if (
                            (pz < z1 and pz + dz > z0)
                            and (py < y1 and py + dy > y0)
                            and (px < x1 and px + dx > x0)
                        ):
                            block_meta.append(m)

                    if not block_meta:
                        block_pbar.update(1)
                        continue

                    # 2. Determine the bounding box covering all overlapping patches.
                    pad_z0 = min(m["start_coord"][0] for m in block_meta)
                    pad_z1 = max(
                        m["start_coord"][0] + m["patch_size"][0] for m in block_meta
                    )
                    pad_y0 = min(m["start_coord"][1] for m in block_meta)
                    pad_y1 = max(
                        m["start_coord"][1] + m["patch_size"][1] for m in block_meta
                    )
                    pad_x0 = min(m["start_coord"][2] for m in block_meta)
                    pad_x1 = max(
                        m["start_coord"][2] + m["patch_size"][2] for m in block_meta
                    )

                    depth = pad_z1 - pad_z0
                    height = pad_y1 - pad_y0
                    width = pad_x1 - pad_x0

                    # Load the complete bounding block once from the input HDF5 dataset.
                    if len(input_dset.shape) == 4:
                        block = input_dset[
                            :, pad_z0:pad_z1, pad_y0:pad_y1, pad_x0:pad_x1
                        ].astype(np.float32)
                    else:
                        block = input_dset[
                            pad_z0:pad_z1, pad_y0:pad_y1, pad_x0:pad_x1
                        ].astype(np.float32)

                    # 3. Allocate temporary RAM buffers for the current spatial block.
                    recon_g = np.zeros((out_ch, depth, height, width), dtype=np.float32)
                    recon_l = np.zeros((out_ch, depth, height, width), dtype=np.float32)
                    weight_map = np.zeros((1, depth, height, width), dtype=np.float32)

                    for item in tqdm(
                        block_meta,
                        desc=f"Block z={z0}:{z1} y={y0}:{y1} x={x0}:{x1}",
                        leave=False,
                    ):
                        pz, py, px = item["start_coord"]
                        dz, dy, dx = item["patch_size"]

                        # Convert the global patch coordinates to local block coordinates.
                        lz, ly, lx = pz - pad_z0, py - pad_y0, px - pad_x0

                        # Extract the patch from the in-memory spatial block.
                        if len(block.shape) == 4:
                            patch = block[:, lz : lz + dz, ly : ly + dy, lx : lx + dx]
                        else:
                            patch = block[lz : lz + dz, ly : ly + dy, lx : lx + dx][
                                None, ...
                            ]

                        # Add normalized Z/Y/X coordinate channels when requested.
                        if args.with_cord:
                            patch = add_coordinate_channels(
                                patch, (pz, py, px), volume_shape
                            )

                        # Run both models on the same input patch.
                        pred_l = run_model(model_local, patch, None)
                        pred_g = run_model(model_global, patch, g_vol)

                        # Accumulate Gaussian-weighted predictions in the block buffers.
                        recon_g[:, lz : lz + dz, ly : ly + dy, lx : lx + dx] += (
                            pred_g * w_exp
                        )
                        recon_l[:, lz : lz + dz, ly : ly + dy, lx : lx + dx] += (
                            pred_l * w_exp
                        )
                        weight_map[:, lz : lz + dz, ly : ly + dy, lx : lx + dx] += w[
                            None, ...
                        ]

                    # 4. Normalize the reconstructed block using the accumulated weights.
                    recon_g /= weight_map + 1e-8
                    recon_l /= weight_map + 1e-8

                    # 5. Crop the non-overlapping core region and write it directly to HDF5.
                    cz0, cz1 = z0 - pad_z0, z1 - pad_z0
                    cy0, cy1 = y0 - pad_y0, y1 - pad_y0
                    cx0, cx1 = x0 - pad_x0, x1 - pad_x0

                    dset_global[z0:z1, y0:y1, x0:x1] = recon_g[
                        0, cz0:cz1, cy0:cy1, cx0:cx1
                    ].astype(np.float16)

                    dset_local[z0:z1, y0:y1, x0:x1] = recon_l[
                        0, cz0:cz1, cy0:cy1, cx0:cx1
                    ].astype(np.float16)

                    block_pbar.update(1)

    print("Reconstruction complete!")
    f_out.close()
    f_out_local.close()


if __name__ == "__main__":
    main()

# Example commands:
# python inference_densenet_mousebrain.py --with_cord --model_path_local "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_mousebrain_cord_exps_new/best_model.pth" --model_path_global "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_mousebrain_cord_exps_new/best_model.pth" --volume "/media/rishabh/Extreme SSD/XU2024/test/interpolated/M271_MoE_P620_normalized_sparse5_interpolated.h5"