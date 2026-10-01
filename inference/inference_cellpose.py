"""
Segmentation-based comparison of DenseNet (local), DenseNet+Global and cubic
B-spline reconstructions against the ground truth for 3D H&E volumes.

Pipeline per volume (GPU worker processes):
1. Load ground truth (full volume), interpolated model input and global context.
2. Read the H-channel min/max intensity from the HDF5 file.
3. Reconstruct the volume with the local model, the global model (Gaussian
   patch blending) and cubic B-spline interpolation (from the sparse GT slices).
4. Run the same block-wise Cellpose 3D nuclei segmentation on GT / local / global /
   B-spline. The volume is split along z into data blocks. Nuclei touching the
   border of a data block are removed (skimage clear_border, as in the paper).
   The blocks are stitched back together (globally unique labels) and saved as TIFF.

Measurements per volume (CPU worker processes, started as soon as the masks of a
volume are finished, so GPU and CPU work overlap). They are computed on the
stitched FULL volume:
- Nucleus level: volume and surface area of every single nucleus.
- Full-volume level: nucleus count, total nucleus volume, total surface area
  (sum over nuclei and union of all nuclei), mean/median nucleus volume and
  surface area, plus the relative error to the ground-truth segmentation.

Input:
    Selection JSON, HDF5 volumes, local/global DenseNet checkpoints and
    patch coordinate metadata.

Output:
    output_dir/masks_<tag>/<volume_id>/<volume_id>_<source>.tif
        (<tag> encodes z_block and border mode, so masks with different
        segmentation settings never get mixed up)
    output_dir/results_volume_level.{csv,parquet}     (one row per volume and source)
    output_dir/results_nucleus_level.{csv,parquet}    (one row per nucleus)
    output_dir/summary_segmentation.json
    output_dir/summary_volume_level.csv, summary_nucleus_level.csv

Usage:
    python segmentation_comparison_all_volumes_v3.py
    python segmentation_comparison_all_volumes_v3.py --z_block 64 --metric_workers 2
    python segmentation_comparison_all_volumes_v3.py --border_mode z
    python segmentation_comparison_all_volumes_v3.py --with_cord --model_path_local ... --model_path_global ...
"""

import argparse
import gc
import json
import multiprocessing
import os
import re
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile
import torch
from scipy import ndimage
from skimage.exposure import equalize_adapthist
from skimage.filters import rank
from skimage.measure import marching_cubes, mesh_surface_area
from skimage.morphology import disk
from skimage.segmentation import clear_border, relabel_sequential
from tqdm import tqdm

sys.path.append(os.path.abspath(".."))

from src.model_densenet import (DenseNet, DenseNet_Cord, DenseNet_with_global,
                                DenseNet_with_global_cord)

# =========================================================
# CONFIGURATION
# =========================================================

MODEL_CONFIG = {
    "num_dense_blocks": 5,
    "num_layers_per_block": 5,
    "number_of_channels": 10,
    "channels": "HE",  # Supports H or HE (the H channel is needed for segmentation).
    "n_heads": 4,
}

# Cellpose settings taken from the original OTLS pipeline.
SEG_CONFIG = {
    "diameter": 8,
    "flow_threshold": 0.4,
    "min_size": 37,
    "batch_size": 24,
    "net_avg": True,
}

# Names of the four segmentation sources. "ground_truth" is the reference.
SOURCES = ["ground_truth", "local", "global", "bspline"]
METHODS = ["local", "global", "bspline"]

# Per-process state of the GPU workers (models are loaded once per process).
_WORKER = {}


# =========================================================
# GAUSSIAN WEIGHTS
# =========================================================
def gaussian_1d(length, sigma=None):
    """
    Create a 1D Gaussian window for smooth patch blending.

    Input:
        length: Length of the Gaussian window.
        sigma: Gaussian standard deviation. If None, length / 6 is used.

    Output:
        1D NumPy array containing the Gaussian weights.
    """
    if sigma is None:
        sigma = length / 6

    x = np.arange(length)
    center = (length - 1) / 2
    return np.exp(-0.5 * ((x - center) / sigma) ** 2)


def gaussian_3d(dz, dy, dx):
    """
    Create a 3D Gaussian weight volume for patch blending.

    Input:
        dz, dy, dx: Patch size along the z-, y- and x-axis.

    Output:
        3D float32 NumPy array containing Gaussian weights.
    """
    gz = gaussian_1d(dz)
    gy = gaussian_1d(dy)
    gx = gaussian_1d(dx)
    return (gz[:, None, None] * gy[None, :, None] * gx[None, None, :]).astype(
        np.float32
    )


# =========================================================
# COORDINATE CHANNELS AND MODEL INFERENCE
# =========================================================
def add_coordinate_channels(patch, start_coord, volume_shape):
    """
    Add normalized spatial coordinate channels to an input patch.

    Input:
        patch: Input patch with shape (C, D, H, W).
        start_coord: Global starting coordinate (z, y, x) of the patch.
        volume_shape: Full volume dimensions (Z, Y, X).

    Output:
        Patch with three additional normalized coordinate channels.
    """
    z0, y0, x0 = start_coord
    Z, Y, X = volume_shape
    dz, dy, dx = patch.shape[1:]

    # Normalized coordinates in the global volume coordinate system.
    z_coord = torch.arange(z0, z0 + dz).float() / (Z - 1)
    y_coord = torch.arange(y0, y0 + dy).float() / (Y - 1)
    x_coord = torch.arange(x0, x0 + dx).float() / (X - 1)

    zz, yy, xx = torch.meshgrid(z_coord, y_coord, x_coord, indexing="ij")
    coord = torch.stack([zz, yy, xx], dim=0).numpy().astype(np.float32)

    return np.concatenate([patch, coord], axis=0)


def run_model(model, patch, g_vol, device):
    """
    Run inference for a single input patch.

    Input:
        model: DenseNet model used for inference.
        patch: Input patch as a NumPy array (C, D, H, W).
        g_vol: Global volume tensor for the global model, None for the local model.
        device: CUDA device used for inference.

    Output:
        Predicted patch as a float32 NumPy array.
    """
    patch = torch.from_numpy(patch).unsqueeze(0).to(device)

    with torch.inference_mode():
        with torch.autocast(device_type="cuda"):
            if g_vol is None:
                pred = model(patch)
            else:
                pred = model(patch, g_vol)

    return pred[0].float().cpu().numpy()


# =========================================================
# B-SPLINE RECONSTRUCTION
# =========================================================
def bspline_reconstruct(volume, step=5):
    """
    Reconstruct a volume from sparsely sampled z-slices using 3D B-spline interpolation.

    Args:
        volume: Input volume with shape (Z, Y, X).
        step: Sampling interval along the z-axis.

    Returns:
        Reconstructed volume with the original input shape and values clipped to [0, 1].
    """
    sparse = np.ascontiguousarray(volume[::step], dtype=np.float32)

    sparse_img = sitk.GetImageFromArray(sparse)
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [
        volume.shape[2],  # X
        volume.shape[1],  # Y
        volume.shape[0],  # Z
    ]

    reconstruction = sitk.Resample(
        sparse_img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        sparse_img.GetOrigin(),
        (1.0, 1.0, 1.0),
        sparse_img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    # Restrict reconstructed intensities to the normalized range [0, 1].
    return np.clip(sitk.GetArrayFromImage(reconstruction), 0, 1)


# =========================================================
# FILE HANDLING HELPERS
# =========================================================
def get_volume_id(volume_path):
    """
    Derive the plain volume ID from a volume file name.

    Input:
        volume_path: Path to any volume file (full, interpolated, ...).

    Output:
        Volume ID without "_sparseN", "_interpolated" or "_full" suffixes.
    """
    volume_id = Path(volume_path).stem
    volume_id = re.sub(r"_sparse\d+", "", volume_id)
    return volume_id.replace("_interpolated", "").replace("_full", "")


def resolve_paths(volume_path, args):
    """
    Resolve all input files that belong to one selected volume.

    The directory layout is the same as in the original inference script:
    <base>/full, <base>/interpolated and <base>/downsampled_256.

    Input:
        volume_path: Path from the selection JSON.
        args: Parsed command-line arguments.

    Output:
        Tuple (volume_id, full_path, interp_path, global_path).
    """
    volume_id = get_volume_id(volume_path)
    base_dir = Path(volume_path).parent.parent

    full_path = base_dir / "full" / f"{volume_id}.h5"
    global_path = base_dir / "downsampled_256" / f"{volume_id}_sparse5_downsampled.h5"

    interp_dir = Path(args.interp_dir) if args.interp_dir else base_dir / "interpolated"
    candidates = sorted(interp_dir.glob(f"{volume_id}*.h5"))
    preferred = [c for c in candidates if f"sparse{args.sparse_step}" in c.name]
    candidates = preferred if preferred else candidates
    interp_path = candidates[0] if candidates else interp_dir / f"{volume_id}.h5"

    return volume_id, full_path, interp_path, global_path


def load_channels(path, keys):
    """
    Load the given datasets from an HDF5 file and stack them as channels.

    Input:
        path: HDF5 file path.
        keys: List of dataset names, e.g. ["H", "E"].

    Output:
        float32 array with shape (C, Z, Y, X).
    """
    with h5py.File(path, "r") as f:
        return np.stack([f[k][:] for k in keys], axis=0).astype(np.float32)


def mask_path_for(masks_dir, volume_id, source):
    """
    Build the output path of a segmentation mask.

    Input:
        masks_dir: Mask root directory (encodes the segmentation settings).
        volume_id: Volume ID.
        source: One of SOURCES.

    Output:
        Path of the TIFF mask file.
    """
    return Path(masks_dir) / volume_id / f"{volume_id}_{source}.tif"


def save_mask(path, mask):
    """
    Save a label mask as compressed TIFF.

    Input:
        path: Target path.
        mask: Integer label volume.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, mask, compression="zlib")


# =========================================================
# PATCH-BASED MODEL RECONSTRUCTION
# =========================================================
def reconstruct_with_models(volume_meta, interp, runners, vol_shape, args, device):
    """
    Reconstruct the H channel with one or more models using Gaussian blending.

    Input:
        volume_meta: Patch metadata (start_coord, patch_size) of this volume.
        interp: Interpolated input volume with shape (C, Z, Y, X).
        runners: Dict name -> (model, g_vol or None).
        vol_shape: Ground-truth volume shape (Z, Y, X).
        args: Parsed command-line arguments.
        device: CUDA device used for inference.

    Output:
        Dict name -> reconstructed H channel (Z, Y, X), clipped to [0, 1].
    """
    Z, Y, X = vol_shape
    out_ch = 2 if MODEL_CONFIG["channels"] == "HE" else 1

    # Reconstruction size derived from the patch metadata.
    max_z = max(m["start_coord"][0] + m["patch_size"][0] for m in volume_meta)
    max_y = max(m["start_coord"][1] + m["patch_size"][1] for m in volume_meta)
    max_x = max(m["start_coord"][2] + m["patch_size"][2] for m in volume_meta)

    recon = {
        name: np.zeros((out_ch, max_z, max_y, max_x), dtype=np.float32)
        for name in runners
    }
    # The blending weights are identical for all models, so one array is enough.
    weight = np.zeros((1, max_z, max_y, max_x), dtype=np.float32)

    dz, dy, dx = volume_meta[0]["patch_size"]
    w = gaussian_3d(dz, dy, dx)[None, ...]

    for item in tqdm(volume_meta, desc="Patches", unit="patch", leave=False):
        z, y, x = item["start_coord"]
        dz, dy, dx = item["patch_size"]
        sl = (slice(None), slice(z, z + dz), slice(y, y + dy), slice(x, x + dx))

        patch = interp[sl]
        if args.with_cord:
            patch = add_coordinate_channels(patch, (z, y, x), (Z, Y, X))

        for name, (model, g_vol) in runners.items():
            pred = run_model(model, patch, g_vol, device)
            recon[name][sl] += pred * w

        weight[sl] += w

    results = {}
    for name in runners:
        recon[name] /= weight + 1e-8
        # Channel 0 is H (channel order is H, E). Crop to the GT shape and clip.
        h = recon[name][0, :Z, :Y, :X]
        results[name] = np.ascontiguousarray(np.clip(h, 0, 1), dtype=np.float32)
        recon[name] = None  # Free memory early.

    return results


# =========================================================
# BLOCK-WISE CELLPOSE SEGMENTATION
# =========================================================
def to_uint16(h_norm, h_min, h_max):
    """
    Convert a normalized H volume back to the original intensity range as uint16.

    Input:
        h_norm: Normalized volume in [0, 1].
        h_min: Original minimum intensity (read from the HDF5 file).
        h_max: Original maximum intensity (read from the HDF5 file).

    Output:
        uint16 volume.
    """
    raw = h_norm.astype(np.float32) * (h_max - h_min) + h_min
    return np.clip(np.rint(raw), 0, 65535).astype(np.uint16)


def preprocess_image(image, radius=1):
    """
    Original OTLS preprocessing: slice-wise circular median filter followed by CLAHE.

    Input:
        image: 3D uint16 volume.
        radius: Radius of the circular structuring element.

    Output:
        Preprocessed 3D uint16 volume.
    """
    kernel = disk(radius)
    med_image = np.zeros_like(image)

    for i in range(image.shape[0]):
        med_image[i] = rank.median(image[i], footprint=kernel)

    # 3D CLAHE on the median-filtered volume, rescaled to the input intensity range.
    return (equalize_adapthist(med_image) * image.max()).astype(np.uint16)


def remove_border_nuclei(labels, mode):
    """
    Remove nuclei that touch the border of a data block.

    Input:
        labels: Label volume of one data block (Z, Y, X).
        mode: "all"  -> skimage clear_border (all six faces of the block, as in the paper),
              "z"    -> only nuclei touching the first or last z-slice of the block,
              "none" -> keep everything.

    Output:
        Label volume without the border-touching nuclei.
    """
    if mode == "none":
        return labels

    if mode == "all":
        return clear_border(labels)

    if mode == "z":
        border_ids = np.union1d(np.unique(labels[0]), np.unique(labels[-1]))
        border_ids = border_ids[border_ids > 0]
        labels = labels.copy()
        labels[np.isin(labels, border_ids)] = 0
        return labels

    raise ValueError(f"Unknown border mode: {mode}")


def segment_volume(cp_model, h_norm, h_min, h_max, z_block, border_mode):
    """
    Segment nuclei block-wise along z with Cellpose (3D mode) and stitch the blocks.

    For every data block: preprocessing -> Cellpose -> remove nuclei touching the
    block border -> relabel. The labels of all blocks are shifted so that they are
    unique over the whole volume, so measurements can be done on the stitched volume.

    Input:
        cp_model: Loaded Cellpose model.
        h_norm: Normalized H volume (Z, Y, X) in [0, 1].
        h_min: Original minimum intensity of the H channel.
        h_max: Original maximum intensity of the H channel.
        z_block: Maximum number of z-slices per block (0 / None = whole volume).
            The volume is split into ceil(Z / z_block) blocks of (almost) equal size,
            so there is never a tiny last block.
        border_mode: "all", "z" or "none" (see remove_border_nuclei).

    Output:
        Tuple (masks, n_removed):
        masks: uint32 label volume with labels 1..N, unique over all blocks.
        n_removed: Number of nuclei removed at block borders.
    """
    Z = h_norm.shape[0]
    n_blocks = int(np.ceil(Z / z_block)) if z_block else 1
    bounds = np.linspace(0, Z, n_blocks + 1).astype(int)

    masks = np.zeros(h_norm.shape, dtype=np.uint32)
    label_offset = 0
    n_removed = 0

    for z0, z1 in zip(bounds[:-1], bounds[1:]):
        image = to_uint16(h_norm[z0:z1], h_min, h_max)
        image = preprocess_image(image)

        block_masks, _, _, _ = cp_model.eval(
            image,
            batch_size=SEG_CONFIG["batch_size"],
            channels=[0, 0],
            diameter=SEG_CONFIG["diameter"],
            do_3D=True,
            flow_threshold=SEG_CONFIG["flow_threshold"],
            min_size=SEG_CONFIG["min_size"],
        )
        block_masks = np.asarray(block_masks)
        n_before = int(block_masks.max())  # Cellpose labels are sequential 1..n.

        # Remove nuclei touching the block border, then make the labels sequential again.
        block_masks = remove_border_nuclei(block_masks, border_mode)
        block_masks, _, _ = relabel_sequential(block_masks)
        block_masks = block_masks.astype(np.uint32)
        n_after = int(block_masks.max())
        n_removed += n_before - n_after

        # Shift labels so that they stay unique across blocks.
        block_masks[block_masks > 0] += label_offset
        masks[z0:z1] = block_masks
        label_offset += n_after

        del image, block_masks
        gc.collect()
        torch.cuda.empty_cache()

    return masks, n_removed


# =========================================================
# GPU WORKER (INFERENCE + B-SPLINE + CELLPOSE)
# =========================================================
def init_gpu_worker(gpu_queue, args, meta_by_volume):
    """
    Initialize one GPU worker process: assign a GPU and load all models once.

    Input:
        gpu_queue: Queue with GPU indices, one entry per worker process.
        args: Parsed command-line arguments.
        meta_by_volume: Dict volume_id -> list of patch metadata.
    """
    # Requires cellpose < 4 (same API as the original script).
    from cellpose import models

    gpu_id = gpu_queue.get()
    device = torch.device(f"cuda:{gpu_id}")
    torch.cuda.set_device(device)

    # Select coordinate-aware or standard model architectures.
    kwargs = dict(
        num_dense_blocks=MODEL_CONFIG["num_dense_blocks"],
        num_layers_per_block=MODEL_CONFIG["num_layers_per_block"],
        channels=MODEL_CONFIG["channels"],
        number_of_channels=MODEL_CONFIG["number_of_channels"],
        n_heads=MODEL_CONFIG["n_heads"],
    )
    if args.with_cord:
        model_local = DenseNet_Cord(**kwargs).to(device)
        model_global = DenseNet_with_global_cord(**kwargs).to(device)
    else:
        model_local = DenseNet(**kwargs).to(device)
        model_global = DenseNet_with_global(**kwargs).to(device)

    # Load the EMA weights of both trained models.
    ckpt_local = torch.load(args.model_path_local, map_location=device)
    model_local.load_state_dict(ckpt_local["ema_model"])
    model_local.eval()

    ckpt_global = torch.load(args.model_path_global, map_location=device)
    model_global.load_state_dict(ckpt_global["ema_model"])
    model_global.eval()

    # Cellpose nuclei model, loaded once per process and bound to this GPU.
    cp_model = models.Cellpose(
        gpu=True,
        model_type="nuclei",
        device=device,
        net_avg=SEG_CONFIG["net_avg"],
    )

    _WORKER.update(
        gpu_id=gpu_id,
        device=device,
        args=args,
        meta_by_volume=meta_by_volume,
        model_local=model_local,
        model_global=model_global,
        cp_model=cp_model,
    )
    print(f"GPU worker (pid {os.getpid()}) ready on cuda:{gpu_id}", flush=True)


def process_volume_gpu(volume_path):
    """
    Task executed in a GPU worker: reconstruct and segment one volume.
    Errors are caught so that one broken volume does not stop the whole run.

    Input:
        volume_path: Path string from the selection JSON.

    Output:
        Dict with volume_id, status ("ok" or "error") and timing / error message.
    """
    volume_id = get_volume_id(volume_path)
    try:
        return _process_volume_gpu(Path(volume_path))
    except Exception:
        return {
            "volume_id": volume_id,
            "status": "error",
            "error": traceback.format_exc(),
        }


def _process_volume_gpu(volume_path):
    """
    Reconstruct one volume with all methods and save the Cellpose masks.

    The sources are processed one after another and each reconstruction is freed
    right after its segmentation, so only one full-size volume is kept at a time.

    Input:
        volume_path: Path from the selection JSON.

    Output:
        Dict with volume_id, status and elapsed time.
    """
    args = _WORKER["args"]
    device = _WORKER["device"]
    cp_model = _WORKER["cp_model"]
    t_start = time.time()

    volume_id, full_path, interp_path, global_path = resolve_paths(volume_path, args)

    # Only compute masks that do not exist yet (resume support).
    need = {
        s: args.overwrite or not mask_path_for(args.masks_dir, volume_id, s).exists()
        for s in SOURCES
    }
    if not any(need.values()):
        return {"volume_id": volume_id, "status": "ok", "seconds": 0.0, "skipped": True}

    # =====================================================
    # LOAD GROUND TRUTH (H channel) AND H INTENSITY RANGE
    # =====================================================
    with h5py.File(full_path, "r") as f_gt:
        gt_h = f_gt["H"][:].astype(np.float32)
        # Original H intensity range, stored as attributes of the HDF5 file.
        h_min = float(f_gt.attrs["min_h"])
        h_max = float(f_gt.attrs["max_h"])
    vol_shape = gt_h.shape
    print(f"[{volume_id}] H range: min={h_min:.3f}, max={h_max:.3f}", flush=True)

    def segment_and_save(source, h_vol):
        """Segment one H volume block-wise, save the mask and free the memory."""
        masks, n_removed = segment_volume(
            cp_model, h_vol, h_min, h_max, args.z_block, args.border_mode
        )
        save_mask(mask_path_for(args.masks_dir, volume_id, source), masks)
        print(
            f"[{volume_id}] {source}: {int(masks.max())} nuclei kept, "
            f"{n_removed} removed at block borders",
            flush=True,
        )
        del masks
        gc.collect()
        torch.cuda.empty_cache()

    # =====================================================
    # GROUND TRUTH
    # =====================================================
    if need["ground_truth"]:
        segment_and_save("ground_truth", gt_h)

    # =====================================================
    # B-SPLINE (built from the sparse GT slices)
    # =====================================================
    if need["bspline"]:
        h_bspline = bspline_reconstruct(gt_h, step=args.sparse_step)
        segment_and_save("bspline", h_bspline)
        del h_bspline

    # The GT volume is not needed any more.
    del gt_h
    gc.collect()

    # =====================================================
    # LOCAL / GLOBAL DENSENET
    # =====================================================
    need_models = [n for n in ("local", "global") if need[n]]
    if need_models:
        volume_meta = _WORKER["meta_by_volume"].get(volume_id, [])
        if len(volume_meta) == 0:
            raise ValueError(f"No patches found for volume {volume_id}")

        # Interpolated volume is the model input (same as in the original script).
        interp = load_channels(interp_path, list(MODEL_CONFIG["channels"]))

        runners = {}
        g_vol = None
        if "local" in need_models:
            runners["local"] = (_WORKER["model_local"], None)
        if "global" in need_models:
            # Downsampled global context volume incl. confidence channel.
            g_np = load_channels_global(global_path)
            g_vol = torch.from_numpy(g_np).unsqueeze(0).to(device)
            runners["global"] = (_WORKER["model_global"], g_vol)

        recons = reconstruct_with_models(
            volume_meta, interp, runners, vol_shape, args, device
        )

        # Free the inference inputs before the memory-hungry segmentation starts.
        del interp
        runners.clear()
        g_vol = None
        gc.collect()
        torch.cuda.empty_cache()

        for name in list(recons):
            segment_and_save(name, recons.pop(name))

    return {
        "volume_id": volume_id,
        "status": "ok",
        "seconds": time.time() - t_start,
        "skipped": False,
    }


def load_channels_global(global_path):
    """
    Load the downsampled global context volume (image channels + confidence).

    Input:
        global_path: Path to the downsampled HDF5 file.

    Output:
        float32 array with shape (C + 1, Z, Y, X).
    """
    keys = list(MODEL_CONFIG["channels"]) + ["confidence"]
    with h5py.File(global_path, "r", swmr=True, libver="latest") as f:
        return np.stack([f[k][:] for k in keys], axis=0).astype(np.float32)


# =========================================================
# MEASUREMENTS: VOLUME, NUCLEUS COUNT, SURFACE AREA (CPU)
# =========================================================
def mask_surface_area(binary, spacing):
    """
    Surface area of a binary 3D object via marching cubes.

    Input:
        binary: Boolean 3D array (single nucleus crop or the whole foreground).
        spacing: Voxel size (z, y, x).

    Output:
        Surface area in squared spacing units (NaN if the mesh cannot be built).
    """
    if not binary.any():
        return 0.0

    # Zero padding closes the surface of objects that touch the array border.
    padded = np.pad(binary, 1, mode="constant").astype(np.float32)
    
    # Fill internal holes, as in the original implementation.
    structure = np.ones((3,) * padded.ndim)
    padded = ndimage.binary_fill_holes(padded, structure)

    try:
        verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=spacing)
    except (ValueError, RuntimeError):
        return float("nan")
    return float(mesh_surface_area(verts, faces))


def nucleus_level_stats(mask, spacing):
    """
    Measure volume and surface area of every single nucleus in a label volume.

    Input:
        mask: Label volume (0 = background).
        spacing: Voxel size (z, y, x).

    Output:
        List of dicts (one per nucleus) with label, volume_voxels, volume and
        surface_area. Volume / surface area are in spacing units (cubed / squared).
    """
    voxel_volume = float(np.prod(spacing))

    # Bounding boxes allow us to work on a small crop per nucleus.
    slices = ndimage.find_objects(mask.astype(np.int32, copy=False))

    rows = []
    for label, slc in enumerate(slices, start=1):
        if slc is None:  # Label does not exist.
            continue

        nucleus = mask[slc] == label
        n_voxels = int(nucleus.sum())
        if n_voxels == 0:
            continue

        rows.append(
            {
                "label": label,
                "volume_voxels": n_voxels,
                "volume": n_voxels * voxel_volume,
                "surface_area": mask_surface_area(nucleus, spacing),
            }
        )
    return rows


def volume_level_stats(nucleus_rows, mask, spacing):
    """
    Aggregate nucleus measurements to full-volume statistics.

    Input:
        nucleus_rows: Output of nucleus_level_stats for this mask.
        mask: Label volume (needed for the foreground surface area).
        spacing: Voxel size (z, y, x).

    Output:
        Dict with nucleus count, total / mean / median nucleus volume, total
        surface area (sum over single nuclei), foreground surface area (union of
        all nuclei) and mean / median nucleus surface area.
    """
    volumes = np.array([r["volume"] for r in nucleus_rows], dtype=np.float64)
    areas = np.array([r["surface_area"] for r in nucleus_rows], dtype=np.float64)
    n = len(nucleus_rows)

    return {
        "n_nuclei": n,
        "total_volume": float(volumes.sum()) if n else 0.0,
        "mean_nucleus_volume": float(volumes.mean()) if n else np.nan,
        "median_nucleus_volume": float(np.median(volumes)) if n else np.nan,
        # Sum of the surface areas of all single nuclei.
        "total_surface_area": float(np.nansum(areas)) if n else 0.0,
        # Surface of the union of all nuclei (touching nuclei share no surface).
        "foreground_surface_area": mask_surface_area(mask > 0, spacing),
        "mean_nucleus_surface_area": float(np.nanmean(areas)) if n else np.nan,
        "median_nucleus_surface_area": float(np.nanmedian(areas)) if n else np.nan,
    }


def rel_error(value, reference):
    """Relative error (value - reference) / reference, NaN if reference is 0."""
    return (value - reference) / reference if reference > 0 else np.nan


def compute_volume_metrics(volume_id, masks_dir, spacing):
    """
    Task executed in a CPU worker: measure all stitched masks of one volume.

    Input:
        volume_id: Volume ID.
        masks_dir: Directory containing the saved (stitched) masks.
        spacing: Voxel size (z, y, x).

    Output:
        Tuple (volume_rows, nucleus_rows):
        volume_rows: one dict per source with full-volume statistics.
        nucleus_rows: one dict per nucleus and source.
    """
    volume_rows = []
    nucleus_rows = []
    gt_stats = None

    for source in SOURCES:
        mask = tifffile.imread(mask_path_for(masks_dir, volume_id, source))

        # Nucleus level: every nucleus individually.
        nuclei = nucleus_level_stats(mask, spacing)
        for r in nuclei:
            nucleus_rows.append({"volume_id": volume_id, "method": source, **r})

        # Full-volume level: aggregation of the nuclei.
        stats = volume_level_stats(nuclei, mask, spacing)
        row = {"volume_id": volume_id, "method": source, **stats}

        if source == "ground_truth":
            gt_stats = stats

        volume_rows.append(row)
        del mask
        gc.collect()

    # Relative errors of the reconstruction methods to the ground-truth segmentation.
    for row in volume_rows:
        for key in ("n_nuclei", "total_volume", "total_surface_area",
                    "foreground_surface_area"):
            if row["method"] == "ground_truth":
                row[f"{key}_rel_error"] = np.nan
            else:
                row[f"{key}_rel_error"] = rel_error(row[key], gt_stats[key])

    return volume_rows, nucleus_rows


# =========================================================
# MAIN PIPELINE
# =========================================================
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--selection",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/INR_selected_volumes.json",
    )
    parser.add_argument(
        "--model_path_local",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_exps_new_val_500/best_model.pth",
    )
    parser.add_argument(
        "--model_path_global",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/densenet_with_global_exps_new/best_model.pth",
    )
    parser.add_argument(
        "--coords_path",
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/patch_coordinates_test_128_overlap_10.json",
    )
    parser.add_argument(
        "--output_dir",
        default="/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results",
    )
    parser.add_argument(
        "--interp_dir",
        default=None,
        help="Folder with interpolated model inputs (default: <base>/interpolated).",
    )
    parser.add_argument("--with_cord", action="store_true")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=2,
        help="Number of GPU worker processes (distributed round-robin over GPUs).",
    )
    parser.add_argument(
        "--metric_workers",
        type=int,
        default=min(4, max(1, (os.cpu_count() or 2) // 2)),
        help="Number of CPU processes for the measurements (each one holds a full "
        "mask in RAM, reduce this if the RAM runs out).",
    )
    parser.add_argument("--sparse_step", type=int, default=5)
    parser.add_argument(
        "--voxel_size",
        type=float,
        nargs=3,
        default=[0.896, 0.896, 0.896],
        metavar=("Z", "Y", "X"),
        help="Voxel size (Z Y X). Volumes are reported in these units cubed, "
        "surface areas in these units squared.",
    )
    parser.add_argument(
        "--z_block",
        type=int,
        default=100,
        help="Maximum number of z-slices per data block for Cellpose. The volume is "
        "split into ceil(Z / z_block) equally sized blocks (0 = whole volume).",
    )
    parser.add_argument(
        "--border_mode",
        choices=["all", "z", "none"],
        default="all",
        help="Which nuclei are removed per data block: 'all' = skimage clear_border "
        "(all block faces, as in the paper), 'z' = only nuclei touching the first or "
        "last z-slice of a block, 'none' = keep all.",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Recompute masks that already exist."
    )

    args = parser.parse_args()

    assert MODEL_CONFIG["channels"] in ("H", "HE"), "H channel required for segmentation"

    # Load the list of volumes selected for evaluation.
    with open(args.selection, "r") as f:
        selection = json.load(f)
    volume_paths = [Path(item["path"]) for item in selection["selection"]]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(volume_paths)} selected volumes")

    # Masks are stored in a folder that encodes the segmentation settings, so masks
    # from runs with other settings (e.g. without blocks) are never reused by mistake.
    tag = f"zblock{args.z_block if args.z_block else 'full'}_border-{args.border_mode}"
    args.masks_dir = str(output_dir / f"masks_{tag}")
    print(f"Masks directory: {args.masks_dir}")

    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("No CUDA GPUs found")
    print(f"Found {n_gpus} GPUs, using {args.num_workers} GPU workers")

    # Load patch metadata once and keep only the selected volumes.
    selected_ids = {get_volume_id(p) for p in volume_paths}
    meta_by_volume = defaultdict(list)
    with open(args.coords_path, "r") as f:
        for m in json.load(f):
            if m["volume_id"] in selected_ids:
                meta_by_volume[m["volume_id"]].append(m)

    ctx = multiprocessing.get_context("spawn")
    gpu_queue = ctx.Queue()
    for i in range(args.num_workers):
        gpu_queue.put(i % n_gpus)

    volume_rows_all = []
    nucleus_rows_all = []
    failed = []

    with ProcessPoolExecutor(
        max_workers=args.num_workers,
        mp_context=ctx,
        initializer=init_gpu_worker,
        initargs=(gpu_queue, args, dict(meta_by_volume)),
    ) as gpu_pool, ProcessPoolExecutor(
        max_workers=args.metric_workers, mp_context=ctx
    ) as cpu_pool:

        # Volumes are handed out dynamically to whichever GPU worker is free.
        gpu_futures = [gpu_pool.submit(process_volume_gpu, str(p)) for p in volume_paths]

        # As soon as the masks of a volume exist, its measurements run on the CPU
        # pool while the GPUs already work on the next volumes.
        metric_futures = {}
        for fut in tqdm(as_completed(gpu_futures), total=len(gpu_futures), desc="GPU stage"):
            res = fut.result()
            if res["status"] != "ok":
                failed.append(res)
                tqdm.write(f"FAILED {res['volume_id']}:\n{res['error']}")
                continue
            tqdm.write(f"Done {res['volume_id']} ({res['seconds'] / 60:.1f} min)")
            mf = cpu_pool.submit(
                compute_volume_metrics, res["volume_id"], args.masks_dir, tuple(args.voxel_size)
            )
            metric_futures[mf] = res["volume_id"]

        for fut in tqdm(as_completed(metric_futures), total=len(metric_futures), desc="Measurements"):
            try:
                v_rows, n_rows = fut.result()
                volume_rows_all.extend(v_rows)
                nucleus_rows_all.extend(n_rows)
            except Exception:
                failed.append(
                    {"volume_id": metric_futures[fut], "status": "error",
                     "error": traceback.format_exc()}
                )
                tqdm.write(f"Measurements FAILED for {metric_futures[fut]}")

    if failed:
        with open(output_dir / "failed_volumes.json", "w") as f:
            json.dump(failed, f, indent=2)
        print(f"{len(failed)} volumes failed, see failed_volumes.json")

    if not volume_rows_all:
        raise RuntimeError("No results were produced")

    # =====================================================
    # SAVE VOLUME-LEVEL AND NUCLEUS-LEVEL RESULTS
    # =====================================================
    method_type = pd.CategoricalDtype(categories=SOURCES, ordered=True)

    df_vol = pd.DataFrame(volume_rows_all)
    df_vol["method"] = df_vol["method"].astype(method_type)
    df_vol = df_vol.sort_values(["volume_id", "method"]).reset_index(drop=True)
    df_vol["method"] = df_vol["method"].astype(str)

    df_nuc = pd.DataFrame(nucleus_rows_all)
    df_nuc["method"] = df_nuc["method"].astype(method_type)
    df_nuc = df_nuc.sort_values(["volume_id", "method", "label"]).reset_index(drop=True)
    df_nuc["method"] = df_nuc["method"].astype(str)

    df_vol.to_csv(output_dir / "results_volume_level.csv", index=False)
    df_vol.to_parquet(output_dir / "results_volume_level.parquet", index=False)
    df_nuc.to_csv(output_dir / "results_nucleus_level.csv", index=False)
    df_nuc.to_parquet(output_dir / "results_nucleus_level.parquet", index=False)

    # =====================================================
    # SUMMARY
    # =====================================================
    # Volume level: mean / std over volumes per method.
    vol_cols = [c for c in df_vol.columns if c not in ("volume_id", "method")]
    summary_vol = df_vol.groupby("method")[vol_cols].agg(["mean", "std"])
    summary_vol = summary_vol.reindex([s for s in SOURCES if s in summary_vol.index])
    summary_vol.to_csv(output_dir / "summary_volume_level.csv")

    # Nucleus level: all nuclei of all volumes pooled per method.
    nuc_cols = ["volume", "surface_area"]
    summary_nuc = df_nuc.groupby("method")[nuc_cols].agg(["count", "mean", "median", "std"])
    summary_nuc = summary_nuc.reindex([s for s in SOURCES if s in summary_nuc.index])
    summary_nuc.to_csv(output_dir / "summary_nucleus_level.csv")

    summary = {"volume_level": {}, "nucleus_level": {}}
    for method in summary_vol.index:
        sub = df_vol[df_vol["method"] == method]
        summary["volume_level"][method] = {"n_volumes": int(len(sub))}
        for c in vol_cols:
            summary["volume_level"][method][f"{c}_mean"] = float(sub[c].mean())
            summary["volume_level"][method][f"{c}_std"] = float(sub[c].std())
    for method in summary_nuc.index:
        sub = df_nuc[df_nuc["method"] == method]
        summary["nucleus_level"][method] = {"n_nuclei_pooled": int(len(sub))}
        for c in nuc_cols:
            summary["nucleus_level"][method][f"{c}_mean"] = float(sub[c].mean())
            summary["nucleus_level"][method][f"{c}_median"] = float(sub[c].median())
            summary["nucleus_level"][method][f"{c}_std"] = float(sub[c].std())

    with open(output_dir / "summary_segmentation.json", "w") as f:
        json.dump(summary, f, indent=4)

    # Print the most important numbers to the console.
    key_cols = ["n_nuclei", "total_volume", "total_surface_area",
                "foreground_surface_area", "median_nucleus_volume",
                "median_nucleus_surface_area"]
    print("\n=== Volume level: mean over volumes ===")
    print(df_vol.groupby("method")[key_cols].mean().reindex(SOURCES).to_string(float_format="%.2f"))
    print("\n=== Nucleus level: all nuclei pooled ===")
    print(df_nuc.groupby("method")[nuc_cols].median().reindex(SOURCES).to_string(float_format="%.2f"))


if __name__ == "__main__":
    # Use the spawn method to safely initialize CUDA in worker processes.
    multiprocessing.set_start_method("spawn", force=True)
    main()