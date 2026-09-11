#!/usr/bin/env python3
import argparse
import os
from functools import partial
from glob import glob
from multiprocessing import Pool

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def process_volume_z_chunked(h5_file, output_file, step):
    """
    Processes large H5 volumes by chunking ONLY along the Z-axis while loading
    X and Y completely. Applies masking, resolution alignment (isotropy),
    and a strict 4-level masked average pooling image pyramid.
    """
    # Physical resolutions: Z = 5000 nm, Y = 1152 nm, X = 1152 nm
    res_z, res_y, res_x = 5000, 1152, 1152

    with h5py.File(h5_file, "r") as f_in:
        shape = f_in["image"].shape  # (Z, Y, X)

        # --- STEP 1: CALCULATE GLOBAL TARGET SHAPES ---
        # Match X and Y resolutions to Z resolution (5000 nm) to achieve isotropy
        global_y_iso = int(round(shape[1] * res_y / res_z))
        global_x_iso = int(round(shape[2] * res_x / res_z))

        # Define 3-level pyramid dimensions for tracking X and Y downscaling
        # Total reduction factor after 3 levels is 2^3 = 8
        num_levels = 3
        reduction = 2**num_levels

        final_z = int(
            np.ceil(shape[0] / reduction)
        )  # to avoid out of bound in case of padding
        final_y = global_y_iso // reduction
        final_x = global_x_iso // reduction

        # Pre-allocate small output grids in memory
        accum = np.zeros((final_z, final_y, final_x), dtype=np.float32)
        mask_accum = np.zeros((final_z, final_y, final_x), dtype=np.float32)

        # Chunk size for Z must be a multiple of 8 to fit the 4-level pyramid perfectly.
        # Keeping it at 16 protects against RAM spikes since X and Y are fully loaded.
        chunk_z_size = 16

        for z_start in range(0, shape[0], chunk_z_size):
            z_end = min(z_start + chunk_z_size, shape[0])
            orig_z = z_end - z_start

            # Load X and Y fully, chunk only along Z
            img = f_in["image"][z_start:z_end, :, :]
            pad = (chunk_z_size - orig_z) % chunk_z_size

            if pad > 0:
                img = np.pad(img, ((0, pad), (0, 0), (0, 0)), mode="constant")
            actual_chunk_z = img.shape[0]

            # --- STEP 2: LIVE SPARSIFICATION MASK ---
            global_z = np.arange(actual_chunk_z) + z_start
            keep = global_z % step == 0

            if pad > 0:
                keep[-pad:] = False

            known = img[keep]

            # --- STEP 3: ISOTROPIZATION (Downsample X/Y to match Z resolution) ---
            known = torch.from_numpy(known).float().unsqueeze(1)  # (N_known,1,Y,X)

            known = F.interpolate(
                known,
                size=(global_y_iso, global_x_iso),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            t = torch.zeros((1, 1, actual_chunk_z, global_y_iso, global_x_iso))
            t_m = torch.zeros_like(t)

            t[0, 0, keep] = known.squeeze(1)
            t_m[0, 0, keep] = 1
            # --- STEP 4: 3-LEVEL IMAGE PYRAMID (Masked Average Pooling) ---
            for _ in range(num_levels):
                t = F.avg_pool3d(t, kernel_size=2, stride=2)
                t_m = F.avg_pool3d(t_m, kernel_size=2, stride=2)

            out_chunk = t.squeeze(0).squeeze(0).cpu().numpy()
            out_chunk_m = t_m.squeeze(0).squeeze(0).cpu().numpy()

            reduction = 2**num_levels

            out_z_start = z_start // reduction
            out_z_end = min(
                out_z_start + out_chunk.shape[0], accum.shape[0]
            )  # avoid out of bound

            valid_z = out_z_end - out_z_start

            accum[out_z_start:out_z_end] += out_chunk[:valid_z]
            mask_accum[out_z_start:out_z_end] += out_chunk_m[:valid_z]

        # --- STEP 5: FINAL PYRAMID MASK NORMALIZATION ---
        # Eliminate the artificial zeros by dividing by the downsampled mask grid
        final = accum / (mask_accum + 1e-6)

    # Write optimized datasets to storage
    with h5py.File(output_file, "w") as f_out:
        f_out.create_dataset(
            "image", data=final, compression="gzip", compression_opts=3
        )
        f_out.create_dataset(
            "confidence", data=mask_accum, compression="gzip", compression_opts=3
        )


# ==============================================================================
# Multiprocessing Infrastructure
# ==============================================================================
def process_volume(h5_file, output_folder, step):
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]
    output_file = os.path.join(output_folder, f"{volume_name}_downsampled.h5")

    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already exists.")
        return volume_name, True
    try:
        process_volume_z_chunked(h5_file, output_file, step)
        return volume_name, True
    except Exception as e:
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False


def run_split(files, output_folder, nproc=2, step=5):
    process_func = partial(process_volume, output_folder=output_folder, step=step)
    with Pool(nproc) as pool:
        results = list(
            tqdm(
                pool.imap_unordered(process_func, files),
                total=len(files),
                desc="Processing Z-Chunks through 3-Level Pyramid",
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Isotropic 4-Level Pyramid Downsampling with strict Z-axis chunking."
    )
    parser.add_argument(
        "--data_folder",
        type=str,
        required=True,
        help="Input directory containing split folders",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output directory path"
    )
    parser.add_argument(
        "--nproc",
        type=int,
        default=2,
        help="Number of parallel workers (Keep low to prevent RAM exhaustion!)",
    )
    parser.add_argument(
        "--step", type=int, default=5, help="Z-axis sampling step factor"
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = args.data_folder

    splits = ["train", "val", "test"]
    results = []

    for split in splits:
        input_folder = os.path.join(args.data_folder, split, "full")
        output_folder = os.path.join(args.output, split, "downsampled")
        os.makedirs(output_folder, exist_ok=True)

        volume_files = glob(os.path.join(input_folder, "*.h5"))
        if not volume_files:
            continue

        print(f"\nProcessing Split: {split} ({len(volume_files)} files found)")
        split_results = run_split(
            volume_files, output_folder, nproc=args.nproc, step=args.step
        )
        results.extend(split_results)

    processed = sum(1 for _, success in results if success)
    failed = sum(1 for _, success in results if not success)
    print(
        f"\nExecution Finished:\nSuccessfully processed: {processed}\nFailed: {failed}"
    )


if __name__ == "__main__":
    main()
