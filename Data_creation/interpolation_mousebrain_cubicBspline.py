#!/usr/bin/env python3
import os
import h5py
import numpy as np
from glob import glob
from tqdm import tqdm
from multiprocessing import Pool
import argparse
from functools import partial
import SimpleITK as sitk

# ====================
# Streaming Interpolation
# ====================
def bspline_reconstruct(volume, step):

    sparse = volume[::step]

    sparse_img = sitk.GetImageFromArray(sparse)

    # Sparse-Slices liegen step-mal weiter auseinander
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    target_size = [
        volume.shape[2],   # X
        volume.shape[1],   # Y
        volume.shape[0],   # Z
    ]

    reconstructed = sitk.Resample(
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

    return sitk.GetArrayFromImage(reconstructed)


# ====================
# Main interpolation wrapper
# ====================
def interpolate(dset, volume_name, output_folder,tile_size,step):

    z, y, x = dset.shape

    full_path = os.path.join(
        output_folder,
        f"{volume_name}_sparse5_cubicBspline_interpolated.h5"
    )

    with h5py.File(full_path, "w") as f:

        out = f.create_dataset(
            "image",
            shape=(z, y, x),
            dtype=np.float16,
            compression="gzip",
            compression_opts=3,
            chunks=(128,128,128)
        )

        total_tiles = (
            ((y + tile_size - 1) // tile_size) *
            ((x + tile_size - 1) // tile_size)
        )

        pbar = tqdm(total=total_tiles,
                    desc=f"{volume_name}",
                    leave=False)

        for y0 in range(0, y, tile_size):

            y1 = min(y0 + tile_size, y)

            for x0 in range(0, x, tile_size):

                x1 = min(x0 + tile_size, x)


                block = dset[:, y0:y1, x0:x1].astype(np.float32)

                rec = bspline_reconstruct(block, step)

                rec = np.clip(rec, 0.0, 1.0)

                out[:, y0:y1, x0:x1] = rec.astype(np.float16)

                del block
                del rec

                pbar.update(1)

        pbar.close()

    return z

# ====================
# Worker
# ====================
def process_volume(h5_file, output_folder, tile_size, step):
    volume_name = os.path.splitext(os.path.basename(h5_file))[0]

    output_file = os.path.join(
        output_folder,
        f"{volume_name}_sparse5_cubicBspline_interpolated.h5"
    )

    if os.path.exists(output_file):
        print(f"[SKIP] {volume_name} already processed.")
        return volume_name, True, 0

    try:
        with h5py.File(h5_file, "r") as f:
            vol = f["image"]
            n_slices = interpolate(vol,
            volume_name,
            output_folder,
            tile_size,
            step)

        return volume_name, True, n_slices

    except Exception as e:
        print(f"[ERROR] {volume_name}: {e}")
        return volume_name, False, 0


# ====================
# Multiprocessing
# ====================
def run_split(files, output_folder, tile_size, step, nproc=4):
    process_func = partial(
    process_volume,
    output_folder=output_folder,
    tile_size=tile_size,
    step=step,
)

    with Pool(nproc) as pool:
        results = list(tqdm(
            pool.imap_unordered(process_func, files),
            total=len(files),
            desc="Processing Volumes"
        ))

    return results


# ====================
# Main
# ====================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, required=True)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--nproc", type=int, default=3)
    parser.add_argument("--tile_size",type=int,default=1024)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()

    if args.output is None:
        args.output = args.data_folder

    results = []


    input_folder = os.path.join(args.data_folder, "test", "full")
    output_folder = os.path.join(args.output, "test", "reconstruction")
    os.makedirs(output_folder, exist_ok=True)

    volume_files = glob(os.path.join(input_folder, "*.h5"))
    print(f"Found {len(volume_files)} volumes.")

    results = run_split(
    volume_files,
    output_folder,
    args.tile_size,
    args.step,
    args.nproc,
)

    processed = sum(1 for _, success, _ in results if success)
    failed = sum(1 for _, success, _ in results if not success)
    total_slices = sum(n for _, success, n in results if success)

    print("\nSummary:")
    print(f"Successfully processed: {processed}")
    print(f"Failed: {failed}")
    print(f"Total Z-slices: {total_slices}")


if __name__ == "__main__":
    main()

#python interpolation_mousebrain_cubicBspline.py --data_folder "/media/rishabh/SSD_1/XU2024"
