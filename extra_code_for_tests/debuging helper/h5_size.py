import argparse
import os
from collections import defaultdict

import h5py
import numpy as np


def find_dataset(group, key=None):
    # If key is given, try direct access first
    if key and key in group:
        return group[key].shape

    # otherwise search recursively
    for k in group.keys():
        item = group[k]
        if isinstance(item, h5py.Dataset):
            return item.shape
        elif isinstance(item, h5py.Group):
            res = find_dataset(item, key)
            if res is not None:
                return res
    return None


def scan_h5_shapes(folder, dataset_key="volume"):
    shapes = []
    failed_files = []

    for fname in os.listdir(folder):
        if not fname.endswith(".h5"):
            continue

        path = os.path.join(folder, fname)

        try:
            with h5py.File(path, "r") as f:
                shape = find_dataset(f, dataset_key)

                if shape is not None:
                    shapes.append(shape)
                else:
                    failed_files.append(fname)

        except Exception as e:
            print(f"[ERROR] {fname}: {e}")
            failed_files.append(fname)

    if not shapes:
        print("No valid datasets found.")
        return

    shapes = np.array(shapes)

    print("\n=== H5 SHAPE STATISTICS ===")
    print(f"Folder: {folder}")
    print(f"Num files: {len(shapes)}")
    print(f"Unique shapes: {len(set(map(tuple, shapes)))}\n")

    print("Min shape:", shapes.min(axis=0))
    print("Max shape:", shapes.max(axis=0))
    print("Mean shape:", shapes.mean(axis=0).astype(int))

    print("\nTop shapes:")
    unique, counts = np.unique(shapes, axis=0, return_counts=True)

    for s, c in sorted(zip(unique, counts), key=lambda x: -x[1]):
        print(f"{tuple(s)} -> {c}")

    if failed_files:
        print("\nFiles without valid dataset:", len(failed_files))
        print(failed_files[:10])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=str, help="Path to folder with .h5 files")
    parser.add_argument(
        "--key", type=str, default="volume", help="Dataset key inside H5"
    )
    args = parser.parse_args()

    scan_h5_shapes(args.folder, args.key)

# python h5_size.py "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/downsampled_256"
# python h5_size.py "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train/full"
