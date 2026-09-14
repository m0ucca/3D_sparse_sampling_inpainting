"""
3D HDF5 Volume Viewer
---------------------

This script loads selected central slices from a 3D HDF5 dataset and
visualizes them interactively using Napari.

Main features:
- HDF5 dataset loading
- Lazy loading of only the required slices
- Extraction of central z-, y-, and x-oriented slices
- Configurable number of displayed slices
- Configurable physical voxel scaling
- Interactive Napari visualization

Input:
    HDF5 file containing a 3D image dataset.

Output:
    Interactive Napari visualization of central z-, y-, and x-oriented
    slices of the input volume.

Usage:
    python view_volume.py --path <PATH_TO_HDF5> --dataset <DATASET_NAME>
    --n <NUMBER_OF_SLICES> --scale <Z> <Y> <X>
"""

import argparse

import h5py
import napari
import numpy as np


def get_slice_indices(center, n):
    """
    Calculate the indices of a symmetric group of slices around a center index.

    Parameters:
        center: Center index of the selected slices.
        n: Number of slices requested around the center.

    Returns:
        List of slice indices centered around the specified position.
    """
    # Calculate the number of slices extending on either side of the center.
    half = n // 2

    # Generate the consecutive slice indices around the center.
    return list(range(center - half, center + half + 1))


def main():
    """
    Parse command-line arguments, load the selected volume slices,
    and display them in Napari.

    The function determines the center of the input volume and extracts
    a configurable number of slices along each spatial axis. Only these
    required slices are loaded from the HDF5 dataset to reduce memory usage.
    """
    # Configure the command-line interface.
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--path",
        type=str,
        default="/media/rishabh/SSD_1/XU2024/test/full/M271_MoE_P620_normalized.h5",
    )
    parser.add_argument("--dataset", type=str, default="image")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--scale", type=float, nargs=3, default=(5, 1.1152, 1.1152))

    args = parser.parse_args()

    # Open the HDF5 file and access the requested dataset.
    with h5py.File(args.path, "r") as f:
        dset = f[args.dataset]

        # Report the input dataset dimensions and data type.
        print("shape:", dset.shape, "dtype:", dset.dtype)
        print("Loading Volume")

        # Determine the center voxel of the volume.
        cz, cy, cx = np.array(dset.shape) // 2

        # Calculate the central slice indices along each spatial axis.
        z_idx = get_slice_indices(cz, args.n)
        print(f"z_idx={z_idx}")
        y_idx = get_slice_indices(cy, args.n)
        print(f"y_idx={y_idx}")
        x_idx = get_slice_indices(cx, args.n)
        print(f"x_idx={x_idx}")

        # Load only the required slices instead of the complete volume.
        # ---- lazy loading ONLY needed slices ----
        z_slices = dset[z_idx, :, :]
        y_slices = dset[:, y_idx, :]
        x_slices = dset[:, :, x_idx]
        print("z:", z_slices.shape)
        print("y:", y_slices.shape)
        print("x:", x_slices.shape)

    # Create the Napari viewer.
    viewer = napari.Viewer()

    # Read the physical voxel dimensions from the command-line arguments.
    sz, sy, sx = args.scale

    # Calculate the physical translation required to position each
    # extracted slice at its original location within the volume.
    half = args.n // 2
    translate_x = (cx - half) * sx
    translate_y = (cy - half) * sy
    translate_z = (cz - half) * sz

    # Display the z-oriented slices at their physical z-position.
    viewer.add_image(z_slices, scale=args.scale, translate=(translate_z, 0, 0))

    # Display the y-oriented slices at their physical y-position.
    viewer.add_image(y_slices, scale=args.scale, translate=(0, translate_y, 0))

    # Display the x-oriented slices at their physical x-position.
    viewer.add_image(x_slices, scale=args.scale, translate=(0, 0, translate_x))

    # Start the interactive Napari application.
    napari.run()


if __name__ == "__main__":
    main()


# Example commands for viewing central slices of downsampled volumes.
# python view_volume.py --path "/media/rishabh/SSD_1/XU2024/train/downsampled_256/M260_MoE_P60_normalized_downsampled.h5" --n 200 --scale 1 1 1
# python view_volume.py --path "/media/rishabh/SSD_1/XU2024/test/downsampled_256/M271_MoE_P620_normalized_downsampled.h5" --n 20 --scale 1 1 1
