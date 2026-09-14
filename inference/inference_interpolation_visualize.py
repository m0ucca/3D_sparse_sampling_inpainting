"""
3D B-Spline Interpolation Visualization
----------------------------------------
Creates a sparse H&E volume by selecting every nth z-slice, reconstructs the
full volume using cubic B-spline interpolation, and visualizes the result in Napari.

Input:
    - HDF5 volume containing H and E channels.
    - Sparse sampling interval along the z-axis.

Output:
    - Interactive Napari visualization of the reconstructed H and E channels.

Usage:
    python inference_interpolation_visualize.py

    Optional arguments:
        --volume <PATH_TO_HDF5_VOLUME>
        --step <SPARSE_SAMPLING_STEP>
"""

import argparse

import h5py
import napari
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_laplace
from skimage.metrics import structural_similarity as ssim

# =========================================================
# LOAD VOLUME
# =========================================================


def load_volume(path):
    """
    Load the H and E channels from an HDF5 volume.

    Args:
        path: Path to the input HDF5 volume.

    Returns:
        Tuple containing the H and E channels as float32 arrays.
    """
    with h5py.File(path, "r") as f:

        h = f["H"][:].astype(np.float32)
        e = f["E"][:].astype(np.float32)

    return h, e


# =========================================================
# CREATE SPARSE VOLUME
# =========================================================


def create_sparse_volume(volume, step=5):
    """
    Create a sparse volume by retaining every nth slice along the z-axis.

    Args:
        volume: Input volume with shape (Z, Y, X).
        step: Sampling interval along the z-axis.

    Returns:
        Sparse volume containing every nth z-slice.
    """
    return volume[::step]


# =========================================================
# B-SPLINE INTERPOLATION
# =========================================================


def bspline_reconstruct(sparse_volume, target_shape, step=5):
    """
    Reconstruct a sparse volume using cubic B-spline interpolation.

    Args:
        sparse_volume: Sparse input volume with shape (Z_sparse, Y, X).
        target_shape: Shape of the original volume as (Z, Y, X).
        step: Sampling interval between retained z-slices.

    Returns:
        Reconstructed volume with the specified target shape.
    """
    sparse_img = sitk.GetImageFromArray(sparse_volume)

    # Set the physical z-spacing to account for the sparse sampling interval.
    sparse_img.SetSpacing((1.0, 1.0, float(step)))

    # Define the target dimensions in SimpleITK order: X, Y, Z.
    target_size = [
        target_shape[2],  # X
        target_shape[1],  # Y
        target_shape[0],  # Z
    ]

    target_spacing = (
        1.0,
        1.0,
        1.0,
    )

    # Resample the sparse volume to the original grid using cubic B-spline interpolation.
    reconstructed = sitk.Resample(
        sparse_img,
        target_size,
        sitk.Transform(),
        sitk.sitkBSpline,
        sparse_img.GetOrigin(),
        target_spacing,
        sparse_img.GetDirection(),
        0.0,
        sitk.sitkFloat32,
    )

    return sitk.GetArrayFromImage(reconstructed)


# =========================================================
# MAIN
# =========================================================


def main():
    """Load, reconstruct, and visualize a sparse H&E volume in Napari."""

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--volume",
        type=str,
        default="/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/c002_B_subvol_006.h5",
        help="Path to HDF5 volume",
    )

    parser.add_argument(
        "--step",
        type=int,
        default=5,
        help="Sampling interval",
    )

    args = parser.parse_args()

    print("Loading volume...")
    h, e = load_volume(args.volume)
    print(h.shape)

    # Create sparse H and E volumes by retaining every nth z-slice.
    sparse_h = create_sparse_volume(h, args.step)
    sparse_e = create_sparse_volume(e, args.step)

    print("Reconstructing...")

    # Reconstruct the H and E channels independently using B-spline interpolation.
    reconstruction_h = bspline_reconstruct(
        sparse_h,
        h.shape,
        args.step,
    )

    reconstruction_e = bspline_reconstruct(
        sparse_e,
        e.shape,
        args.step,
    )

    # Restrict reconstructed intensities to the normalized range [0, 1].
    reconstruction_h = np.clip(reconstruction_h, 0.0, 1.0)
    reconstruction_e = np.clip(reconstruction_e, 0.0, 1.0)

    print(reconstruction_h.shape)

    # Launch an interactive Napari viewer for the reconstructed channels.
    print("Launching Napari...")

    viewer = napari.Viewer(ndisplay=2)
    viewer.dims.axis_labels = ["Z", "Y", "X"]
    voxel_size = (0.896, 0.896, 0.896)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "µm"

    viewer.add_image(
        reconstruction_h,
        name="Interpolation H",
        rendering="iso",
        colormap="blue",
        opacity=1,
        iso_threshold=0.2,
        scale=voxel_size,
    )

    viewer.add_image(
        reconstruction_e,
        name="Interpolation E",
        rendering="iso",
        colormap="pink",
        opacity=1,
        iso_threshold=0.2,
        scale=voxel_size,
    )
    napari.run()


if __name__ == "__main__":
    main()
