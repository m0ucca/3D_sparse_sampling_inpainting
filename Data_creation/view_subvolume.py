"""
Napari Viewer for 3D H&E LSFM Subvolumes
----------------------------------------

This script loads a 3D H&E subvolume stored in HDF5 format and
visualizes the H and E channels interactively using Napari.

Main features:
- Command-line input for selecting an HDF5 subvolume
- HDF5 loading of H and E channels
- Display of volume dimensions and normalization statistics
- Display of stored z-axis metadata
- 3D visualization with separate H and E image layers
- Physical voxel scaling in micrometers

Input:
    HDF5 subvolume containing datasets named "H" and "E".

Output:
    Interactive Napari visualization of the H and E channels.

Usage:
    python view_subvolume.py --subvolume <PATH_TO_SUBVOLUME>
"""

import argparse
import os

import h5py
import napari

# ====================
# Terminal interface
# ====================
# Parse the path to the HDF5 subvolume from the command line.
parser = argparse.ArgumentParser(description="View a 3D H&E subvolume (.h5) in Napari")
parser.add_argument(
    "--subvolume", type=str, required=True, help="Path to the .h5 subvolume file"
)
args = parser.parse_args()

# Check whether the requested HDF5 file exists before attempting to open it.
# Check file
if not os.path.exists(args.subvolume):
    raise FileNotFoundError(f"File not found: {args.subvolume}")

# ====================
# Load HDF5
# ====================
# Define the z-range that will be loaded for visualization.
z_start = 0
z_end = 1000

# Open the HDF5 file and load the H and E channels.
with h5py.File(args.subvolume, "r") as f:
    H = f["H"][z_start:z_end]
    E = f["E"][z_start:z_end]  # load full channel

    # Report the input file and loaded array dimensions.
    print("Loaded:", args.subvolume)
    print("Shape H:", H.shape)
    print("Shape E:", E.shape)

    # Display optional spatial metadata stored in the HDF5 attributes.
    # optional metadata
    print("z_start:", f.attrs.get("z_start"))
    print("z_end:", f.attrs.get("z_end"))
    print("=== NORMALIZED VALUE RANGE ===")

    # Display the intensity range of the H channel.
    print("H:")
    print("  min:", H.min())
    print("  max:", H.max())

    # Display the intensity range of the E channel.
    print("E:")
    print("  min:", E.min())
    print("  max:", E.max())

# ====================
# Napari viewer
# ====================
# Create a Napari viewer configured for 2D display of the 3D volume.
viewer = napari.Viewer(ndisplay=2)

# Label the three volume dimensions explicitly.
viewer.dims.axis_labels = ["Z", "Y", "X"]

# Define the physical voxel dimensions in micrometers.
voxel_size = (0.896, 0.896, 0.896)

# Enable the physical scale bar and specify its unit.
viewer.scale_bar.visible = True
viewer.scale_bar.unit = "µm"

# Add the H channel as a separate Napari image layer.
viewer.add_image(
    H,
    name="H",
    rendering="iso",
    colormap="blue",
    opacity=1,
    iso_threshold=0.2,
    scale=voxel_size,
)

# Add the E channel as a separate Napari image layer.
viewer.add_image(
    E,
    name="E",
    rendering="iso",
    colormap="pink",
    opacity=1,
    iso_threshold=0.2,
    scale=voxel_size,
)

# Start the interactive Napari application.
napari.run()


# Example commands for visualizing dense, sparse, interpolated, and simulated volumes.
# python view_subvolume.py --subvolume "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train/full/c048_A_subvol_003.h5"
# python view_subvolume.py --subvolume "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train/sparse/c048_A_subvol_003_sparse5.h5"
# python view_subvolume.py --subvolume "/media/rishabh/8750e5f0-bb20-4166-a89f-b35438027078/Data_Pathology_3D/subvolumes/train/interpolated/c048_A_subvol_003_sparse5_interpolated.h5"
# python view_subvolume.py --subvolume "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5"
# python view_subvolume.py --subvolume "/home/rishabh/Desktop/future_work_data/only_downsampled_z/c002_B_subvol_006_simulation_results_downsampled_z.h5"
# python view_subvolume.py --subvolume "/home/rishabh/Desktop/future_work_data/only_degradation/c002_B_subvol_006_simulation_results_no_sparse.h5"
# python view_subvolume.py --subvolume "/home/rishabh/Desktop/future_work_data/c002_B_subvol_006_simulation_results_sparse.h5"
