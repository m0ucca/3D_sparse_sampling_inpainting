
import microsim.schema as ms
from microsim.schema.space import ShapeScaleSpace
from scipy.signal import fftconvolve
import psfmodels as psfm
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import h5py
import xarray as xr
from microsim.schema.dimensions import Axis
import napari
import json
from microsim.schema.space import ShapeScaleSpace, DownscaledSpace
import argparse
import os

# ==========================================================
# COMMAND LINE ARGUMENT
# ==========================================================




sampling_mode = "sparse"

print("=" * 60)
print(f"Sampling mode: {sampling_mode}")
print("=" * 60)
# ==========================================================
# LOAD NORMALIZED VOLUME
# ==========================================================

path = (
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/full/"
    "c002_B_subvol_006.h5"
)

z_size = 1000
y_size = 733
x_size = 1046
with h5py.File(path, "r") as f:

    H = f["H"][
        0:0+z_size,
        0:0+y_size,
        0:0+x_size
    ].astype(np.float32)

    E = f["E"][
        0:0+z_size,
        0:0+y_size,
        0:0+x_size
    ].astype(np.float32)


print("H shape:", H.shape)
print("H range:", H.min(), H.max())

print("E shape:", E.shape)
print("E range:", E.min(), E.max())

voxel_xy = 0.896 # µm
voxel_z  = 0.896     # µm



# ==========================================================
# FUNCTION: ANISOTROPIC SAMPLING
# ==========================================================

def apply_sampling(optical, voxel_z, voxel_xy, sampling_mode):

    truth_space = ShapeScaleSpace(
        shape=optical.shape,
        scale=(voxel_z, voxel_xy, voxel_xy)
    )

    optical_xr = xr.DataArray(
        optical[np.newaxis],
        dims=[Axis.C, Axis.Z, Axis.Y, Axis.X],
        coords={Axis.C: ["channel"]},
    )

    optical_xr.attrs["space"] = truth_space

    if sampling_mode == "none":

        print("No sparse sampling applied.")

        sampled = optical_xr

    elif sampling_mode == "sparse":

        print("Applying sparse Z sampling: downscale=(4, 1, 1)")

        space = DownscaledSpace(
            reference=truth_space,
            downscale=(4, 1, 1)
        )

        sampled = space.rescale(optical_xr)

    sampled = sampled / 4
    return sampled


# ==========================================================
# PROCESS ONE CHANNEL
# ==========================================================

def simulate_channel(name, gt):

    print("\n" + "=" * 60)
    print(f"SIMULATING CHANNEL: {name}")
    print("=" * 60)

    # ------------------------------------------------------
    # 2. Anisotropic sampling
    # ------------------------------------------------------

    sampled = apply_sampling(
        gt,
        voxel_z,
        voxel_xy,
        sampling_mode
    )
    sampled_np = sampled.squeeze().values
    print(f"{name} results:")
    print("  GT:       ", gt.shape, gt.min(), gt.max())
    print("  Sampled:  ", sampled.shape, sampled.min(), sampled.max())

    return {
        "gt": gt,
        "sampled": sampled_np,
    }
# ==========================================================
# RUN H AND E
# ==========================================================

results_H = simulate_channel(
    "H",
    H
)

results_E = simulate_channel(
    "E",
    E
)
# ==========================================================
# VISUALIZATION
# ==========================================================

stages_H = [
    ("H Ground Truth", results_H["gt"]),
    ("H Sampling", results_H["sampled"]),
]

stages_E = [
    ("E Ground Truth", results_E["gt"]),
    ("E Sampling", results_E["sampled"]),
]


fig, axes = plt.subplots(
    4,
    2,
    figsize=(10, 16)
)


for row, stages in enumerate([stages_H, stages_E]):

    for col, (title, vol) in enumerate(stages):

        z = vol.shape[0] // 2
        y = vol.shape[1] // 2

        # XY
        axes[row * 2, col].imshow(
            vol[z],
            cmap="gray"
        )

        axes[row * 2, col].set_title(title)
        axes[row * 2, col].axis("off")

        # XZ
        axes[row * 2 + 1, col].imshow(
            vol[:, y, :],
            cmap="gray",
            aspect="auto"
        )

        axes[row * 2 + 1, col].axis("off")


axes[0, 0].set_ylabel("H\nXY")
axes[1, 0].set_ylabel("H\nXZ")
axes[2, 0].set_ylabel("E\nXY")
axes[3, 0].set_ylabel("E\nXZ")

plt.tight_layout()
plt.show()
# ==========================================================
# SAVE RESULTS
# ==========================================================

output_path = (
    f"c002_B_subvol_006_simulation_results_downsampled_z.h5"
)


with h5py.File(output_path, "w") as f:

    # ------------------------------
    # H
    # ------------------------------


    f.create_dataset(
        "H",
        data=results_H["sampled"],
        compression="gzip",
        compression_opts=3
    )

    # ------------------------------
    # E
    # ------------------------------

    f.create_dataset(
        "E",
        data=results_E["sampled"],
        compression="gzip",
        compression_opts=3
    )

    # ------------------------------
    # Metadata
    # ------------------------------

    f.attrs["voxel_xy_um"] = voxel_xy
    f.attrs["voxel_z_um"] = voxel_z*4
    f.attrs["sampling_mode"] = sampling_mode
    f.attrs["description"] = (
        "Microsim depth-dependent degradation "
        "for H and E channels"
    )


print(f"\nSaved simulation results to: {output_path}")

