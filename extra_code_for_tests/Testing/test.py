"""
import os
import h5py
from cloudvolume import CloudVolume

# ============================================================
# Settings
# ============================================================

# Output directory
output_dir = "/media/rishabh/SSD_1/XU2024"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "M243_MoE_6mos_5xFAD.h5"
)

# Number of Z slices downloaded per iteration
download_chunk_z = 128
# ============================================================
# Open remote CloudVolume dataset
# ============================================================

vol = CloudVolume(
    "precomputed://https://bossdb-open-data.s3.amazonaws.com/xu2024/M243_MoE_6mos_5xFAD/myelin",
    progress=True
)

# CloudVolume uses (X, Y, Z, C)
shape = vol.shape
dtype = vol.dtype

X, Y, Z, C = shape

print("CloudVolume shape (X, Y, Z, C):", shape)
print("Data type:", dtype)

# ============================================================
# Create output HDF5 file
# Stored in (Z, Y, X) order for Napari and PyTorch
# ============================================================

with h5py.File(output_file, "w") as f:

    dataset = f.create_dataset(
        "image",
        shape=(Z, Y, X),
        dtype=dtype,
        chunks=(128, 128, 128),
        compression="gzip",
        compression_opts=3
    )

    # ========================================================
    # Download and write the volume block-by-block
    # ========================================================

    for z_start in range(0, Z, download_chunk_z):

        z_end = min(z_start + download_chunk_z, Z)

        print(f"Downloading slices {z_start} - {z_end}")

        # CloudVolume returns (X, Y, Z, C)
        block = vol[:, :, z_start:z_end, :]

        # Remove the singleton channel dimension
        block = block[..., 0]  # (X, Y, Z)

        # Convert to (Z, Y, X)
        block = block.transpose(2, 1, 0)

        # Write directly into the HDF5 dataset
        dataset[z_start:z_end, :, :] = block

        # Flush data to disk
        f.flush()

print("\n========================================")
print("Download finished successfully.")
print("Saved to:")
print(output_file)
print("========================================")
"""

import h5py
import napari

with h5py.File(
    "/media/rishabh/SSD_1/XU2024/train/full/M243_MoE_6mos_5xFAD.h5", "r"
) as f:
    dset = f["image"]
    print(dset.dtype)
    print("loading")
    z_size = dset.shape[0]
    z_mid = z_size // 2
    data = dset[z_mid - 32 : z_mid + 32]

    print(data.shape)
    print(data.min(), data.max())

viewer = napari.Viewer()
viewer.add_image(data, name="xu2024", scale=(5.0, 1.1152, 1.152))
napari.run()
