import h5py
import numpy as np
import napari


# gleiche Z-Slice wie der mittlere Slice
z = 834


# =====================================================
# Load raw slice
# =====================================================

with h5py.File("M271_lsfm_middle_slice.h5", "r") as f:
    raw = f["image"][:]


# CloudVolume hat (x,y), H5 Volume hat (y,x)
raw = raw.T.astype(np.float32)


# =====================================================
# Load real normalized slice
# =====================================================

with h5py.File(
    "/media/rishabh/SSD_1/XU2024/test/full/M271_MoE_P620_normalized.h5",
    "r"
) as f:
    normalized = f["image"][z].astype(np.float32)


# =====================================================
# Simulate normalization
# =====================================================

min_val = 0.0
max_val = 1589.0

sim = raw.copy()

np.clip(
    sim,
    min_val,
    max_val,
    out=sim
)

sim -= min_val
sim /= (max_val - min_val + 1e-8)


# =====================================================
# Compare
# =====================================================

print("Shapes:")
print("simulation:", sim.shape)
print("saved normalized:", normalized.shape)


print("\nStatistics:")
print("simulation:")
print(
    "min", sim.min(),
    "max", sim.max(),
    "mean", sim.mean()
)

print("saved normalized:")
print(
    "min", normalized.min(),
    "max", normalized.max(),
    "mean", normalized.mean()
)


print(
    "\nMean absolute difference:",
    np.abs(sim - normalized).mean()
)


# =====================================================
# Napari
# =====================================================

viewer = napari.Viewer()

viewer.add_image(
    sim,
    name="simulated normalization",
    contrast_limits=[0,1]
)

viewer.add_image(
    normalized,
    name="saved normalized H5",
    contrast_limits=[0,1]
)


napari.run()