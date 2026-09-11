import h5py
import matplotlib.pyplot as plt
import napari
import nibabel as nib
import numpy as np
import tifffile as tiff

"""
img = tiff.imread("/home/rishabh/Downloads/c001_A/c001_A_syntheticCK8.tif")

viewer = napari.Viewer()
viewer.add_image(img, name="CK8")
napari.run()
"""


def normalize(img):
    """Skaliert ein 3D-Volumen auf 0-1"""
    img = img.astype("float32")  # sicherstellen, dass wir floats haben
    min_val = img.min()
    max_val = img.max()
    return (img - min_val) / (
        max_val - min_val + 1e-8
    )  # +1e-8 um Division durch 0 zu vermeiden


f = h5py.File("/home/rishabh/Downloads/c001_A/data-f0.h5", "r")


with h5py.File("/home/rishabh/Downloads/c001_A/data-f0.h5", "r") as f:
    top3 = f["/t00000/s00/0/cells"][:]
    eosin = f["/t00000/s01/0/cells"][:]

# Croppen wie bisher
z_crop = 1000
z_center = top3.shape[0] // 2
# z_start = z_center - z_crop // 2
z_start = 0
# z_end = z_center + z_crop // 2
z_end = z_crop

top3_cropped = top3[z_start:z_end, :, :]
eosin_cropped = eosin[z_start:z_end, :, :]


# Normalisieren
top3_norm = normalize(top3_cropped)
eosin_norm = normalize(eosin_cropped)

print("Top3 min/max:", top3_norm.min(), top3_norm.max())
print("Eosin min/max:", eosin_norm.min(), eosin_norm.max())

step = 1
top3_sparse = top3_norm.copy()
eosin_sparse = eosin_norm.copy()

# Alle Z-Slices auf 0 setzen, außer jede 'step'-te Slice
mask = np.arange(top3_sparse.shape[0]) % step != 0
top3_sparse[mask, :, :] = 0
eosin_sparse[mask, :, :] = 0

print(top3_cropped.shape)
viewer = napari.Viewer(ndisplay=3)
viewer.add_image(
    top3_sparse,
    name="H (Nuclei)",
    colormap="blue",
    opacity=0.3,
    rendering="iso",
    iso_threshold=0.2,
)
viewer.add_image(
    eosin_sparse,
    name="E (Cytoplasm)",
    colormap="pink",
    opacity=0.3,
    rendering="iso",
    iso_threshold=0.2,
)

napari.run()
