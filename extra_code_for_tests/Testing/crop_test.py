import h5py
import napari
import numpy as np


def normalize(img):
    """Skaliert ein 3D-Volumen auf 0-1"""
    img = img.astype("float32")
    min_val = img.min()
    max_val = img.max()
    return (img - min_val) / (max_val - min_val + 1e-8)


# Zielgrößen
size64 = (64, 64, 64)
size128 = (128, 128, 128)

with h5py.File("/home/rishabh/Downloads/c001_A/data-f0.h5", "r") as f:
    # Originalvolumenform abfragen
    z_max, y_max, x_max = f["/t00000/s00/0/cells"].shape

    # Zentrum plus Offset (falls du verschieben willst)
    z_center = z_max // 2
    y_center = y_max // 2
    x_center = x_max // 2

    # Funktion: direktes Slicen beim Laden
    def load_crop(dataset, size):
        sz, sy, sx = size
        z_start = z_center - sz // 2
        y_start = y_center - sy // 2
        x_start = x_center - sx // 2
        return dataset[
            z_start : z_start + sz, y_start : y_start + sy, x_start : x_start + sx
        ]

    # Crops direkt laden
    top3_64 = normalize(load_crop(f["/t00000/s00/0/cells"], size64))
    eosin_64 = normalize(load_crop(f["/t00000/s01/0/cells"], size64))

    top3_128 = normalize(load_crop(f["/t00000/s00/0/cells"], size128))
    eosin_128 = normalize(load_crop(f["/t00000/s01/0/cells"], size128))

# Napari anzeigen
viewer = napari.Viewer(ndisplay=3)
offset = (
    (size128[0] - size64[0]) // 2,
    (size128[1] - size64[1]) // 2,
    (size128[2] - size64[2]) // 2,
)


viewer.add_image(
    top3_64,
    name="Top3 64³",
    colormap="blue",
    opacity=0.3,
    rendering="iso",
    iso_threshold=0.2,
    translate=offset,
)
viewer.add_image(
    eosin_64,
    name="Eosin 64³",
    colormap="pink",
    opacity=0.3,
    rendering="iso",
    iso_threshold=0.2,
    translate=offset,
)
viewer.add_image(
    top3_128,
    name="Top3 128³",
    colormap="blue",
    opacity=0.3,
    rendering="iso",
    iso_threshold=0.2,
)
viewer.add_image(
    eosin_128,
    name="Eosin 128³",
    colormap="pink",
    opacity=0.3,
    rendering="iso",
    iso_threshold=0.2,
)

napari.run()
