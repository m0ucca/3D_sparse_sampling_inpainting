import h5py
import napari

# =========================
# PATH
# =========================
path = "/media/rishabh/SSD_1/Data_Pathology_3D/PKG - PCa_Bx_3Dpathology/c048_A/data-f0.h5"



# =========================
# OPEN H5 (NO FULL LOAD)
# =========================
f = h5py.File(path, "r")

vol_h = f["/t00000/s00/0/cells"]  # (Z, Y, X)
vol_e = f["/t00000/s01/0/cells"]  # (Z, Y, X)

print("Shape H:", vol_h.shape)
print("Shape E:", vol_e.shape)

# =========================
# SELECT INITIAL SLICE
# =========================
z0 = vol_h.shape[0] // 2

h_slice = vol_h[z0, :, :]
e_slice = vol_e[z0, :, :]

print("Initial slice:", h_slice.shape)

# =========================
# NAPARI VIEWER
# =========================
viewer = napari.Viewer(ndisplay=2)

# Lazy full volume (NO [:] so no RAM explosion)
viewer.add_image(vol_h, name="H", colormap="gray")
viewer.add_image(vol_e, name="E", colormap="magenta")

# Optional: show initial slice as separate layer
viewer.add_image(h_slice, name=f"H slice z={z0}", colormap="gray", opacity=0.6)
viewer.add_image(e_slice, name=f"E slice z={z0}", colormap="magenta", opacity=0.6)

napari.run()

# =========================
# CLEANUP
# =========================
f.close()