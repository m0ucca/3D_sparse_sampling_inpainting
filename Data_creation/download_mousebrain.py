from cloudvolume import CloudVolume
import numpy as np
import h5py



url = "s3://bossdb-open-data/xu2024/M271_MoE_P620/lsfm"

vol = CloudVolume(
    url,
    mip=0,
    bounded=False,
    progress=True,
    fill_missing=False,
    use_https=True,
    secrets=None
)

print(vol.shape)
print(vol.dtype)

print("Volume shape (x,y,z):", vol.shape)


# mittlere z-Schicht
z_mid = vol.shape[2] // 2

print("Downloading z =", z_mid)


# nur eine Ebene laden
slice_xy = vol[:, :, z_mid]


# Channel entfernen falls vorhanden
slice_xy = np.squeeze(slice_xy)

print(slice_xy.shape)
print(slice_xy.dtype)


# speichern
with h5py.File("M271_lsfm_middle_slice.h5", "w") as f:
    f.create_dataset(
        "image",
        data=slice_xy,
        compression="gzip"
    )