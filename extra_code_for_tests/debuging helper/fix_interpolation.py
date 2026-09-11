#!/usr/bin/env python3
import os
from multiprocessing import Pool, cpu_count

import h5py
import numpy as np
from tqdm import tqdm

# ====================
# YOUR FILE LIST
# ====================
FILES = [
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_013_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c004_A_subvol_002_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_015_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_017_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_018_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c004_A_subvol_003_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c004_A_subvol_004_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c004_A_subvol_006_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_017_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_018_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_013_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_001_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_020_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_011_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_013_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_004_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_005_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_003_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_006_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_002_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_007_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_003_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_008_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_009_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_005_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_007_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_010_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_006_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_013_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_012_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_004_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_011_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_009_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_008_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_015_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_014_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_010_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_012_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_011_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c035_F_subvol_014_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c004_A_subvol_001_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_009_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_004_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_005_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_011_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_006_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_007_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_008_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_001_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_007_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_003_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_008_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_010_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_002_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_010_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_009_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_005_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_006_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_003_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_002_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_004_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_016_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_001_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_018_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_021_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_017_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_015_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c026_B_subvol_002_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_019_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_015_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_014_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_016_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_012_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c050_B_subvol_014_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c002_B_subvol_012_sparse5_interpolated.h5",
    "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes/test/interpolated/c004_A_subvol_005_sparse5_interpolated.h5",
]

# ====================
# CONFIG
# ====================
INPUT_BASE = "/media/rishabh/SSD_1/Data_Pathology_3D/subvolumes"


# ====================
# INTERPOLATION
# ====================
def interpolate_volume(vol):
    out = np.zeros_like(vol, dtype=np.float16)

    non_zero = np.where(vol.any(axis=(1, 2)))[0]
    if len(non_zero) == 0:
        return out

    for i in range(len(non_zero) - 1):
        z0, z1 = non_zero[i], non_zero[i + 1]

        v0 = vol[z0].astype(np.float32)
        v1 = vol[z1].astype(np.float32)

        n = z1 - z0
        alpha = np.linspace(0, 1, n + 1).reshape(-1, 1, 1)

        out[z0 : z1 + 1] = ((1 - alpha) * v0 + alpha * v1).astype(np.float16)

    return out


# ====================
# WORKER
# ====================
def process_file(h5_path):
    try:
        filename = os.path.basename(h5_path)

        # input is derived from path
        input_path = h5_path.replace("_interpolated.h5", ".h5")
        input_path = input_path.replace("/interpolated/", "/sparse/")

        # OUTPUT = SAME NAME (overwrite behavior stays identical)
        out_path = h5_path

        if not os.path.exists(input_path):
            return f"[MISSING] {input_path}"

        with h5py.File(input_path, "r") as f:
            vol_h = f["H"][()]
            vol_e = f["E"][()]

        h_interp = interpolate_volume(vol_h)
        e_interp = interpolate_volume(vol_e)

        with h5py.File(out_path, "w") as f:
            f.create_dataset("H", data=h_interp, compression="gzip", compression_opts=3)
            f.create_dataset("E", data=e_interp, compression="gzip", compression_opts=3)

        return f"[OK] {filename}"

    except Exception as e:
        return f"[ERROR] {h5_path} -> {e}"


# ====================
# MAIN (MULTIPROCESSING)
# ====================
def main():
    workers = max(1, 12)

    with Pool(workers) as pool:
        for result in tqdm(pool.imap_unordered(process_file, FILES), total=len(FILES)):
            print(result)


if __name__ == "__main__":
    main()
