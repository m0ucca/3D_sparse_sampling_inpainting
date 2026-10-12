import h5py
import numpy as np
from pathlib import Path
import time

GT = Path("/media/rishabh/Extreme SSD/XU2024/test/full/M271_MoE_P620_normalized.h5")
FOLDER = Path("/media/rishabh/Extreme SSD/XU2024/test/reconstruction")

CHUNK_Z = 512
TILE_Y = 512
TILE_X = 512

# Genau der Z-Block, in dem der Fehler aufgetreten ist
Z_START = 1024
Z_END = 1536

HALO_Z = 2
HALO_Y = 6
HALO_X = 6


def test_file(path):
    print("\n" + "=" * 80)
    print(f"TESTING: {path.name}")
    print("=" * 80)

    with h5py.File(path, "r") as f:
        ds = f["image"]
        Z, Y, X = ds.shape

        z_read_start = max(0, Z_START - HALO_Z)
        z_read_end = min(Z, Z_END + HALO_Z)

        tile_count = 0
        t_total = time.perf_counter()

        for y_start in range(0, Y, TILE_Y):
            y_end = min(Y, y_start + TILE_Y)

            y_read_start = max(0, y_start - HALO_Y)
            y_read_end = min(Y, y_end + HALO_Y)

            for x_start in range(0, X, TILE_X):
                x_end = min(X, x_start + TILE_X)

                x_read_start = max(0, x_start - HALO_X)
                x_read_end = min(X, x_end + HALO_X)

                tile_count += 1

                try:
                    # Genau der Read aus deinem HFEN-Script
                    data = np.asarray(
                        ds[
                            z_read_start:z_read_end,
                            y_read_start:y_read_end,
                            x_read_start:x_read_end,
                        ],
                        dtype=np.float32,
                    )

                    del data

                except Exception as e:
                    print("\n" + "!" * 80)
                    print("❌ FAILED")
                    print("!" * 80)
                    print(f"File: {path.name}")
                    print(
                        f"Tile: {tile_count}"
                        f" / Y={y_start}:{y_end}"
                        f" / X={x_start}:{x_end}"
                    )
                    print(
                        f"Read: Z={z_read_start}:{z_read_end}, "
                        f"Y={y_read_start}:{y_read_end}, "
                        f"X={x_read_start}:{x_read_end}"
                    )
                    print(f"Error: {repr(e)}")
                    print("!" * 80)

                    return False

                if tile_count % 50 == 0:
                    print(f"  {tile_count} tiles OK...", flush=True)

        elapsed = time.perf_counter() - t_total

        print(f"✓ ALL {tile_count} tiles readable")
        print(f"  Time: {elapsed:.1f} s")

    return True


# ============================================================
# MAIN
# ============================================================

files = sorted(FOLDER.glob("*.h5"))

print("=" * 80)
print("HDF5 READ TEST")
print(f"Testing ONLY Z={Z_START}:{Z_END}")
print(f"Number of prediction files: {len(files)}")
print("=" * 80)

results = {}

for path in files:
    results[path.name] = test_file(path)

print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

for name, success in results.items():
    print(f"{'✓' if success else '❌'} {name}")