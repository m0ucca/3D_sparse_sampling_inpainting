import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage.measure import marching_cubes, mesh_surface_area


# =========================================================
# CONFIGURATION
# =========================================================

OUTPUT_DIR = Path(
    "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results"
)

MASKS_DIR = OUTPUT_DIR / "masks_zblock100_border-all"

SOURCES = [
    "ground_truth",
    "local",
    "global",
    "bspline",
]

# EXACTLY as in the original script.
SPACING = (0.896, 0.896, 0.896)  # Z, Y, X


# =========================================================
# SAME CALCULATION AS ORIGINAL
# =========================================================

def mask_surface_area(binary, spacing):
    """
    Same implementation as in the original script.
    """

    if not binary.any():
        return 0.0

    padded = np.pad(
        binary,
        1,
        mode="constant"
    ).astype(np.float32)

    structure = np.ones((3,) * padded.ndim)

    padded = ndimage.binary_fill_holes(
        padded,
        structure
    )

    try:
        verts, faces, _, _ = marching_cubes(
            padded,
            level=0.5,
            spacing=spacing
        )
    except (ValueError, RuntimeError):
        return float("nan")

    return float(
        mesh_surface_area(verts, faces)
    )


def nucleus_level_stats(mask, spacing):
    """
    Same implementation as in the original script.
    """

    voxel_volume = float(
        np.prod(spacing)
    )

    slices = ndimage.find_objects(
        mask.astype(
            np.int32,
            copy=False
        )
    )

    rows = []

    for label, slc in enumerate(
        slices,
        start=1
    ):

        if slc is None:
            continue

        nucleus = mask[slc] == label

        n_voxels = int(
            nucleus.sum()
        )

        if n_voxels == 0:
            continue

        rows.append(
            {
                "label": label,
                "volume_voxels": n_voxels,
                "volume": (
                    n_voxels
                    * voxel_volume
                ),
                "surface_area": mask_surface_area(
                    nucleus,
                    spacing
                ),
            }
        )

    return rows


# =========================================================
# PROCESS ONE VOLUME
# =========================================================

def process_volume(volume_id):

    volume_dir = (
        MASKS_DIR / volume_id
    )

    if not volume_dir.exists():
        raise FileNotFoundError(
            f"Missing volume directory: {volume_dir}"
        )

    rows = []

    for source in SOURCES:

        mask_path = (
            volume_dir
            / f"{volume_id}_{source}.tif"
        )

        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing mask: {mask_path}"
            )

        print(
            f"    {source}: loading...",
            flush=True
        )

        mask = tifffile.imread(
            mask_path
        )

        nuclei = nucleus_level_stats(
            mask,
            SPACING
        )

        for r in nuclei:
            rows.append(
                {
                    "volume_id": volume_id,
                    "method": source,
                    **r,
                }
            )

        print(
            f"    {source}: "
            f"{len(nuclei):,} nuclei measured",
            flush=True
        )

        del mask
        gc.collect()

    return rows


# =========================================================
# VOLUME-LEVEL SUMMARY
# =========================================================

def create_volume_summary(df_vol):

    vol_cols = [
        c
        for c in df_vol.columns
        if c not in (
            "volume_id",
            "method",
        )
    ]

    summary_vol = (
        df_vol
        .groupby("method")[vol_cols]
        .agg(
            [
                "mean",
                "std",
            ]
        )
    )

    summary_vol = summary_vol.reindex(
        [
            s
            for s in SOURCES
            if s in summary_vol.index
        ]
    )

    path = (
        OUTPUT_DIR
        / "summary_volume_level.csv"
    )

    summary_vol.to_csv(path)

    return path


# =========================================================
# NUCLEUS-LEVEL SUMMARY
# =========================================================

def create_nucleus_summary(df_nuc):

    nuc_cols = [
        "volume",
        "surface_area",
    ]

    summary_nuc = (
        df_nuc
        .groupby("method")[nuc_cols]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
            ]
        )
    )

    summary_nuc = summary_nuc.reindex(
        [
            s
            for s in SOURCES
            if s in summary_nuc.index
        ]
    )

    path = (
        OUTPUT_DIR
        / "summary_nucleus_level.csv"
    )

    summary_nuc.to_csv(path)

    return path


# =========================================================
# SUMMARY JSON
# =========================================================

def create_summary_json(
    df_vol,
    df_nuc
):

    summary = {
        "volume_level": {},
        "nucleus_level": {},
    }

    # -----------------------------------------------------
    # Volume level
    # -----------------------------------------------------

    vol_cols = [
        c
        for c in df_vol.columns
        if c not in (
            "volume_id",
            "method",
        )
    ]

    for method in SOURCES:

        sub = df_vol[
            df_vol["method"] == method
        ]

        if len(sub) == 0:
            continue

        summary[
            "volume_level"
        ][method] = {
            "n_volumes": int(
                len(sub)
            )
        }

        for c in vol_cols:

            summary[
                "volume_level"
            ][method][
                f"{c}_mean"
            ] = float(
                sub[c].mean()
            )

            summary[
                "volume_level"
            ][method][
                f"{c}_std"
            ] = float(
                sub[c].std()
            )

    # -----------------------------------------------------
    # Nucleus level
    # -----------------------------------------------------

    nuc_cols = [
        "volume",
        "surface_area",
    ]

    for method in SOURCES:

        sub = df_nuc[
            df_nuc["method"] == method
        ]

        if len(sub) == 0:
            continue

        summary[
            "nucleus_level"
        ][method] = {
            "n_nuclei_pooled": int(
                len(sub)
            )
        }

        for c in nuc_cols:

            summary[
                "nucleus_level"
            ][method][
                f"{c}_mean"
            ] = float(
                sub[c].mean()
            )

            summary[
                "nucleus_level"
            ][method][
                f"{c}_median"
            ] = float(
                sub[c].median()
            )

            summary[
                "nucleus_level"
            ][method][
                f"{c}_std"
            ] = float(
                sub[c].std()
            )

    path = (
        OUTPUT_DIR
        / "summary_segmentation.json"
    )

    with open(path, "w") as f:
        json.dump(
            summary,
            f,
            indent=4
        )

    return path


# =========================================================
# MAIN
# =========================================================

def main():

    print("=" * 72)
    print(
        "RECOVER NUCLEUS-LEVEL RESULTS "
        "FROM EXISTING CELLPOSE MASKS"
    )
    print("=" * 72)

    print(
        f"Output: {OUTPUT_DIR}"
    )

    print(
        f"Masks:  {MASKS_DIR}"
    )

    print(
        f"Spacing: {SPACING}"
    )

    # =====================================================
    # 1. EXISTING VOLUME-LEVEL CSV
    # =====================================================

    volume_csv = (
        OUTPUT_DIR
        / "results_volume_level.csv"
    )

    if not volume_csv.exists():
        raise FileNotFoundError(
            f"Existing volume-level CSV not found:\n"
            f"{volume_csv}"
        )

    print(
        "\n[1/5] Loading existing "
        "volume-level CSV..."
    )

    df_vol = pd.read_csv(
        volume_csv
    )

    print(
        f"      Found {len(df_vol)} "
        f"volume-level rows."
    )

    # Save the existing CSV as Parquet.
    volume_parquet = (
        OUTPUT_DIR
        / "results_volume_level.parquet"
    )

    df_vol.to_parquet(
        volume_parquet,
        index=False
    )

    print(
        f"      Saved: "
        f"{volume_parquet.name}"
    )

    # =====================================================
    # 2. FIND VOLUMES
    # =====================================================

    print(
        "\n[2/5] Finding Cellpose masks..."
    )

    volume_dirs = sorted(
        p
        for p in MASKS_DIR.iterdir()
        if p.is_dir()
    )

    print(
        f"      Found {len(volume_dirs)} "
        f"volume directories."
    )

    if len(volume_dirs) == 0:
        raise RuntimeError(
            "No volume directories found."
        )

    # =====================================================
    # 3. RECALCULATE NUCLEUS LEVEL
    # =====================================================

    print(
        "\n[3/5] Recalculating "
        "nucleus-level measurements..."
    )

    nucleus_rows_all = []

    for i, volume_dir in enumerate(
        volume_dirs,
        start=1
    ):

        volume_id = volume_dir.name

        print(
            f"\n  [{i}/{len(volume_dirs)}] "
            f"{volume_id}",
            flush=True
        )

        rows = process_volume(
            volume_id
        )

        nucleus_rows_all.extend(
            rows
        )

        print(
            f"    Accumulated nuclei: "
            f"{len(nucleus_rows_all):,}",
            flush=True
        )

    # =====================================================
    # 4. SAVE NUCLEUS LEVEL
    # =====================================================

    print(
        "\n[4/5] Saving nucleus-level results..."
    )

    df_nuc = pd.DataFrame(
        nucleus_rows_all
    )

    method_type = pd.CategoricalDtype(
        categories=SOURCES,
        ordered=True
    )

    df_nuc["method"] = (
        df_nuc["method"]
        .astype(method_type)
    )

    df_nuc = (
        df_nuc
        .sort_values(
            [
                "volume_id",
                "method",
                "label",
            ]
        )
        .reset_index(drop=True)
    )

    df_nuc["method"] = (
        df_nuc["method"]
        .astype(str)
    )

    nucleus_csv = (
        OUTPUT_DIR
        / "results_nucleus_level.csv"
    )

    nucleus_parquet = (
        OUTPUT_DIR
        / "results_nucleus_level.parquet"
    )

    df_nuc.to_csv(
        nucleus_csv,
        index=False
    )

    df_nuc.to_parquet(
        nucleus_parquet,
        index=False
    )

    print(
        f"      Saved: "
        f"{nucleus_csv.name}"
    )

    print(
        f"      Saved: "
        f"{nucleus_parquet.name}"
    )

    # =====================================================
    # 5. SUMMARIES
    # =====================================================

    print(
        "\n[5/5] Creating summaries..."
    )

    summary_vol_path = (
        create_volume_summary(
            df_vol
        )
    )

    summary_nuc_path = (
        create_nucleus_summary(
            df_nuc
        )
    )

    summary_json_path = (
        create_summary_json(
            df_vol,
            df_nuc
        )
    )

    print(
        f"      Saved: "
        f"{summary_vol_path.name}"
    )

    print(
        f"      Saved: "
        f"{summary_nuc_path.name}"
    )

    print(
        f"      Saved: "
        f"{summary_json_path.name}"
    )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    print("\n")
    print("=" * 72)
    print("RECOVERY COMPLETE")
    print("=" * 72)

    print(
        f"\nVolumes: "
        f"{df_vol['volume_id'].nunique()}"
    )

    print(
        f"Volume-level rows: "
        f"{len(df_vol):,}"
    )

    print(
        f"Total nucleus-level rows: "
        f"{len(df_nuc):,}"
    )

    print(
        "\nNuclei per method:"
    )

    counts = (
        df_nuc
        .groupby("method")
        .size()
        .reindex(SOURCES)
    )

    print(
        counts.to_string()
    )

    print(
        "\nMedian nucleus measurements:"
    )

    medians = (
        df_nuc
        .groupby("method")[
            [
                "volume",
                "surface_area",
            ]
        ]
        .median()
        .reindex(SOURCES)
    )

    print(
        medians.to_string(
            float_format="%.4f"
        )
    )

    print(
        "\nFiles now available:"
    )

    files = [
        volume_csv,
        volume_parquet,
        nucleus_csv,
        nucleus_parquet,
        OUTPUT_DIR / "summary_volume_level.csv",
        OUTPUT_DIR / "summary_nucleus_level.csv",
        OUTPUT_DIR / "summary_segmentation.json",
    ]

    for path in files:

        if path.exists():
            size_mb = (
                path.stat().st_size
                / (1024 ** 2)
            )

            print(
                f"  ✓ {path.name:<38} "
                f"{size_mb:.2f} MB"
            )
        else:
            print(
                f"  ✗ {path.name:<38} "
                f"MISSING"
            )

    print("\nDone.")


if __name__ == "__main__":
    main()