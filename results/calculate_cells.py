"""
Volume-level structural validation against ground truth.

This script compares the structural measurements obtained from the ground-truth
volumes with the corresponding measurements obtained from the local Dense U-Net,
the Dense U-Net + Global model, and cubic B-spline interpolation.

One row in the output CSV corresponds to:

    one volume × one reconstruction method × one structural feature

For each comparison, the file contains:

    - ground-truth value
    - reconstruction value
    - absolute difference
    - Bland-Altman mean
    - Bland-Altman difference
    - signed relative error
    - absolute relative error
    - MARE
    - ICC(2,1)
    - ICC confidence interval
    - Bland-Altman bias
    - Bland-Altman 95% limits of agreement

The output is therefore a single master table containing all information
required for later statistical analysis and plotting.

---------------------------------------------------------------------------
WHY THESE METRICS?
---------------------------------------------------------------------------

Structural validation
---------------------

PSNR, SSIM and HFEN quantify voxel-level image similarity. They do not directly
test whether reconstructed anatomical structures are preserved.

The present analysis therefore evaluates structural descriptors derived from
the same fixed 3D Cellpose segmentation pipeline applied to both the dense
ground truth and the reconstructed volumes.

The analysis uses:

    1. Nucleus count
    2. Total nucleus volume
    3. Total nucleus surface area
    4. Median nucleus volume
    5. Median nucleus surface area


Bland-Altman analysis
---------------------

Bland-Altman analysis is used to evaluate AGREEMENT rather than correlation.

For every paired volume:

    BA mean       = (ground truth + reconstruction) / 2

    BA difference = reconstruction - ground truth

The mean difference across all volumes is the bias.

The 95% limits of agreement are:

    bias +/- 1.96 * SD(differences)

This is useful because a reconstruction can correlate strongly with the
ground truth while still systematically overestimating or underestimating
the structural measurement.

The master CSV stores the BA mean and BA difference for every volume.
Therefore, Bland-Altman plots can be generated later directly from this file
without rerunning the analysis.


ICC(2,1)
--------

ICC is used to quantify agreement across the paired measurements of the same
test volumes.

ICC is preferable to Pearson correlation here because correlation only
measures whether two variables change together. It does not determine whether
their numerical values actually agree.

ICC(2,1) is selected because the analysis concerns:

    - two measurement conditions (ground truth and reconstruction),
    - the same experimental units (volumes),
    - absolute agreement rather than merely consistency,
    - and a single measurement for each volume-method combination.

Thus, ICC(2,1) corresponds to a two-way random-effects model with single
measurements and absolute agreement.

ICC is calculated separately for:

    ground truth vs local
    ground truth vs global
    ground truth vs B-spline


Median Absolute Relative Error
-------------------------------

For each volume:

    relative error =
        (reconstruction - ground truth) / ground truth

The absolute relative error is:

    abs(reconstruction - ground truth) / abs(ground truth)

The median across volumes is reported as the Median Absolute Relative Error
(MARE).

The median is used because it is less sensitive to unusually large deviations
in individual volumes than the mean.

The MARE is expressed as a percentage.


Total surface area
------------------

The main surface-area feature is:

    total_surface_area

which is the sum of the surface areas of the individual segmented nuclei.

This is preferred over:

    foreground_surface_area

which represents the surface area of the UNION of all foreground nuclei.

The union surface does not include surfaces between touching/overlapping
objects. It therefore measures a different geometric quantity.

Because the purpose here is to evaluate preservation of individual nuclear
morphology, total_surface_area is the more directly relevant quantity.


Volume-level rather than nucleus-level comparison
--------------------------------------------------

Individual nuclei are not explicitly matched between ground truth and
reconstructed volumes.

For example, label 17 in one segmentation cannot automatically be assumed to
represent the same biological nucleus as label 17 in another segmentation.

Therefore, the paired statistical analysis is performed on volume-level
structural descriptors rather than attempting an unsupported nucleus-to-nucleus
matching.

---------------------------------------------------------------------------
INPUT
---------------------------------------------------------------------------

Default input:

    /home/rishabh/Desktop/3D_sparse_sampling_inpainting/results/
    results_volume_level.csv

This is the file produced by the segmentation pipeline.


OUTPUT
------

A single master CSV:

    structural_validation_all_volumes.csv

Each row represents:

    volume × reconstruction method × structural feature

For 18 volumes, 3 reconstruction methods and 5 features:

    18 × 3 × 5 = 270 rows

The file contains all values required for later Bland-Altman plots,
relative-error plots, scatter plots, and statistical summaries.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg


# ============================================================================
# CONFIGURATION
# ============================================================================

INPUT_CSV = Path(
    "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results/"
    "results_volume_level.csv"
)

OUTPUT_CSV = INPUT_CSV.parent / "structural_validation_all_volumes.csv"

GROUND_TRUTH = "ground_truth"

METHODS = [
    "local",
    "global",
    "bspline",
]


# ============================================================================
# STRUCTURAL FEATURES
# ============================================================================

FEATURES = {
    "nucleus_count": {
        "column": "n_nuclei",
        "label": "Nucleus count",
    },

    "total_nucleus_volume": {
        "column": "total_volume",
        "label": "Total nucleus volume",
    },

    "total_surface_area": {
        "column": "total_surface_area",
        "label": "Total nucleus surface area",
    },

    "median_nucleus_volume": {
        "column": "median_nucleus_volume",
        "label": "Median nucleus volume",
    },

    "median_nucleus_surface_area": {
        "column": "median_nucleus_surface_area",
        "label": "Median nucleus surface area",
    },
}


# ============================================================================
# ICC(2,1)
# ============================================================================

def calculate_icc_2_1(
    volume_ids,
    ground_truth,
    reconstruction,
):
    """
    Calculate ICC(2,1) for one structural feature.

    ICC(2,1) is a two-way random-effects model with:

        - single measurements
        - absolute agreement

    Absolute agreement is important here because the purpose is to determine
    whether the reconstructed structural measurements numerically agree with
    the ground truth.

    A model that systematically overestimates all measurements should therefore
    not be considered equivalent merely because it preserves the ordering of
    volumes.

    The function returns the ICC estimate and its 95% confidence interval.
    """

    volume_ids = np.asarray(volume_ids)
    ground_truth = np.asarray(ground_truth, dtype=float)
    reconstruction = np.asarray(reconstruction, dtype=float)

    valid = (
        np.isfinite(ground_truth)
        & np.isfinite(reconstruction)
    )

    volume_ids = volume_ids[valid]
    ground_truth = ground_truth[valid]
    reconstruction = reconstruction[valid]

    long_df = pd.DataFrame({
        "volume_id": np.concatenate([
            volume_ids,
            volume_ids,
        ]),

        "method": (
            ["ground_truth"] * len(volume_ids)
            + ["reconstruction"] * len(volume_ids)
        ),

        "value": np.concatenate([
            ground_truth,
            reconstruction,
        ]),
    })

    icc_table = pg.intraclass_corr(
        data=long_df,
        targets="volume_id",
        raters="method",
        ratings="value",
    )

    # In Pingouin:
    #
    # ICC2 = ICC(2,1)
    #
    # It represents the two-way random-effects model with absolute agreement
    # for a single measurement.
    row = icc_table[
        icc_table["Type"].astype(str).str.strip() == "ICC(A,1)"
    ]

    if len(row) != 1:
        raise RuntimeError(
            f"Could not uniquely identify ICC(A,1). "
            f"Available ICC types: "
            f"{icc_table['Type'].astype(str).tolist()}"
         f"Available types: {icc_table['Type'].tolist()}"
            )

    row = row.iloc[0]
    print("Raw ICC CI95:", repr(row["CI95"]))
    ci_lower = float(row["CI95"][0])
    ci_upper = float(row["CI95"][1])

    return (
        float(row["ICC"]),
        ci_lower,
        ci_upper,
    )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 80)
    print("STRUCTURAL VALIDATION")
    print("=" * 80)

    print(f"\nInput:")
    print(INPUT_CSV)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"\nInput file does not exist:\n{INPUT_CSV}"
        )

    # ------------------------------------------------------------------------
    # Load the volume-level segmentation results
    # ------------------------------------------------------------------------

    df = pd.read_csv(INPUT_CSV)

    df["method"] = df["method"].astype(str)

    print(
        f"\nLoaded {len(df)} rows."
    )

    print(
        "\nRows per method:"
    )

    print(
        df["method"].value_counts()
    )

    # ------------------------------------------------------------------------
    # Check required columns
    # ------------------------------------------------------------------------

    required_columns = {
        "volume_id",
        "method",
    }

    required_columns.update(
        feature["column"]
        for feature in FEATURES.values()
    )

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(sorted(missing))
        )

    # ------------------------------------------------------------------------
    # Extract ground truth
    # ------------------------------------------------------------------------

    gt_df = df[
        df["method"] == GROUND_TRUTH
    ].copy()

    if gt_df.empty:
        raise ValueError(
            "No ground-truth rows were found."
        )

    # We require exactly one GT measurement per volume.
    if gt_df["volume_id"].duplicated().any():
        raise ValueError(
            "More than one ground-truth row exists for at least one volume."
        )

    # ------------------------------------------------------------------------
    # Master result list
    # ------------------------------------------------------------------------

    output_rows = []

    # =========================================================================
    # LOOP OVER METHODS
    # =========================================================================

    for method in METHODS:

        print("\n" + "=" * 80)
        print(f"METHOD: {method}")
        print("=" * 80)

        method_df = df[
            df["method"] == method
        ].copy()

        if method_df.empty:
            print(
                f"WARNING: no rows found for {method}. Skipping."
            )
            continue

        if method_df["volume_id"].duplicated().any():
            raise ValueError(
                f"More than one '{method}' row exists for at least one volume."
            )

        # =====================================================================
        # LOOP OVER FEATURES
        # =====================================================================

        for feature_name, feature_info in FEATURES.items():

            column = feature_info["column"]
            feature_label = feature_info["label"]

            # -----------------------------------------------------------------
            # Match the reconstruction and ground truth by volume ID.
            #
            # This is a paired comparison: the exact same anatomical volume is
            # evaluated with the reconstruction method and with the dense
            # ground truth.
            # -----------------------------------------------------------------

            merged = gt_df[
                ["volume_id", column]
            ].merge(
                method_df[
                    ["volume_id", column]
                ],
                on="volume_id",
                suffixes=(
                    "_gt",
                    "_reconstruction",
                ),
                how="inner",
            )

            merged = merged.dropna(
                subset=[
                    f"{column}_gt",
                    f"{column}_reconstruction",
                ]
            )

            if len(merged) < 3:
                raise ValueError(
                    f"Too few paired volumes for "
                    f"{method} / {feature_name}."
                )

            volume_ids = merged[
                "volume_id"
            ].to_numpy()

            gt = merged[
                f"{column}_gt"
            ].to_numpy(
                dtype=float
            )

            reconstruction = merged[
                f"{column}_reconstruction"
            ].to_numpy(
                dtype=float
            )

            # -----------------------------------------------------------------
            # Per-volume difference
            # -----------------------------------------------------------------

            difference = (
                reconstruction - gt
            )

            absolute_difference = np.abs(
                difference
            )

            # -----------------------------------------------------------------
            # Bland-Altman x-axis
            #
            # For every paired volume:
            #
            #     BA mean = (GT + reconstruction) / 2
            #
            # The y-axis is:
            #
            #     BA difference = reconstruction - GT
            #
            # We store BOTH values in the master CSV so that Bland-Altman
            # plots can be generated later without rerunning this script.
            # -----------------------------------------------------------------

            ba_mean = (
                reconstruction + gt
            ) / 2.0

            ba_difference = (
                reconstruction - gt
            )

            # -----------------------------------------------------------------
            # Relative errors
            # -----------------------------------------------------------------

            valid_relative = (
                np.isfinite(gt)
                & (gt != 0)
            )

            signed_relative_error = np.full(
                len(gt),
                np.nan,
                dtype=float,
            )

            absolute_relative_error = np.full(
                len(gt),
                np.nan,
                dtype=float,
            )

            signed_relative_error[valid_relative] = (
                reconstruction[valid_relative]
                - gt[valid_relative]
            ) / gt[valid_relative]

            absolute_relative_error[valid_relative] = (
                np.abs(
                    reconstruction[valid_relative]
                    - gt[valid_relative]
                )
                / np.abs(gt[valid_relative])
            )

            # -----------------------------------------------------------------
            # Median Absolute Relative Error
            #
            # This is a GLOBAL statistic for this particular
            # method × feature combination.
            #
            # It is repeated in each row below so that the resulting master
            # CSV is self-contained and can be filtered without requiring a
            # second summary table.
            # -----------------------------------------------------------------

            mare_percent = (
                np.nanmedian(
                    absolute_relative_error
                )
                * 100.0
            )

            # -----------------------------------------------------------------
            # ICC(2,1)
            # -----------------------------------------------------------------

            icc, icc_lower, icc_upper = calculate_icc_2_1(
                volume_ids=volume_ids,
                ground_truth=gt,
                reconstruction=reconstruction,
            )

            # -----------------------------------------------------------------
            # Bland-Altman statistics
            # -----------------------------------------------------------------

            ba_bias = np.mean(
                ba_difference
            )

            ba_sd = np.std(
                ba_difference,
                ddof=1,
            )

            ba_loa_lower = (
                ba_bias
                - 1.96 * ba_sd
            )

            ba_loa_upper = (
                ba_bias
                + 1.96 * ba_sd
            )

            # -----------------------------------------------------------------
            # Add one row per volume
            # -----------------------------------------------------------------

            for i in range(len(merged)):

                output_rows.append({

                    # ---------------------------------------------------------
                    # Identification
                    # ---------------------------------------------------------

                    "volume_id":
                        volume_ids[i],

                    "method":
                        method,

                    "feature":
                        feature_name,

                    "feature_label":
                        feature_label,

                    # ---------------------------------------------------------
                    # Raw measurements
                    # ---------------------------------------------------------

                    "ground_truth":
                        gt[i],

                    "reconstruction":
                        reconstruction[i],

                    # ---------------------------------------------------------
                    # Absolute difference
                    # ---------------------------------------------------------

                    "absolute_difference":
                        absolute_difference[i],

                    # ---------------------------------------------------------
                    # Bland-Altman coordinates
                    #
                    # These are the values you need to create a BA plot later.
                    # ---------------------------------------------------------

                    "BA_mean":
                        ba_mean[i],

                    "BA_difference":
                        ba_difference[i],

                    # ---------------------------------------------------------
                    # Relative errors
                    # ---------------------------------------------------------

                    "signed_relative_error_percent":
                        signed_relative_error[i] * 100.0,

                    "absolute_relative_error_percent":
                        absolute_relative_error[i] * 100.0,

                    # ---------------------------------------------------------
                    # Global summary statistics
                    #
                    # These are identical for all rows belonging to the same
                    # method × feature combination.
                    #
                    # Repeating them intentionally makes the CSV completely
                    # self-contained.
                    # ---------------------------------------------------------

                    "MARE_percent":
                        mare_percent,

                    # ---------------------------------------------------------
                    # ICC(2,1)
                    # ---------------------------------------------------------

                    "ICC_2_1":
                        icc,

                    "ICC_2_1_CI95_lower":
                        icc_lower,

                    "ICC_2_1_CI95_upper":
                        icc_upper,

                    # ---------------------------------------------------------
                    # Bland-Altman global statistics
                    # ---------------------------------------------------------

                    "BA_bias":
                        ba_bias,

                    "BA_SD_difference":
                        ba_sd,

                    "BA_LOA_lower":
                        ba_loa_lower,

                    "BA_LOA_upper":
                        ba_loa_upper,

                    # ---------------------------------------------------------
                    # Number of paired volumes
                    # ---------------------------------------------------------

                    "n_volumes":
                        len(merged),
                })

            # -----------------------------------------------------------------
            # Console output
            # -----------------------------------------------------------------

            print(
                f"\n{feature_label}"
            )

            print(
                f"  n = {len(merged)}"
            )

            print(
                f"  MARE = {mare_percent:.3f}%"
            )

            print(
                f"  ICC(2,1) = {icc:.4f} "
                f"[{icc_lower:.4f}, {icc_upper:.4f}]"
            )

            print(
                f"  BA bias = {ba_bias:.6g}"
            )

            print(
                f"  BA 95% LoA = "
                f"[{ba_loa_lower:.6g}, "
                f"{ba_loa_upper:.6g}]"
            )

    # =========================================================================
    # CREATE FINAL MASTER DATAFRAME
    # =========================================================================

    result_df = pd.DataFrame(
        output_rows
    )

    # Sort the table in a logical order.
    feature_order = {
        name: i
        for i, name in enumerate(FEATURES.keys())
    }

    method_order = {
        "local": 0,
        "global": 1,
        "bspline": 2,
    }

    result_df["_feature_order"] = (
        result_df["feature"]
        .map(feature_order)
    )

    result_df["_method_order"] = (
        result_df["method"]
        .map(method_order)
    )

    result_df = result_df.sort_values(
        [
            "_feature_order",
            "_method_order",
            "volume_id",
        ]
    )

    result_df = result_df.drop(
        columns=[
            "_feature_order",
            "_method_order",
        ]
    )

    # =========================================================================
    # SAVE
    # =========================================================================

    result_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    print("\n")
    print("=" * 80)
    print("DONE")
    print("=" * 80)

    print(
        f"\nMaster file:"
    )

    print(
        OUTPUT_CSV
    )

    print(
        f"\nNumber of rows: {len(result_df)}"
    )

    print(
        "\nExpected structure:"
    )

    print(
        "18 volumes × 3 methods × 5 features = 270 rows"
    )

    print(
        "\nColumns:"
    )

    for column in result_df.columns:
        print(
            f"  - {column}"
        )

    print("\n")
    print(
        result_df.head(10).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()