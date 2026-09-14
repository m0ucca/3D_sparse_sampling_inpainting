"""
Metric Comparison for future work reconstructions
-------------------------------------------------
Compares Local, Global, B-Spline, and Linear interpolation methods
using PSNR, SSIM, and HFEN metrics.

Input:
- Parquet files containing per-volume evaluation metrics.

Output:
- Printed data validation results.
- Mean ± standard deviation for all methods and metrics.
- Median paired difference between Global and Local.
- Final summary table.

Usage:
python table_calculator.py
"""

import numpy as np
import pandas as pd

# ==========================================================
# LOAD DATA
# ==========================================================

overlap = 10

df_local = pd.read_parquet(f"zdown_results_model_local_overlap_{overlap}.parquet")
df_global = pd.read_parquet(f"zdown_results_model_global_overlap_{overlap}.parquet")
df_interpolation = pd.read_parquet("zdown_results_bspline.parquet")
df_linear_interpolation = pd.read_parquet(
    f"zdown_results_interpolation_overlap_{overlap}.parquet"
)


# ==========================================================
# METRICS
# ==========================================================

metrics = [
    "psnr_h",
    "psnr_e",
    "psnr_mean",
    "ssim_h",
    "ssim_e",
    "ssim_mean",
    "hfen_h",
    "hfen_e",
    "hfen_mean",
]


# ==========================================================
# DISPLAY ORDER
# ==========================================================

metric_order = [
    "psnr_mean",
    "psnr_h",
    "psnr_e",
    "ssim_mean",
    "ssim_h",
    "ssim_e",
    "hfen_mean",
    "hfen_h",
    "hfen_e",
]

metric_names = {
    "psnr_mean": "PSNR Mean",
    "psnr_h": "PSNR H",
    "psnr_e": "PSNR E",
    "ssim_mean": "SSIM Mean",
    "ssim_h": "SSIM H",
    "ssim_e": "SSIM E",
    "hfen_mean": "HFEN Mean",
    "hfen_h": "HFEN H",
    "hfen_e": "HFEN E",
}

models = {
    "Local": df_local,
    "Global": df_global,
    "B-Spline": df_interpolation,
    "Linear": df_linear_interpolation,
}


# ==========================================================
# DATA VALIDATION
# ==========================================================

print("\n" + "=" * 80)
print("DATA VALIDATION")
print("=" * 80)

for model_name, df in models.items():
    print(f"\n{model_name}")
    print("-" * 40)

    print(f"Number of rows: {len(df)}")

    missing_metrics = [metric for metric in metrics if metric not in df.columns]

    if missing_metrics:
        raise ValueError(
            f"{model_name} is missing the following metric columns: "
            f"{missing_metrics}"
        )

    print("All required metric columns are present.")

    # Check for a possible volume identifier column.
    possible_id_columns = [
        "volume_id",
        "volume",
        "volume_name",
        "filename",
        "file",
        "id",
    ]

    id_column = next(
        (column for column in possible_id_columns if column in df.columns),
        None,
    )

    if id_column is not None:
        n_unique = df[id_column].nunique()

        print(f"Volume ID column: {id_column}")
        print(f"Unique volumes: {n_unique}")

        if n_unique != len(df):
            print(
                "WARNING: The number of unique volumes does not match "
                "the number of rows."
            )
    else:
        print("No standard volume ID column detected.")

    print("\nMetric value counts:")

    for metric in metric_order:
        n_total = len(df)
        n_valid = df.loc[:, metric].notna().sum()
        n_invalid = n_total - n_valid

        print(
            f"  {metric_names[metric]:<12}: "
            f"{n_valid} valid / {n_total} total"
            f"{f' ({n_invalid} NaN)' if n_invalid > 0 else ''}"
        )


# ==========================================================
# CHECK THAT LOCAL AND GLOBAL CAN BE PAIRED
# ==========================================================

print("\n" + "=" * 80)
print("LOCAL / GLOBAL PAIRING CHECK")
print("=" * 80)

if len(df_local) != len(df_global):
    raise ValueError(
        "Local and Global contain different numbers of rows. "
        "Pairwise differences cannot be calculated safely by row index."
    )

print(f"Local rows:  {len(df_local)}")
print(f"Global rows: {len(df_global)}")
print("Row counts match.")

possible_id_columns = [
    "volume_id",
    "volume",
    "volume_name",
    "filename",
    "file",
    "id",
]

common_id_column = next(
    (
        column
        for column in possible_id_columns
        if column in df_local.columns and column in df_global.columns
    ),
    None,
)

if common_id_column is not None:
    local_ids = df_local[common_id_column].to_numpy()
    global_ids = df_global[common_id_column].to_numpy()

    if not np.array_equal(local_ids, global_ids):
        raise ValueError(
            f"Local and Global are not in the same order according to "
            f"'{common_id_column}'. Pairwise differences would be invalid."
        )

    print(f"Volume ID column checked: {common_id_column}")
    print("Local and Global volume ordering matches.")
else:
    print(
        "No common standard volume ID column detected. "
        "Pairwise differences will therefore use row-wise pairing."
    )


# ==========================================================
# FORMATTING
# ==========================================================


def format_value(metric, value):
    """Format mean and standard deviation according to the metric type."""

    if metric.startswith("psnr"):
        return f"{value:.3f}"

    return f"{value:.4f}"


def format_difference(metric, value):
    """Format median paired differences according to the metric type."""

    if metric.startswith("psnr"):
        return f"{value:.4f}"

    return f"{value:.5f}"


# ==========================================================
# MEAN AND STANDARD DEVIATION
# ==========================================================

print("\n" + "=" * 80)
print("MEAN ± STANDARD DEVIATION")
print("=" * 80)

for metric in metric_order:
    print(f"\n{metric_names[metric]}")

    for model_name, df in models.items():
        # Select the requested metric and remove missing values.
        values = df.loc[:, metric].dropna().to_numpy(dtype=float)

        if len(values) == 0:
            print(f"  {model_name:<12}: No valid values")
            continue

        # Calculate statistics across all valid volume-level values.
        mean = np.mean(values)
        std = np.std(values, ddof=1)

        print(
            f"  {model_name:<12}: "
            f"{format_value(metric, mean)} ± "
            f"{format_value(metric, std)} "
            f"(n={len(values)})"
        )


# ==========================================================
# MEDIAN DIFFERENCE: GLOBAL - LOCAL
# ==========================================================

print("\n" + "=" * 80)
print("MEDIAN DIFFERENCE: GLOBAL - LOCAL")
print("=" * 80)

for metric in metric_order:
    # Select the corresponding metric from both models.
    local_values = df_local.loc[:, metric].to_numpy(dtype=float)
    global_values = df_global.loc[:, metric].to_numpy(dtype=float)

    # Retain only paired observations with valid values in both models.
    valid = np.isfinite(local_values) & np.isfinite(global_values)

    local_valid = local_values[valid]
    global_valid = global_values[valid]

    if len(local_valid) == 0:
        print(f"{metric_names[metric]:<12}: No valid paired values")
        continue

    # Calculate the paired Global - Local difference for each volume.
    differences = global_valid - local_valid

    # Summarize the paired differences using their median.
    median_difference = np.median(differences)

    print(
        f"{metric_names[metric]:<12}: "
        f"{format_difference(metric, median_difference)} "
        f"(n={len(differences)})"
    )


# ==========================================================
# FINAL SUMMARY TABLE
# ==========================================================

print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)

print(
    f"{'Metric':<14}"
    f"{'Local':>22}"
    f"{'Global':>22}"
    f"{'B-Spline':>22}"
    f"{'Linear':>22}"
    f"{'Median Δ G-L':>18}"
)

print("-" * 120)

for metric in metric_order:
    model_results = {}

    for model_name, df in models.items():
        # Select the metric column and retain all valid observations.
        values = df.loc[:, metric].dropna().to_numpy(dtype=float)

        if len(values) == 0:
            model_results[model_name] = "N/A"
        else:
            mean = np.mean(values)
            std = np.std(values, ddof=1)

            model_results[model_name] = (
                f"{format_value(metric, mean)} ± " f"{format_value(metric, std)}"
            )

    # Calculate the paired Global - Local difference.
    local_values = df_local.loc[:, metric].to_numpy(dtype=float)
    global_values = df_global.loc[:, metric].to_numpy(dtype=float)

    valid = np.isfinite(local_values) & np.isfinite(global_values)

    if np.any(valid):
        differences = global_values[valid] - local_values[valid]
        median_difference = np.median(differences)

        difference_result = format_difference(metric, median_difference)
    else:
        difference_result = "N/A"

    print(
        f"{metric_names[metric]:<14}"
        f"{model_results['Local']:>22}"
        f"{model_results['Global']:>22}"
        f"{model_results['B-Spline']:>22}"
        f"{model_results['Linear']:>22}"
        f"{difference_result:>18}"
    )

print("\n")
