"""
Comparison of interpolation and DenseUNet reconstruction metrics using boxplots.

Main stages:
1. Load metric results for interpolation and DenseUNet-based methods.
2. Configure output directories and Matplotlib styling.
3. Create grouped boxplots for PSNR, SSIM, and HFEN.
4. Determine y-axis limits automatically for each metric group.
5. Print median values and improvements relative to interpolation.
6. Save the resulting figure as a PDF.

Input:
    Parquet files containing PSNR, SSIM, and HFEN metrics for the evaluated
    reconstruction methods.

Output:
    PDF boxplot figure and printed median metric comparisons.

Usage:
    python plot_results_densenet_inference.py

"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

# ==========================================================
# LOAD DATA
# ==========================================================

overlap = 10
df_interp_linear = pd.read_parquet(f"results_interpolation_overlap_{overlap}.parquet")
df_interp = pd.read_parquet(f"results_bspline_3d.parquet")

df_local = pd.read_parquet(f"results_model_local_val_500_overlap_{overlap}.parquet")

df_global = pd.read_parquet(f"results_model_global_overlap_{overlap}.parquet")

metric_list = [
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
# OUTPUT DIRECTORIES
# ==========================================================

image_dir = Path("/home/rishabh/Desktop/3D_sparse_sampling_inpainting/images")
image_dir.mkdir(exist_ok=True)

results_dir = Path("/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results")
results_dir.mkdir(exist_ok=True)


# ==========================================================
# MATPLOTLIB + LATEX SETTINGS
# ==========================================================

# Configure publication-style fonts, labels, axes, ticks, and legend sizes.
plt.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Palatino"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
    }
)


# ==========================================================
# COLORS
# ==========================================================

colors = ["#D3D3D3", "#4E79A7", "#2E8B57"]  # Baseline  # Local  # Global

legend_handles = [
    Patch(facecolor=colors[0], edgecolor="black", label="Interpolation"),
    Patch(facecolor=colors[1], edgecolor="black", label="DenseUNet"),
    Patch(facecolor=colors[2], edgecolor="black", label="DenseUNet+Global"),
]


# ==========================================================
# METRIC CONFIGURATION
# ==========================================================

metrics = [
    ["psnr_h", "psnr_e", "psnr_mean"],
    ["ssim_h", "ssim_e", "ssim_mean"],
    ["hfen_h", "hfen_e", "hfen_mean"],
]

row_titles = [
    r"3D PSNR (dB) $\uparrow$",
    r"3D SSIM (A.U.) $\uparrow$",
    r"3D HFEN (A.U.) $\downarrow$",
]

col_titles = [r"H", r"E", r"Mean"]


# ==========================================================
# FIGURE
# ==========================================================

fig, axes = plt.subplots(1, 3, figsize=(5.75, 3.3), constrained_layout=False)
plt.subplots_adjust(left=0.07, right=1, bottom=0.12, top=1, wspace=0.36, hspace=0.5)
# ==========================================================
# AUTOMATIC Y-LIMITS PER METRIC ROW
# ==========================================================

row_limits = []

for metric_row in metrics:

    values = []

    for metric in metric_row:

        values.extend(df_interp[metric].dropna())

        values.extend(df_local[metric].dropna())

        values.extend(df_global[metric].dropna())

    ymin = min(values)

    ymax = max(values)

    # Add 5% padding around the observed metric range.
    margin = 0.05 * (ymax - ymin)

    row_limits.append((ymin - margin, ymax + margin))


# ==========================================================
# CREATE SUBPLOTS
# ==========================================================

for i in range(3):

    ax = axes[i]

    data = []

    # Group the data by metric and reconstruction method.
    for metric_name in metrics[i]:

        data.extend(
            [
                df_interp[metric_name],
                df_local[metric_name],
                df_global[metric_name],
            ]
        )

    # Alternate background shading separates the metric groups.
    ax.axvspan(0.5, 3.5, color="#F5F5F5", zorder=0)

    ax.axvspan(3.5, 6.5, color="white", zorder=0)

    ax.axvspan(6.5, 9.5, color="#F5F5F5", zorder=0)

    ax.set_axisbelow(True)

    bp = ax.boxplot(
        data,
        positions=[1, 2, 3, 4, 5, 6, 7, 8, 9],
        patch_artist=True,
        widths=0.6,
        showfliers=True,
        medianprops=dict(color="black", linewidth=1.4),
        whiskerprops=dict(linewidth=1.0),
        capprops=dict(linewidth=1.0),
        boxprops=dict(linewidth=1.0),
        flierprops=dict(
            marker="+",
            markersize=3,
            markerfacecolor="black",
            markeredgecolor="black",
            alpha=0.3,
        ),
    )

    # Assign method-specific colors to the boxplots.
    for k, patch in enumerate(bp["boxes"]):

        patch.set_facecolor(colors[k % 3])

    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    ax.set_xticks([2, 5, 8])

    ax.set_xticklabels(["H", "E", "Mean"])

    ax.set_ylim(row_limits[i])

    if "SSIM" in row_titles[i]:

        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.set_ylabel(row_titles[i], labelpad=2)


# Place a shared legend below all subplots.
fig.legend(
    handles=legend_handles,
    loc="upper center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.075),
)

fig.align_ylabels()


# ==========================================================
# PRINT MEDIANS AND MEDIAN IMPROVEMENTS
# ==========================================================

methods = {
    "Interpolation": df_interp,
    "DenseUNet": df_local,
    "DenseUNet+Global": df_global,
}

print("\n================ MEDIAN VALUES ================\n")

median_table = {}

for metric_group in metrics:

    for metric in metric_group:

        print(f"\nMetric: {metric}")

        medians = {}

        for name, df in methods.items():

            median = df[metric].median()

            medians[name] = median

            print(f"{name:20s}: {median:.5f}")

        median_table[metric] = medians

        # Calculate the median improvement relative to interpolation.
        baseline = medians["Interpolation"]

        print("\nMedian improvement vs Interpolation:")

        for name in ["DenseUNet", "DenseUNet+Global"]:

            improvement = medians[name] - baseline

            # For HFEN, lower values indicate better reconstruction quality.
            if "hfen" in metric:

                improvement = baseline - medians[name]

            print(f"{name:20s}: {improvement:+.5f}")

        print("--------------------------------------------")


# ==========================================================
# SAVE
# ==========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}.pdf",
)
