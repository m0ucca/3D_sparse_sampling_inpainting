"""
Comparison of DenseUNet variants of ablation using PSNR, SSIM, and HFEN boxplots.

Main stages:
1. Load metric results for all DenseUNet model variants.
2. Configure output directories and Matplotlib styling.
3. Define the model variants, colors, and evaluation metrics.
4. Determine automatic y-axis limits for each metric group.
5. Create boxplots for H, E, and Mean metrics.
6. Add model legends and format the axes.
7. Save the resulting ablation figure as a PDF.

Input:
    Parquet files containing PSNR, SSIM, and HFEN results for each model variant.

Output:
    PDF figure comparing the metric distributions of all model variants.

Usage:
    python plot_results_densenet_inference_ablation.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter

# =========================================================
# LOAD DATA
# =========================================================

overlap = 10

df_local_cord = pd.read_parquet(
    f"results_model_local_with_cord_overlap_{overlap}.parquet"
)

df_global_cord = pd.read_parquet(
    f"results_model_global_with_cord_overlap_{overlap}.parquet"
)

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


# =========================================================
# OUTPUT DIRECTORIES
# =========================================================

image_dir = Path("/home/rishabh/Desktop/3D_sparse_sampling_inpainting/images")
image_dir.mkdir(exist_ok=True)

results_dir = Path("/home/rishabh/Desktop/3D_sparse_sampling_inpainting/results")
results_dir.mkdir(exist_ok=True)


# =========================================================
# MATPLOTLIB + LATEX SETTINGS
# =========================================================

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


# =========================================================
# METHODS
# =========================================================

methods = {
    "DenseUNet": df_local,
    "DenseUNet with Coordinates": df_local_cord,
    "DenseUNet+Global": df_global,
    "DenseUNet+Global with Coordinates": df_global_cord,
}

colors = [
    "#4E79A7",  # Local
    "#A6CEE3",
    "#2E8B57",
    "#66C2A5",
]

legend_handles = [
    Patch(facecolor=colors[i], edgecolor="black", label=name)
    for i, name in enumerate(methods.keys())
]

# Reorder legend entries for Matplotlib column filling.
legend_handles = [
    legend_handles[0],  # DenseUNet
    legend_handles[2],  # Global without Coordinates
    legend_handles[1],  # DenseUNet with Coordinates
    legend_handles[3],  # Global with Coordinates
]


# =========================================================
# METRIC CONFIGURATION
# =========================================================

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


# =========================================================
# FIGURE
# =========================================================

fig, axes = plt.subplots(1, 3, figsize=(5.75, 3.3), constrained_layout=False)
plt.subplots_adjust(left=0.085, right=1, bottom=0.17, top=1, wspace=0.36, hspace=0.5)
# ==========================================================
# Automatic y-limits per metric row
# ==========================================================

row_limits = []

for metric_row in metrics:

    values = []

    for metric in metric_row:

        for name, df in methods.items():

            values.extend(df[metric].dropna())

    ymin = min(values)
    ymax = max(values)

    # Add 5% padding to the metric range.
    margin = 0.05 * (ymax - ymin)

    row_limits.append((ymin - margin, ymax + margin))


# =========================================================
# CREATE SUBPLOTS
# =========================================================

for i in range(3):

    ax = axes[i]

    data = []

    for metric_name in metrics[i]:

        for name, df in methods.items():

            data.append(df[metric_name])

    # Alternate the background between H, E, and Mean groups.
    n_methods = len(methods)
    n_boxes = 3 * n_methods

    ax.axvspan(0.5, n_methods + 0.5, color="#F5F5F5", zorder=0)
    ax.axvspan(n_methods + 0.5, 2 * n_methods + 0.5, color="white", zorder=0)
    ax.axvspan(2 * n_methods + 0.5, 3 * n_methods + 0.5, color="#F5F5F5", zorder=0)

    ax.set_axisbelow(True)

    positions = range(1, n_boxes + 1)

    # Create boxplots for all methods and metric groups.
    bp = ax.boxplot(
        data,
        positions=positions,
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

    # Color boxes according to the corresponding model variant.
    for k, patch in enumerate(bp["boxes"]):

        method_idx = k % n_methods
        patch.set_facecolor(colors[method_idx])

    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xticks(
        [
            (n_methods + 1) / 2,
            n_methods + (n_methods + 1) / 2,
            2 * n_methods + (n_methods + 1) / 2,
        ]
    )

    ax.set_xticklabels(["H", "E", "Mean"])
    ax.set_ylim(row_limits[i])

    if "SSIM" in row_titles[i]:

        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    ax.set_ylabel(row_titles[i], labelpad=2)


# =========================================================
# LEGEND
# =========================================================

fig.legend(
    handles=legend_handles,
    loc="upper center",
    ncol=2,
    frameon=False,
    bbox_to_anchor=(0.5, 0.13),
)

fig.align_ylabels()


# =========================================================
# SAVE
# =========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}_ablation.pdf",
)
