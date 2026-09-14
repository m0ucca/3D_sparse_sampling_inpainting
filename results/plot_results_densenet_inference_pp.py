"""
Presentation-ready boxplot comparison of interpolation and DenseUNet methods.

Main stages:
1. Load metric results for interpolation, DenseUNet, and DenseUNet+Global.
2. Configure the output directory and presentation-oriented Matplotlib styling.
3. Define colors and metric groups for PSNR, SSIM, and HFEN.
4. Create boxplots for H, E, and Mean metrics.
5. Format axes, grids, backgrounds, and labels for presentation use.
6. Save the resulting figure as a PDF.

Input:
    Parquet files containing PSNR, SSIM, and HFEN results for each method.

Output:
    PDF figure comparing metric distributions across the three methods.

Usage:
    python plot_results_densenet_inference_pp.py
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


# ==========================================================
# OUTPUT DIRECTORY
# ==========================================================

image_dir = Path("/home/rishabh/Desktop/3D_sparse_sampling_inpainting/images")
image_dir.mkdir(exist_ok=True)


# ==========================================================
# MATPLOTLIB SETTINGS
# ==========================================================

plt.rcParams.update(
    {
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans"],
        "font.size": 14,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "xtick.labelsize": 14,
        "ytick.labelsize": 12,
        "axes.linewidth": 0.8,
    }
)


# ==========================================================
# COLORS
# ==========================================================

colors = [
    (0.600, 0.600, 0.600),  # Interpolation
    (0.631, 0.772, 0.902),  # DenseUNet
    (0.129, 0.317, 0.556),  # DenseUNet+Global
]


# ==========================================================
# CONFIGURATION
# ==========================================================

metric_groups = [
    ("3D PSNR (dB) $\\uparrow$", ["psnr_h", "psnr_e", "psnr_mean"]),
    ("3D SSIM (A.U.) $\\uparrow$", ["ssim_h", "ssim_e", "ssim_mean"]),
    ("3D HFEN (A.U.) $\\downarrow$", ["hfen_h", "hfen_e", "hfen_mean"]),
]


# ==========================================================
# FIGURE
# ==========================================================

fig, axes = plt.subplots(1, 3, figsize=(9.30, 4.57))

plt.subplots_adjust(
    left=0.057,
    right=1,
    bottom=0.11,
    top=1,
    wspace=0.35,
)


# ==========================================================
# CREATE PLOTS
# ==========================================================

legend_handles = [
    Patch(facecolor=colors[0], edgecolor="black", label="Interpolation"),
    Patch(facecolor=colors[1], edgecolor="black", label="DenseUNet"),
    Patch(facecolor=colors[2], edgecolor="black", label="DenseUNet+Global"),
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, -0.04),
)

for ax, (ylabel, metrics) in zip(axes, metric_groups):

    # Alternate the background shading between H, E, and Mean groups.
    ax.axvspan(0.5, 3.5, color="#F5F5F5", zorder=0)
    ax.axvspan(3.5, 6.5, color="white", zorder=0)
    ax.axvspan(6.5, 9.5, color="#F5F5F5", zorder=0)

    # Configure the grid below the plotted boxplots.
    ax.set_axisbelow(True)
    ax.grid(
        axis="y",
        color="0.80",
        linestyle="-",
        linewidth=0.6,
    )

    data = []

    for metric in metrics:

        data.extend(
            [
                df_interp[metric],
                df_local[metric],
                df_global[metric],
            ]
        )

    positions = [1, 2, 3, 4, 5, 6, 7, 8, 9]

    # Create one boxplot for each method and metric group.
    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.70,
        patch_artist=True,
        showfliers=True,
        medianprops=dict(
            color="black",
            linewidth=1.4,
        ),
        whiskerprops=dict(
            linewidth=1.0,
        ),
        capprops=dict(
            linewidth=1.0,
        ),
        boxprops=dict(
            linewidth=1.0,
        ),
        flierprops=dict(
            marker="+",
            markersize=3,
            markeredgecolor="black",
            alpha=0.30,
        ),
    )

    # Color boxes according to the corresponding method.
    for i, box in enumerate(bp["boxes"]):

        box.set_facecolor(colors[i % 3])

    # Configure the plot grid and axis appearance.
    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        alpha=0.45,
        zorder=1,
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlim(0.5, 9.5)

    ax.set_xticks([2, 5, 8])
    ax.set_xticklabels(["H", "E", "Mean"])

    ax.set_ylabel(ylabel)
    ax.set_ylabel(ylabel, labelpad=2)

    if "SSIM" in ylabel:

        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


# ==========================================================
# SAVE
# ==========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}_presentation.pdf",
)

plt.show()
