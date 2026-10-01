"""
Comparison of interpolation, INR, and DenseUNet methods using metric boxplots.

Main stages:
1. Load metric results for all baseline and neural reconstruction methods.
2. Load the selected volume list used for the INR evaluation.
3. Filter all result tables to the selected volumes.
4. Configure output directories and Matplotlib styling.
5. Define the reconstruction methods, colors, and evaluation metrics.
6. Determine automatic y-axis limits for each metric group.
7. Create boxplots for H, E, and Mean metrics.
8. Add method legends and format the axes.
9. Save the resulting comparison figure as a PDF.

Input:
    Parquet files containing PSNR, SSIM, and HFEN results for each method.
    JSON file containing the selected volume identifiers for the INR evaluation.

Output:
    PDF figure comparing metric distributions across all reconstruction methods.

Usage:
    python plot_results_densenet_inference_all_baselines.py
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

df_interp_linear = pd.read_parquet(f"results_interpolation_overlap_{overlap}.parquet")

df_interp_bspline_3d = pd.read_parquet(f"results_bspline_3d.parquet")

df_interp_shapebased = pd.read_parquet(f"results_ShapeInterpolation.parquet")

df_local = pd.read_parquet(f"results_model_local_val_500_overlap_{overlap}.parquet")

df_global = pd.read_parquet(f"results_model_global_overlap_{overlap}.parquet")

df_INR = pd.read_parquet(f"results_INR.parquet")

df_interpolai= pd.read_parquet(f"results_interpolAI.parquet")

with open(
    "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/Data_creation/INR_selected_volumes.json"
) as f:

    selection_data = json.load(f)

selected_volumes = {
    item["selected_file"].replace(".h5", "") for item in selection_data["selection"]
}

print("Selected subvolumes:")
print(selected_volumes)

print("Number of selected subvolumes:", len(selected_volumes))


# =========================================================
# FILTER SELECTED VOLUMES
# =========================================================


def filter_selected(df, name):
    """Filter a result table to the selected volume identifiers."""
    df = df.copy()

    if "volume_id" not in df.columns:

        raise ValueError(
            f"{name}: Missing volume_id column!\n"
            f"Available columns: {df.columns.tolist()}"
        )

    before = len(df)

    df = df[df["volume_id"].isin(selected_volumes)]

    after = len(df)

    print(f"{name}: {before} -> {after} samples after filtering")

    return df


df_interp_linear = filter_selected(df_interp_linear, "Linear")
df_interp_bspline_3d = filter_selected(df_interp_bspline_3d, "B-Spline")
df_interp_shapebased = filter_selected(df_interp_shapebased, "Shape")
df_local = filter_selected(df_local, "Local")
df_global = filter_selected(df_global, "Global")
df_INR = filter_selected(df_INR, "INR")
df_interpolai= filter_selected(df_interpolai, "InterpolAI")


print("Selected volumes:")
print("Linear:", len(df_interp_linear))
print("B-spline:", len(df_interp_bspline_3d))
print("Shape:", len(df_interp_shapebased))
print("Local:", len(df_local))
print("Global:", len(df_global))
print("INR:", len(df_INR))
print("InterpolAI:", len(df_interpolai))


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
    "Linear Interpolation": df_interp_linear,
    "B-Spline Interpolation": df_interp_bspline_3d,
    "Shape Based Interpolation": df_interp_shapebased,
    "InterpolAI": df_interpolai,
    "INR": df_INR,
    "DenseUNet": df_local,
    "DenseUNet+Global": df_global,
}

colors = [
    "#76B7B2",
    "#D3D3D3",  # Baseline
    "#A6CEE3",
    "#E69F00", #InterpolAI
    "#B07AA1",
    "#4E79A7",  # Local
    "#2E8B57",  # Global
]

legend_handles = [
    Patch(facecolor=colors[i], edgecolor="black", label=name)
    for i, name in enumerate(methods.keys())
]

# Reorder legend entries for Matplotlib column filling.
legend_handles = [
    legend_handles[0],  # Linear 
    legend_handles[3],  #InterpolAI
    legend_handles[6],  # DenseUNet+Global
    legend_handles[1],  # B-Spline
    legend_handles[4],  #INR
    legend_handles[2],  # Shape
    legend_handles[5],  # DenseUNet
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

plt.subplots_adjust(left=0.07, right=1, bottom=0.22, top=0.98, wspace=0.36, hspace=0.5)


# =========================================================
# AUTOMATIC Y-LIMITS PER METRIC ROW
# =========================================================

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

    # Color boxes according to the corresponding reconstruction method.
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
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.18),
)

fig.align_ylabels()


# =========================================================
# SAVE
# =========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}_all_baselines.pdf",
)
