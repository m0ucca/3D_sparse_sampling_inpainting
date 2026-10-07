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
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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
results_dir = Path(__file__).resolve().parent
repo_dir = results_dir.parent

image_dir = repo_dir / "images"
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



# =========================================================
# Ablation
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

image_dir = repo_dir / "images"
image_dir.mkdir(exist_ok=True)

results_dir = repo_dir / "results"
results_dir.mkdir(exist_ok=True)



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
    (0.631, 0.772, 0.902),  # Local
    (0.400, 0.600, 0.800),  # Local with Coordinates
    (0.129, 0.317, 0.556),  # Global
    (0.300, 0.400, 0.600),  # Global with Coordinates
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

fig, axes = plt.subplots(1, 3, figsize=(9.30, 4.57), constrained_layout=False)

plt.subplots_adjust(
    left=0.057,
    right=1,
    bottom=0.18,
    top=1,
    wspace=0.36,
    hspace=0.5
)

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
    bbox_to_anchor=(0.5, 0.14),
)

fig.align_ylabels()


# =========================================================
# SAVE
# =========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}_ablation_presentation.pdf",
)



# =========================================================
# PATCH OVERLAP
# =========================================================

df_global_0 = pd.read_parquet("results_model_global_overlap_0.parquet")
df_global_10 = pd.read_parquet("results_model_global_overlap_10.parquet")
df_global_25 = pd.read_parquet("results_model_global_overlap_25.parquet")

# Interpolation results (identical for all overlaps)
df_interp = pd.read_parquet("results_interpolation_overlap_10.parquet")


# =========================================================
# OUTPUT DIRECTORY
# =========================================================

image_dir = repo_dir / "images"
image_dir.mkdir(exist_ok=True)




# =========================================================
# COLORS
# =========================================================

colors = [
    (0.600, 0.600, 0.600),  # Interpolation
    (0.631, 0.772, 0.902),  # DenseUNet
    (0.129, 0.317, 0.556),  # DenseUNet+Global
]  # 0  # 10  # 15
labels = ["0%", "10%", "25%"]


# =========================================================
# METRIC CONFIGURATION
# =========================================================

metrics = {
    r"3D PSNR (dB) $\uparrow$": ["psnr_h", "psnr_e", "psnr_mean"],
    r"3D SSIM (A.U.) $\uparrow$": ["ssim_h", "ssim_e", "ssim_mean"],
    r"3D HFEN (A.U.)$\downarrow$": ["hfen_h", "hfen_e", "hfen_mean"],
}

group_labels = ["H", "E", "Mean"]


# =========================================================
# HELPER FUNCTION
# =========================================================


def get_means(metric):
    """Calculate the mean metric value for each overlap setting."""
    return [
        df_global_0[metric].mean(),
        df_global_10[metric].mean(),
        df_global_25[metric].mean(),
    ]


# =========================================================
# CREATE FIGURE
# =========================================================

cm = 1 / 2.54
fig = plt.figure(figsize=(9.30, 4.57), constrained_layout=False)
plt.subplots_adjust(
    left=0.065, right=1, top=0.935, bottom=0.12, wspace=0.3, hspace=0.35
)

gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.28], hspace=0.5)


# =========================================================
# HORIZONTAL BAR CHARTS
# =========================================================

for col, (title, metric_names) in enumerate(metrics.items()):

    ax = fig.add_subplot(gs[0, col])

    y = np.arange(len(group_labels)) * 1
    height = 0.225
    values = np.array([get_means(metric) for metric in metric_names])

    xmin = values.min()
    xmax = values.max()
    margin = 0.12 * (xmax - xmin)

    if "PSNR" in title:
        offset = 0.23
    elif "SSIM" in title:
        offset = 0.0065
    elif "HFEN" in title:
        offset = 0.024

    ax.set_xlim(xmin - margin, xmax + offset)

    for i in range(3):

        bars = ax.barh(
            y + (i - 1) * height,
            values[:, i],
            height=height,
            color=colors[i],
            label=labels[i],
        )

        for g, bar in enumerate(bars):

            value = values[g, i]

            if "HFEN" in title:
                best = np.argmin(values[g])
            else:
                best = np.argmax(values[g])

            offset = 0.01 * (xmax - xmin)
            is_best = i == best

            text = f"{value:.3f}"

            ax.text(
                value + offset,
                bar.get_y() + bar.get_height() / 2 + 0.025,
                text,
                va="center",
                ha="left",
                fontsize=8,
                fontweight="bold" if is_best else "normal",
            )

    ax.set_title(title)
    ax.set_yticks(y)
    ax.set_yticklabels(group_labels)
    ax.tick_params(axis="y", pad=1)
    ax.invert_yaxis()
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


fig.legend(
    labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.045)
)


# =========================================================
# HORIZONTAL INFERENCE TIME
# =========================================================

ax = fig.add_subplot(gs[1, :])

times = [148, 193, 332]
overlaps = ["0%", "10%", "25%"]
y = np.arange(len(overlaps))

bars = ax.barh(y, times, height=0.9, color=[colors[0], colors[1], colors[2]])

best = np.argmin(times)
xmin = min(times)
xmax = max(times)
offset = 9.7
margin = 0.12 * (xmax - xmin)

ax.set_xlim(xmin - margin, xmax + offset)

for i, bar in enumerate(bars):

    left = ax.get_xlim()[0]
    offset = 0.01 * (xmax - xmin) - 1.25
    is_best = i == best

    text = f"{times[i]} s"


    ax.text(
        times[i] + offset,
        bar.get_y() + bar.get_height() / 2 + 0.1,
        text,
        va="center",
        ha="left",
        fontsize=8,
        fontweight="bold" if is_best else "normal",
    )

ax.set_title(r"Inference Time (s) $\downarrow$")
ax.set_yticks(y)
ax.set_yticklabels(overlaps)
ax.tick_params(axis="y", pad=5)
ax.invert_yaxis()
ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.4)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# =========================================================
# SAVE
# =========================================================

plt.savefig(
    image_dir / "overlap_summary_presentation.pdf",
    dpi=300,
)




df_interp_linear = pd.read_parquet(f"results_interpolation_overlap_{overlap}.parquet")

df_interp_bspline_3d = pd.read_parquet(f"results_bspline_3d.parquet")

df_interp_shapebased = pd.read_parquet(f"results_ShapeInterpolation.parquet")

df_local = pd.read_parquet(f"results_model_local_val_500_overlap_{overlap}.parquet")

df_global = pd.read_parquet(f"results_model_global_overlap_{overlap}.parquet")

df_INR = pd.read_parquet(f"results_INR.parquet")

df_interpolai= pd.read_parquet(f"results_interpolAI.parquet")

selection_file = repo_dir / "Data_creation" / "INR_selected_volumes.json"

with open(selection_file) as f:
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

image_dir = repo_dir / "images"
image_dir.mkdir(exist_ok=True)

results_dir = repo_dir / "results"
results_dir.mkdir(exist_ok=True)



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
    "#76B7B2",              # Linear
    (0.600, 0.600, 0.600),  # B-Spline
    "#C49A6C",              # Shape Based
    "#E69F00",              # InterpolAI
    "#B07AA1",              # INR
    (0.631, 0.772, 0.902),  # DenseUNet / Local
    (0.129, 0.317, 0.556),  # DenseUNet+Global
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

fig, axes = plt.subplots(1, 3, figsize=(9.30, 4.57), constrained_layout=False)

plt.subplots_adjust(left=0.055, right=1, bottom=0.225, top=0.98, wspace=0.36, hspace=0.5)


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
    bbox_to_anchor=(0.5, 0.195),
)

fig.align_ylabels()


# =========================================================
# SAVE
# =========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}_all_baselines_presentation.pdf",
)

"""
Structural validation using ICC(2,1) and Bland–Altman analysis.

This script loads the previously computed volume-level structural
validation results, prints a publication-ready LaTeX table containing
ICC(2,1) values with 95% confidence intervals, and creates Bland–Altman
plots for the three primary structural descriptors:

    1. Nucleus count
    2. Median nucleus volume
    3. Median nucleus surface area

The Bland–Altman analysis uses the standard absolute formulation:

    x = (reconstruction + ground truth) / 2
    y = reconstruction - ground truth

Methods:
    - B-Spline
    - DenseUNet
    - DenseUNet+Global

Input:
    structural_validation_all_volumes.csv

Output:
    - LaTeX ICC table printed to terminal
    - Bland–Altman figure saved to results/images/
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# Paths
# =============================================================================

input_file = results_dir / "structural_validation_all_volumes.csv"




# =============================================================================
# Configuration
# =============================================================================

# B-Spline intentionally comes first in the table and plots.
method_order = [
    "bspline",
    "local",
    "global",
]

method_labels = {
    "bspline": "Interpolation",
    "local": "DenseUNet",
    "global": "DenseUNet+Global",
}

colors = {
    "local": (0.631, 0.772, 0.902),
    "global": (0.129, 0.317, 0.556),
    "bspline": (0.600, 0.600, 0.600),
}



# Only the three primary structural descriptors are used.
features = [
    "nucleus_count",
    "median_nucleus_volume",
    "median_nucleus_surface_area",
]

feature_labels = {
    "nucleus_count": "Nucleus Count",
    "median_nucleus_volume": "Median Nucleus Volume",
    "median_nucleus_surface_area": "Median Nucleus Surface Area",
}
feature_units = {
    "nucleus_count": "",
    "median_nucleus_volume": r" ($\mu\mathrm{m}^3$)",
    "median_nucleus_surface_area": r" ($\mu\mathrm{m}^2$)",
}



# =============================================================================
# Load data
# =============================================================================

print("=" * 80)
print("STRUCTURAL VALIDATION")
print("=" * 80)

print(f"\nInput:")
print(input_file)

if not input_file.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{input_file}"
    )

df = pd.read_csv(input_file)

print(f"\nLoaded {len(df)} rows.")

required_columns = [
    "method",
    "feature",
    "volume_id",
    "BA_mean",
    "BA_difference",
    "ICC_2_1",
    "ICC_2_1_CI95_lower",
    "ICC_2_1_CI95_upper",
    "BA_bias",
    "BA_LOA_lower",
    "BA_LOA_upper",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required columns:\n"
        + "\n".join(f"  - {column}" for column in missing_columns)
    )


# =============================================================================
# Filter to the three primary features
# =============================================================================

df = df[df["feature"].isin(features)].copy()

unknown_methods = set(df["method"].unique()) - set(method_order)

if unknown_methods:
    raise ValueError(
        f"Unexpected methods found in input file: {sorted(unknown_methods)}"
    )


# =============================================================================
# Validate number of volumes
# =============================================================================

print("\nRows per method and feature:")

counts = (
    df.groupby(["method", "feature"])["volume_id"]
    .nunique()
    .unstack(fill_value=0)
)

print(counts)

expected_n_volumes = 18

for method in method_order:
    for feature in features:

        subset = df[
            (df["method"] == method)
            & (df["feature"] == feature)
        ]

        n_volumes = subset["volume_id"].nunique()

        if n_volumes != expected_n_volumes:
            raise ValueError(
                f"{method} / {feature}: expected "
                f"{expected_n_volumes} volumes, found {n_volumes}."
            )


# =============================================================================
# Extract summary statistics
# =============================================================================

summary = {}

for feature in features:

    summary[feature] = {}

    for method in method_order:

        subset = df[
            (df["feature"] == feature)
            & (df["method"] == method)
        ].copy()

        if subset.empty:
            raise ValueError(
                f"No data found for method='{method}', "
                f"feature='{feature}'."
            )

        # ---------------------------------------------------------------------
        # Bland–Altman statistics
        # ---------------------------------------------------------------------

        bias_values = subset["BA_bias"].dropna().unique()
        loa_lower_values = subset["BA_LOA_lower"].dropna().unique()
        loa_upper_values = subset["BA_LOA_upper"].dropna().unique()

        if len(bias_values) != 1:
            raise ValueError(
                f"Could not uniquely identify BA bias for "
                f"{method} / {feature}."
            )

        if len(loa_lower_values) != 1 or len(loa_upper_values) != 1:
            raise ValueError(
                f"Could not uniquely identify Bland–Altman LoA for "
                f"{method} / {feature}."
            )

        bias = float(bias_values[0])
        loa_lower = float(loa_lower_values[0])
        loa_upper = float(loa_upper_values[0])

        summary[feature][method] = {
            "icc": 0,
            "ci_lower": 0,
            "ci_upper": 0,
            "bias": bias,
            "loa_lower": loa_lower,
            "loa_upper": loa_upper,
        }

# =============================================================================
# Bland–Altman plots
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(9.30, 4.57), constrained_layout=False)


for feature_idx, feature in enumerate(features):

    ax = axes[feature_idx]

    feature_df = df[
        df["feature"] == feature
    ].copy()

    # -------------------------------------------------------------------------
    # Plot each method
    # -------------------------------------------------------------------------

    for method in method_order:

        method_df = feature_df[
            feature_df["method"] == method
        ].copy()

        color = colors[method]
        label = method_labels[method]

        x = method_df["BA_mean"].to_numpy()
        y = method_df["BA_difference"].to_numpy()

        stats = summary[feature][method]

        # Scatter points
        ax.scatter(
            x,
            y,
            s=12,
            alpha=0.75,
            color=color,
            edgecolors="none",
            label=label,
            zorder=3,
        )

        # Bias
        ax.axhline(
            stats["bias"],
            color=color,
            linewidth=0.9,
            linestyle="-",
            zorder=2,
        )

        # Upper LoA
        ax.axhline(
            stats["loa_upper"],
            color=color,
            linewidth=0.7,
            linestyle="--",
            alpha=0.85,
            zorder=1,
        )

        # Lower LoA
        ax.axhline(
            stats["loa_lower"],
            color=color,
            linewidth=0.7,
            linestyle="--",
            alpha=0.85,
            zorder=1,
        )

    # -------------------------------------------------------------------------
    # Zero reference
    # -------------------------------------------------------------------------

    ax.axhline(
        0,
        color="black",
        linewidth=0.7,
        linestyle=":",
        zorder=0,
    )

    # -------------------------------------------------------------------------
    # Titles and labels
    # -------------------------------------------------------------------------

    ax.set_title(
        feature_labels[feature],
        pad=5,
    )

    ax.set_xlabel(
        f"Mean{feature_units[feature]}",
        labelpad=0,
    )

    ax.set_ylabel(
        f"Difference{feature_units[feature]}",
        labelpad=0,
    )

    # -------------------------------------------------------------------------
    # Grid and spines
    # -------------------------------------------------------------------------

    ax.grid(
        True,
        linestyle=":",
        linewidth=0.5,
        alpha=0.5,
        zorder=0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.tick_params(
        width=0.8,
        length=3,
    )


# =============================================================================
# Shared legend below the complete figure
# =============================================================================

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=3,
    frameon=False,
    handlelength=1.8,
    columnspacing=1.2,
    handletextpad=0.4,
)


# =============================================================================
# Final layout
# =============================================================================

fig.subplots_adjust(
    left=0.095,
    right=0.96,
    bottom=0.17,
    top=0.95,
    wspace=0.3,
)


# =============================================================================
# Save
# =============================================================================

output_file = image_dir / "bland_altman_structural_validation_pp.pdf"

fig.savefig(
    output_file,
)

plt.close(fig)

print("\n" + "=" * 80)
print("PLOT SAVED")
print("=" * 80)

print(f"\n{output_file}")