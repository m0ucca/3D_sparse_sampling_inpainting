import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Patch

# ==========================================================
# LOAD DATA
# ==========================================================

df_global_0 = pd.read_parquet("results_model_global_overlap_0.parquet")
df_global_10 = pd.read_parquet("results_model_global_overlap_10.parquet")
df_global_25 = pd.read_parquet("results_model_global_overlap_25.parquet")

# Interpolation results (identical for all overlaps)
df_interp = pd.read_parquet("results_interpolation_overlap_10.parquet")

# ==========================================================
# OUTPUT DIRECTORY
# ==========================================================

image_dir = Path("/home/rishabh/Desktop/3D_sparse_sampling_inpainting/images")
image_dir.mkdir(exist_ok=True)

# ==========================================================
# MATPLOTLIB + LATEX SETTINGS
# ==========================================================

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"""
        \usepackage{amsmath}
        \usepackage{newpxtext,newpxmath}
        \DeclareRobustCommand{\bfseries}{\fontseries{b}\selectfont}
    """,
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
})
# ==========================================================
# COLORS
# ==========================================================

colors = [
    "#D3D3D3",  # 0
    "#4E79A7",  # 10
    "#2E8B57"   # 15
]

labels = [
    "0\\%",
    "10\\%",
    "25\\%"
]

# ==========================================================
# METRIC CONFIGURATION
# ==========================================================
metrics = {
    r"3D PSNR (dB) $\uparrow$": [
        "psnr_h",
        "psnr_e",
        "psnr_mean"
    ],
    r"3D SSIM (A.U.) $\uparrow$": [
        "ssim_h",
        "ssim_e",
        "ssim_mean"
    ],
    r"3D HFEN (A.U.)$\downarrow$": [
        "hfen_h",
        "hfen_e",
        "hfen_mean"
    ]
}

group_labels = [
    "H",
    "E",
    "Mean"
]

# ==========================================================
# HELPER FUNCTION
# ==========================================================

def get_means(metric):

    return [
        df_global_0[metric].mean(),
        df_global_10[metric].mean(),
        df_global_25[metric].mean(),
    ]

# ==========================================================
# CREATE FIGURE
# ==========================================================
cm = 1 / 2.54
fig = plt.figure(
    figsize=(14.6979 * cm, 8.0 * cm),
    constrained_layout=False
)
plt.subplots_adjust(
    left=0.065,
    right=1,
    top=0.935,
    bottom=0.12,
    wspace=0.3,
    hspace=0.35
)

gs = fig.add_gridspec(
    2,
    3,
    height_ratios=[1.0, 0.28],
    hspace=0.5
)

# ==========================================================
# HORIZONTAL BAR CHARTS
# ==========================================================

for col, (title, metric_names) in enumerate(metrics.items()):

    ax = fig.add_subplot(gs[0, col])

    y = np.arange(len(group_labels)) * 1
    height = 0.225

    values = np.array([
        get_means(metric)
        for metric in metric_names
    ])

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
            label=labels[i]
        )

        for g, bar in enumerate(bars):

            value = values[g, i]

            if "HFEN" in title:
                best = np.argmin(values[g])
            else:
                best = np.argmax(values[g])



            offset = 0.01 * (xmax - xmin)

            is_best = (i == best)

            text = f"{value:.3f}"

            if is_best:
                text = r"{\bfseries " + text + "}"

            ax.text(
                value + offset,
                bar.get_y() + bar.get_height()/2+0.025,
                text,
                va="center",
                ha="left",
                fontsize=8
            )
    ax.set_title(title)

    ax.set_yticks(y)
    ax.set_yticklabels(group_labels)
    ax.tick_params(axis="y", pad=1)
    ax.invert_yaxis()

    ax.grid(
        axis="x",
        linestyle=":",
        linewidth=0.5,
        alpha=0.4
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.legend(
    labels,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, -0.045)
)

# ==========================================================
# HORIZONTAL INFERENCE TIME
# ==========================================================

ax = fig.add_subplot(gs[1, :])

times = [141, 184, 312]
overlaps = ["0\\%", "10\\%", "25\\%"]

y = np.arange(len(overlaps)) 

bars = ax.barh(
    y,
    times,
    height=0.9,
    color=[
        colors[0],
        colors[1],
        colors[2]
    ]
)

best = np.argmin(times)

xmin = min(times)
xmax = max(times)
offset = 9.7
margin = 0.12 * (xmax - xmin)
ax.set_xlim(xmin - margin, xmax + offset)

for i, bar in enumerate(bars):
    left = ax.get_xlim()[0]

    offset = 0.01 * (xmax - xmin)-1.25
    is_best = (i == best)

    text = f"{times[i]} s"

    if is_best:
        text = r"{\bfseries " + text + "}"

    ax.text(
        times[i] + offset,
        bar.get_y() + bar.get_height()/2+0.1,
        text,
        va="center",
        ha="left",
        fontsize=8
    )

ax.set_title(r"Inference Time (s) $\downarrow$")

ax.set_yticks(y)
ax.set_yticklabels(overlaps)
ax.tick_params(axis="y", pad=5)
ax.invert_yaxis()

ax.grid(
    axis="x",
    linestyle=":",
    linewidth=0.5,
    alpha=0.4
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
# ==========================================================
# SAVE
# ==========================================================

plt.savefig(
    image_dir / "overlap_summary.pdf",
    dpi=300,
)

plt.show()
# ==========================================================
# OUTPUT DIRECTORY
# ==========================================================

image_dir = Path(
    "/home/rishabh/Desktop/3D_sparse_sampling_inpainting/images"
)
image_dir.mkdir(exist_ok=True)

# ==========================================================
# MATPLOTLIB SETTINGS
# ==========================================================

plt.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"""
    \usepackage{amsmath}
    \usepackage{newpxtext,newpxmath}
    \DeclareRobustCommand{\bfseries}{\fontseries{b}\selectfont}
    """,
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
})

# ==========================================================
# COLORS = OVERLAP
# ==========================================================

colors = [
    "#D3D3D3",   # 0 %
    "#4E79A7",   # 10 %
    "#2E8B57",   # 25 %
]

overlap_labels = [
    "0\\%",
    "10\\%",
    "25\\%"
]

# ==========================================================
# DATA
# ==========================================================

dfs = [
    df_global_0,
    df_global_10,
    df_global_25
]

metrics = [
    ["psnr_h", "psnr_e", "psnr_mean"],
    ["ssim_h", "ssim_e", "ssim_mean"],
    ["hfen_h", "hfen_e", "hfen_mean"]
]

row_titles = [
    r"3D PSNR (dB) $\uparrow$",
    r"3D SSIM (A.U.) $\uparrow$",
    r"3D HFEN (A.U.) $\downarrow$"
]

group_labels = [
    "H",
    "E",
    "Mean"
]

# ==========================================================
# FIGURE
# ==========================================================

cm = 1 / 2.54

fig, axes = plt.subplots(
    1,
    3,
    figsize=(14.6979 * cm, 8.0 * cm),
    constrained_layout=False
)

plt.subplots_adjust(
    left=0.075,
    right=0.995,
    bottom=0.22,
    top=0.91,
    wspace=0.38
)

# ==========================================================
# CREATE BOXPLOTS
# ==========================================================

for metric_idx, metric_row in enumerate(metrics):

    ax = axes[metric_idx]

    data = []
    positions = []

    # ------------------------------------------------------
    # Each group = H / E / Mean
    # Within each group = 0 / 10 / 25 % overlap
    # ------------------------------------------------------

    for group_idx, metric in enumerate(metric_row):

        center = group_idx * 4 + 2

        for overlap_idx, df in enumerate(dfs):

            data.append(
                df[metric].dropna().values
            )

            positions.append(
                center + (overlap_idx - 1) * 0.85
            )

    # ------------------------------------------------------
    # Alternating background
    # ------------------------------------------------------

    ax.axvspan(
        0.5,
        3.5,
        color="#F5F5F5",
        zorder=0
    )

    ax.axvspan(
        4.5,
        7.5,
        color="white",
        zorder=0
    )

    ax.axvspan(
        8.5,
        11.5,
        color="#F5F5F5",
        zorder=0
    )

    # ------------------------------------------------------
    # BOXPLOT
    # ------------------------------------------------------

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=0.65,
        patch_artist=True,
        showfliers=True,

        medianprops=dict(
            color="black",
            linewidth=1.2
        ),

        whiskerprops=dict(
            linewidth=0.9
        ),

        capprops=dict(
            linewidth=0.9
        ),

        boxprops=dict(
            linewidth=0.9
        ),

        flierprops=dict(
            marker="+",
            markersize=3,
            markerfacecolor="black",
            markeredgecolor="black",
            alpha=0.3
        )
    )

    # ------------------------------------------------------
    # COLOR BOXES BY OVERLAP
    # ------------------------------------------------------

    for k, patch in enumerate(bp["boxes"]):

        overlap_idx = k % 3

        patch.set_facecolor(
            colors[overlap_idx]
        )

    # ------------------------------------------------------
    # X AXIS
    # ------------------------------------------------------

    ax.set_xticks([2, 6, 10])

    ax.set_xticklabels(
        group_labels
    )

    ax.set_xlim(
        0.5,
        11.5
    )

    # ------------------------------------------------------
    # Y AXIS
    # ------------------------------------------------------

    all_values = []

    for metric in metric_row:

        for df in dfs:

            all_values.extend(
                df[metric].dropna().values
            )

    ymin = min(all_values)
    ymax = max(all_values)

    margin = 0.05 * (ymax - ymin)

    ax.set_ylim(
        ymin - margin,
        ymax + margin
    )

    if "ssim" in metric_row[0]:

        ax.yaxis.set_major_formatter(
            FormatStrFormatter("%.2f")
        )

    # ------------------------------------------------------
    # GRID
    # ------------------------------------------------------

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.5,
        alpha=0.4
    )

    ax.set_axisbelow(True)

    # ------------------------------------------------------
    # SPINES
    # ------------------------------------------------------

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ------------------------------------------------------
    # TITLE / LABEL
    # ------------------------------------------------------

    ax.set_title(
        row_titles[metric_idx],
        pad=6
    )

# ==========================================================
# LEGEND
# ==========================================================

legend_handles = [
    Patch(
        facecolor=colors[0],
        edgecolor="black",
        label="0\\%"
    ),
    Patch(
        facecolor=colors[1],
        edgecolor="black",
        label="10\\%"
    ),
    Patch(
        facecolor=colors[2],
        edgecolor="black",
        label="25\\%"
    )
]

fig.legend(
    handles=legend_handles,
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.5, 0.045)
)

# ==========================================================
# SAVE
# ==========================================================

plt.savefig(
    image_dir / "boxplots_global_overlap.pdf",
    dpi=300,
    bbox_inches="tight"
)

plt.show()