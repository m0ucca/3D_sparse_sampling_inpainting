import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ==========================================================
# LOAD DATA
# ==========================================================
overlap=10
df_interp = pd.read_parquet(
    f"results_interpolation_overlap_{overlap}.parquet"
)

df_local = pd.read_parquet(
    f"results_model_local_overlap_{overlap}.parquet"
)

df_global = pd.read_parquet(
    f"results_model_global_overlap_{overlap}.parquet"
)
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
plt.rcParams.update({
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
})

# ==========================================================
# COLORS
# ==========================================================
colors = [
    "#B0B0B0",   # Interpolation
    "#4C72B0",   # DenseNet
    "#55A868"    # DenseNet+Global
]

# ==========================================================
# METRIC CONFIGURATION
# ==========================================================
metrics = [
    ["psnr_h", "psnr_e", "psnr_mean"],
    ["ssim_h", "ssim_e", "ssim_mean"],
    ["hfen_h", "hfen_e", "hfen_mean"]
]

row_titles = [
    r"3D PSNR (dB)",
    r"3D SSIM (A.U.)",
    r"3D HFEN (A.U.)"
]

col_titles = [
    r"H channel",
    r"E channel",
    r"Mean"
]

# ==========================================================
# FIGURE
# ==========================================================
fig, axes = plt.subplots(
    3,
    3,
    figsize=(5.75, 6.5),
    constrained_layout=True
)

# ==========================================================
# CREATE SUBPLOTS
# ==========================================================
for i in range(3):
    for j in range(3):

        ax = axes[i, j]

        metric_name = metrics[i][j]

        data = [
            df_interp[metric_name],
            df_local[metric_name],
            df_global[metric_name]
        ]

        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.6,
            showfliers=True,
            medianprops=dict(color="red", linewidth=1.3),
            whiskerprops=dict(linewidth=1.0),
            capprops=dict(linewidth=1.0),
            boxprops=dict(linewidth=1.0),

            flierprops=dict(
            marker='x',
            markersize=4,
            markeredgecolor='black',
            linestyle='none',
            alpha=0.3
            ),
        )

        # box colors
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.3
        )

        ax.set_xticks([1, 2, 3])

        ax.set_xticklabels(
            [
                "Interpolation",
                "DenseUNet",
                "DenseUNet+\nGlobal"
            ],
            rotation=35
        )

        if i == 0:
            ax.set_title(col_titles[j])

        if j == 0:
            ax.set_ylabel(row_titles[i])

# ==========================================================
# SAVE
# ==========================================================

plt.savefig(
    image_dir / f"boxplots_overlap_{overlap}.pdf",
    bbox_inches="tight"
)

from scipy.stats import wilcoxon, norm
import pingouin as pg
import numpy as np

# ==========================================================
# Metrics
# ==========================================================
metrics = [
    ["psnr_h", "psnr_e", "psnr_mean"],
    ["ssim_h", "ssim_e", "ssim_mean"],
    ["hfen_h", "hfen_e", "hfen_mean"]
]
# ==========================================================
# Run tests
# ==========================================================
# Number of paired samples
N = len(df_global)
results = []
print(
    f"{'Metric':<12}"
    f"{'Mean Δ':>12}"
    f"{'Std Δ':>12}"
    f"{'Median Δ':>12}"
    f"{'W':>12}"
    f"{'p-value':>15}"
    f"{'r':>10}"
    f"{'RBC':>10}"
)

print("-"*105)

for i in range(3):
    for j in range(3):

        metric_name = metrics[i][j]

        x_global = df_global[metric_name]
        x_local = df_local[metric_name]

        # Differences
        diff = x_global - x_local

        # Wilcoxon signed-rank test (two-sided)
        stat, p = wilcoxon(
            x_global,
            x_local,
            alternative="two-sided"
        )

        # Effect size r = |Z| / sqrt(N)
        z = abs(norm.ppf(p / 2))
        r = z / np.sqrt(N)

        # Rank-biserial correlation
        res = pg.wilcoxon(
            x_global,
            x_local,
            alternative="two-sided"
        )

        rbc = res["RBC"].iloc[0]
        results.append(
            {
                "Metric": metric_name,
                "Mean Δ": diff.mean(),
                "Std Δ": diff.std(),
                "Median Δ": diff.median(),
                "W": stat,
                "p-value": p,
                "r": r,
                "RBC": rbc
            }
        )


        print(
            f"{metric_name:<12}"
            f"{diff.mean():12.5f}"
            f"{diff.std():12.5f}"
            f"{diff.median():12.5f}"
            f"{stat:12.1f}"
            f"{p:15.3e}"
            f"{r:10.3f}"
            f"{rbc:10.3f}"
        )
results_df = pd.DataFrame(results)
results_df.to_csv(
    results_dir / f"wilcoxon_results_overlap_{overlap}.csv",
    index=False
)
plt.show(block=True)
