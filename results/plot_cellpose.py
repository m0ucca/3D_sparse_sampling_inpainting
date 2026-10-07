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

results_dir = Path(__file__).resolve().parent
repo_dir = results_dir.parent

image_dir = repo_dir / "images"
image_dir.mkdir(parents=True, exist_ok=True)

input_file = results_dir / "structural_validation_all_volumes.csv"


# =============================================================================
# Plot / LaTeX style
# =============================================================================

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
    "local": "#4E79A7",
    "global": "#2E8B57",
    "bspline": "#A6A6A6",
}


# Only the three primary structural descriptors are used.
features = [
    "nucleus_count",
    "median_nucleus_volume",
    "median_nucleus_surface_area",
]

feature_labels = {
    "nucleus_count": "Nucleus Count",
    "median_nucleus_volume": "Median Nucleus\nVolume",
    "median_nucleus_surface_area": "Median Nucleus\nSurface Area",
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
        # ICC
        # ---------------------------------------------------------------------

        icc_values = subset["ICC_2_1"].dropna().unique()

        if len(icc_values) != 1:
            raise ValueError(
                f"Could not uniquely identify ICC(2,1) for "
                f"{method} / {feature}."
            )

        icc = float(icc_values[0])

        ci_lower_values = (
            subset["ICC_2_1_CI95_lower"]
            .dropna()
            .unique()
        )

        ci_upper_values = (
            subset["ICC_2_1_CI95_upper"]
            .dropna()
            .unique()
        )

        if len(ci_lower_values) != 1 or len(ci_upper_values) != 1:
            raise ValueError(
                f"Could not uniquely identify ICC confidence interval "
                f"for {method} / {feature}."
            )

        ci_lower = float(ci_lower_values[0])
        ci_upper = float(ci_upper_values[0])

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
            "icc": icc,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "bias": bias,
            "loa_lower": loa_lower,
            "loa_upper": loa_upper,
        }




# =============================================================================
# Print ICC table
# =============================================================================

print("\n" + "=" * 80)
print("ICC(2,1) TABLE")
print("=" * 80)

print("\nPublication-ready LaTeX table:\n")

print(r"\begin{table}[t]")
print(r"\centering")
print(r"\small")
print(r"\setlength{\tabcolsep}{4pt}")
print(
    r"\caption[Structural Agreement Between Reconstructed and Ground-Truth Volumes]"
)
print(
    r"{Structural agreement between the reconstructed and corresponding "
    r"ground-truth volumes based on 18 test volumes. Reported are the "
    r"intraclass correlation coefficient ICC(2,1) and its 95\% confidence "
    r"interval for three primary structural descriptors. Higher ICC values "
    r"indicate better agreement. Best values are highlighted in bold.}"
)
print(r"\label{tab:structural_validation_icc}")

print(r"\begin{tabular}{lccc}")
print(r"\toprule")

print(
    r"\textbf{Structural Descriptor} & "
    r"\textbf{B-Spline} & "
    r"\textbf{DenseUNet} & "
    r"\textbf{DenseUNet+Global} \\"
)

print(r"\midrule")

for feature_idx, feature in enumerate(features):

    # Determine the best ICC for this feature.
    iccs = {
        method: summary[feature][method]["icc"]
        for method in method_order
    }

    best_method = max(iccs, key=iccs.get)

    row_values = []

    for method in method_order:

        stats = summary[feature][method]

        icc = stats["icc"]
        ci_lower = stats["ci_lower"]
        ci_upper = stats["ci_upper"]

        # ICC on first line, 95% CI directly underneath.
        if method == best_method:
            value = (
                rf"\makecell{{\textbf{{{icc:.4f}}}\\[-2pt]"
                rf"{{\scriptsize [{ci_lower:.4f}, {ci_upper:.4f}]}}}}"
            )
        else:
            value = (
                rf"\makecell{{{icc:.4f}\\[-2pt]"
                rf"{{\scriptsize [{ci_lower:.4f}, {ci_upper:.4f}]}}}}"
            )

        row_values.append(value)

    print(
        f"{feature_labels[feature]} & "
        + " & ".join(row_values)
        + r" \\"
    )

    if feature_idx < len(features) - 1:
        print(r"\addlinespace")

print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\end{table}")



# =============================================================================
# Print Bland–Altman statistics for checking
# =============================================================================

print("\n" + "=" * 80)
print("BLAND–ALTMAN SUMMARY")
print("=" * 80)

for feature in features:

    print(f"\n{feature_labels[feature]}")

    for method in method_order:

        stats = summary[feature][method]

        print(
            f"  {method_labels[method]:18s} "
            f"Bias = {stats['bias']:.4f}, "
            f"LoA = [{stats['loa_lower']:.4f}, "
            f"{stats['loa_upper']:.4f}]"
        )


# =============================================================================
# Bland–Altman plots
# =============================================================================

fig, axes = plt.subplots(
    1,
    3,
    figsize=(5.75, 3.3),
)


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
    bbox_to_anchor=(0.5, 0.000),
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
    left=0.12,
    right=1,
    bottom=0.2,
    top=0.88,
    wspace=0.4,
)


# =============================================================================
# Save
# =============================================================================

output_file = image_dir / "bland_altman_structural_validation.pdf"

fig.savefig(
    output_file,
)

plt.close(fig)

print("\n" + "=" * 80)
print("PLOT SAVED")
print("=" * 80)

print(f"\n{output_file}")