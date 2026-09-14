"""
Patient-Level Statistical Comparison
-------------------------------------
Compares Local and Global reconstruction models at subvolume and
patient level using reconstruction quality metrics and statistical tests.

Input:
- Parquet files containing per-subvolume evaluation metrics for the
  Local and Global models.

Output:
- Subvolume-level comparison of Global versus Local performance.
- Patient-level aggregated metrics.
- Wilcoxon signed-rank test results.
- Rank-biserial correlation (RBC).
- Mann-Whitney U test results.
- Shapiro-Wilk normality test results.
- 95% bootstrap confidence intervals for the median paired difference.
- Statistical results saved as a CSV file.

Usage:
python cal.py
"""

import numpy as np
import pandas as pd
from scipy.stats import bootstrap, mannwhitneyu, rankdata, shapiro, wilcoxon

# ==========================================================
# LOAD DATA
# ==========================================================

overlap = 10

df_local = pd.read_parquet(f"results_model_local_val_500_overlap_{overlap}.parquet")

df_global = pd.read_parquet(f"results_model_global_overlap_{overlap}.parquet")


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
# CREATE IDS
# ==========================================================


def add_ids(df):
    """Add main-volume and patient identifiers derived from volume IDs."""

    df["main_volume"] = df["volume_id"].str.replace(r"_subvol_\d+$", "", regex=True)

    df["patient"] = (
        df["main_volume"].str.extract(r"([cC]\d+)", expand=False).str.upper()
    )

    return df


df_local = add_ids(df_local)
df_global = add_ids(df_global)


# ==========================================================
# SUBVOLUME COMPARISON
# ==========================================================

# Match subvolumes that are available for both reconstruction methods.
common_subvolumes = df_local["volume_id"].isin(df_global["volume_id"])

df_local_sub = df_local[df_local["volume_id"].isin(df_global["volume_id"])].set_index(
    "volume_id"
)

df_global_sub = df_global[df_global["volume_id"].isin(df_local["volume_id"])].set_index(
    "volume_id"
)

# Ensure that corresponding subvolumes have the same ordering.
df_local_sub = df_local_sub.sort_index()
df_global_sub = df_global_sub.loc[df_local_sub.index]

print("\n======================================")
print(f"Subvolumes compared: {len(df_local_sub)}")
print("======================================")

print("\nGlobal model better on subvolumes:")
print("-" * 60)

n = len(df_local_sub)

for metric in metrics:
    if "hfen" in metric:
        # HFEN is better when its value is lower.
        better_mask = df_global_sub[metric] < df_local_sub[metric]
        worse_mask = df_global_sub[metric] > df_local_sub[metric]
    else:
        # PSNR and SSIM are better when their values are higher.
        better_mask = df_global_sub[metric] > df_local_sub[metric]
        worse_mask = df_global_sub[metric] < df_local_sub[metric]

    better = better_mask.sum()
    worse = worse_mask.sum()
    equal = (~(better_mask | worse_mask)).sum()

    print(
        f"{metric:15s} "
        f"better: {better:5d} ({100*better/n:6.2f}%)   "
        f"worse: {worse:5d} ({100*worse/n:6.2f}%)   "
        f"equal: {equal:5d}"
    )

    # Report subvolumes where the Global model performs worse.
    if worse > 0:
        print("  Subvolumes where GLOBAL is worse:")

        for name in df_global_sub.index[worse_mask]:
            local_value = df_local_sub.loc[name, metric]
            global_value = df_global_sub.loc[name, metric]

            if "hfen" in metric:
                diff = global_value - local_value
            else:
                diff = local_value - global_value

            print(
                f"    {name}: "
                f"Local={local_value:.6f}, "
                f"Global={global_value:.6f}, "
                f"Difference={diff:.6f}"
            )


# ==========================================================
# AVERAGE SUBVOLUMES PER PATIENT
# ==========================================================

# Aggregate subvolume-level metrics to obtain one value per patient.
local_patient = df_local.groupby("patient")[metrics].mean()

global_patient = df_global.groupby("patient")[metrics].mean()


# ==========================================================
# MATCH PATIENTS
# ==========================================================

common_patients = local_patient.index.intersection(global_patient.index)

# Retain only patients evaluated by both models.
local_patient = local_patient.loc[common_patients]
global_patient = global_patient.loc[common_patients]

print("======================================")
print("Patients used:", len(common_patients))
print(common_patients.tolist())
print("======================================")


# ==========================================================
# WILCOXON + RBC + BOOTSTRAP CI
# ==========================================================

results = []

print("\nStatistical Tests & Bootstrap CI")
print("=" * 140)

print(
    f"{'Metric':15s}"
    f"{'Median diff':>14s}"
    f"{'Mean diff':>14s}"
    f"{'95% CI (Median)':>22s}"
    f"{'W':>10s}"
    f"{'Wilcox p':>12s}"
    f"{'RBC':>10s}"
    f"{'MW p':>12s}"
    f"{'Shapiro p':>12s}"
)

print("-" * 140)

for metric in metrics:
    local = local_patient[metric]
    global_ = global_patient[metric]

    # Calculate paired Global - Local differences for all patients.
    diff_all = global_ - local

    # Test whether the paired differences are systematically different
    # from zero using the two-sided Wilcoxon signed-rank test.
    W, p = wilcoxon(global_, local, alternative="two-sided")

    # Calculate the rank-biserial correlation from the non-zero differences.
    diff = diff_all[diff_all != 0]
    n = len(diff)

    if n > 0:
        ranks = rankdata(abs(diff))
        W_plus = ranks[diff.values > 0].sum()
        W_minus = ranks[diff.values < 0].sum()
        rbc = (W_plus - W_minus) / (W_plus + W_minus)
    else:
        rbc = 0.0

    # Test the normality of the paired differences.
    shapiro_p = shapiro(diff_all).pvalue

    # Perform an additional unpaired Mann-Whitney U test.
    U, p_unpaired = mannwhitneyu(global_, local, alternative="two-sided")

    # ------------------------------------------------------
    # BOOTSTRAP 95% CI FOR MEDIAN DIFFERENCE
    # ------------------------------------------------------
    # Estimate a confidence interval for the median paired difference.
    boot_res = bootstrap(
        (diff_all,), np.median, confidence_level=0.95, random_state=42, method="BCa"
    )

    ci_low = boot_res.confidence_interval.low
    ci_high = boot_res.confidence_interval.high

    # Format the confidence interval for the printed summary.
    ci_str = f"[{ci_low:>7.6f}, {ci_high:>7.6f}]"

    print(
        f"{metric:15s}"
        f"{diff_all.median():14.6f}"
        f"{diff_all.mean():14.6f}"
        f"{ci_str:>22s}"
        f"{W:10.3f}"
        f"{p:12.3e}"
        f"{rbc:10.3f}"
        f"{p_unpaired:12.3e}"
        f"{shapiro_p:12.3e}"
    )

    results.append(
        {
            "metric": metric,
            "n_patients": len(common_patients),
            "median_difference": diff_all.median(),
            "mean_difference": diff_all.mean(),
            "median_diff_95CI_low": ci_low,
            "median_diff_95CI_high": ci_high,
            "wilcoxon_W": W,
            "p_value": p,
            "RBC": rbc,
            "shapiro_difference_p": shapiro_p,
        }
    )


# ==========================================================
# SAVE RESULTS
# ==========================================================

results_df = pd.DataFrame(results)

results_df.to_csv("statistical_patient_level_results.csv", index=False)

print("\nSaved:")
print("statistical_patient_level_results.csv")
