import pandas as pd
from scipy.stats import wilcoxon, shapiro
from scipy.stats import rankdata
from scipy.stats import mannwhitneyu

# ==========================================================
# LOAD DATA
# ==========================================================

overlap = 10

df_local = pd.read_parquet(
    f"results_model_local_val_500_overlap_{overlap}.parquet"
)

df_global = pd.read_parquet(
    f"results_model_global_overlap_{overlap}.parquet"
)


# ==========================================================
# METRICS
# ==========================================================

metrics = [
    "psnr_h", "psnr_e", "psnr_mean",
    "ssim_h", "ssim_e", "ssim_mean",
    "hfen_h", "hfen_e", "hfen_mean"
]


# ==========================================================
# CREATE IDS
# ==========================================================

def add_ids(df):

    df["main_volume"] = df["volume_id"].str.replace(
        r"_subvol_\d+$",
        "",
        regex=True
    )

    df["patient"] = (
        df["main_volume"]
        .str.extract(r"([cC]\d+)", expand=False)
        .str.upper()
    )

    return df


df_local = add_ids(df_local)
df_global = add_ids(df_global)
# ==========================================================
# SUBVOLUME COMPARISON
# ==========================================================

# Match identical subvolumes
common_subvolumes = (
    df_local["volume_id"]
    .isin(df_global["volume_id"])
)

df_local_sub = (
    df_local[df_local["volume_id"].isin(df_global["volume_id"])]
    .set_index("volume_id")
)

df_global_sub = (
    df_global[df_global["volume_id"].isin(df_local["volume_id"])]
    .set_index("volume_id")
)

# Ensure identical order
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
        # HFEN: lower is better
        better_mask = df_global_sub[metric] < df_local_sub[metric]
        worse_mask = df_global_sub[metric] > df_local_sub[metric]
    else:
        # PSNR/SSIM: higher is better 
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

    # name of the worst subvolume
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

local_patient = (
    df_local
    .groupby("patient")[metrics]
    .mean()
)

global_patient = (
    df_global
    .groupby("patient")[metrics]
    .mean()
)



# ==========================================================
# MATCH PATIENTS
# ==========================================================

common_patients = (
    local_patient.index
    .intersection(global_patient.index)
)


local_patient = local_patient.loc[common_patients]
global_patient = global_patient.loc[common_patients]


print("======================================")
print("Patients used:", len(common_patients))
print(common_patients.tolist())
print("======================================")



# ==========================================================
# WILCOXON + RBC
# ==========================================================

results = []


print("\nWilcoxon Signed-Rank Test")
print("="*110)

print(
    f"{'Metric':15s}"
    f"{'Median diff':>14s}"
    f"{'Mean diff':>14s}"
    f"{'W':>12s}"
    f"{'Wilcoxon p':>15s}"
    f"{'RBC':>10s}"
    f"{'MW p':>15s}"
    f"{'Shapiro p':>15s}"
)

print("-"*110)



for metric in metrics:

    local = local_patient[metric]
    global_ = global_patient[metric]

    # all paired differences
    diff_all = global_ - local

    # Wilcoxon
    W, p = wilcoxon(
        global_,
        local,
        alternative="two-sided"
    )

    # remove zeros for RBC
    diff = diff_all[diff_all != 0]

    n = len(diff)

    ranks = rankdata(abs(diff))

    W_plus = ranks[diff.values > 0].sum()
    W_minus = ranks[diff.values < 0].sum()

    rbc = (W_plus - W_minus) / (W_plus + W_minus)

    shapiro_p = shapiro(diff_all).pvalue
    # ======================================================
    # UNPAIRED TEST (Mann-Whitney U)
    # ======================================================

    U, p_unpaired = mannwhitneyu(
        global_,
        local,
        alternative="two-sided"
    )

    print(
        f"{metric:15s}"
        f"{diff_all.median():14.6f}"
        f"{diff_all.mean():14.6f}"
        f"{W:12.3f}"
        f"{p:15.3e}"
        f"{rbc:12.3f}"
        f"{p_unpaired:15.3e}"
        f"{shapiro_p:15.3e}"
    )


    results.append(
        {
            "metric": metric,
            "n_patients": len(common_patients),
            "median_difference": diff_all.median(),
            "mean_difference": diff_all.mean(),
            "wilcoxon_W": W,
            "p_value": p,
            "RBC": rbc,
            "shapiro_difference_p": shapiro_p
        }
    )



# ==========================================================
# SAVE RESULTS
# ==========================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "wilcoxon_patient_level_results.csv",
    index=False
)


print("\nSaved:")
print("wilcoxon_patient_level_results.csv")