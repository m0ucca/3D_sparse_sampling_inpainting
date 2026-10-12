
import numpy as np
import pandas as pd
import pingouin as pg
from scipy.stats import f
from pingouin import anova
from pingouin.utils import options

# ============================================================
# Configuration
# ============================================================
CSV_PATH = (
    "/home/rishabh/Desktop/"
    "3D_sparse_sampling_inpainting/results/"
    "results_volume_level.csv"
)

METHODS = ["local", "bspline"]
GT_METHOD = "ground_truth"
ALPHA = 0.05

FEATURES = {
    "nucleus_count": "n_nuclei",
    "total_nucleus_volume": "total_volume",
    "total_surface_area": "total_surface_area",
    "median_nucleus_volume": "median_nucleus_volume",
    "median_nucleus_surface_area": "median_nucleus_surface_area",
}


def calculate_icc_diagnostics(paired, method):
    """Calculate ICC(A,1) and its analytical CI with intermediate values."""

    long_df = (
        paired.rename(
            columns={
                GT_METHOD: "Ground Truth",
                method: "Reconstruction",
            }
        )
        .reset_index()
        .melt(
            id_vars="volume_id",
            value_vars=["Ground Truth", "Reconstruction"],
            var_name="rater",
            value_name="measurement",
        )
    )

    n = long_df["volume_id"].nunique()
    k = long_df["rater"].nunique()

    # Two-way ANOVA, matching Pingouin's implementation.
    old_round = options["round"]
    try:
        options["round"] = None
        aov = anova(
            data=long_df,
            dv="measurement",
            between=["volume_id", "rater"],
            ss_type=2,
        )
    finally:
        options["round"] = old_round

    msb = aov.at[0, "MS"]
    msj = aov.at[1, "MS"]
    mse = aov.at[2, "MS"]

    # ICC(A,1), i.e. ICC(2,1).
    icc = (msb - mse) / (
        msb + (k - 1) * mse + k * (msj - mse) / n
    )

    df1 = n - 1
    df2 = (n - 1) * (k - 1)
    fj = msj / mse

    vn = df2 * (
        k * icc * fj
        + n * (1 + (k - 1) * icc)
        - k * icc
    ) ** 2

    vd = (
        df1 * k**2 * icc**2 * fj**2
        + (
            n * (1 + (k - 1) * icc)
            - k * icc
        ) ** 2
    )

    v = vn / vd

    f2u = f.ppf(1 - ALPHA / 2, n - 1, v)
    f2l = f.ppf(1 - ALPHA / 2, v, n - 1)

    lower = n * (msb - f2u * mse) / (
        f2u * (k * msj + (k * n - k - n) * mse)
        + n * msb
    )

    upper = n * (f2l * msb - mse) / (
        k * msj + (k * n - k - n) * mse
        + n * f2l * msb
    )

    # Verify against Pingouin.
    pg_table = pg.intraclass_corr(
        data=long_df,
        targets="volume_id",
        raters="rater",
        ratings="measurement",
    )

    pg_row = pg_table.loc[
        pg_table["Type"] == "ICC(A,1)"
    ].iloc[0]

    return {
        "n": n,
        "ICC": icc,
        "MSB": msb,
        "MSJ": msj,
        "MSE": mse,
        "MSJ/MSE": fj,
        "v": v,
        "f2u": f2u,
        "f2l": f2l,
        "CI_lower": lower,
        "CI_upper": upper,
        "CI_width": upper - lower,
        "Pingouin_ICC": pg_row["ICC"],
        "Pingouin_CI": str(pg_row["CI95"]),
        "ICC_difference": icc - pg_row["ICC"],
    }


def main():
    df = pd.read_csv(CSV_PATH)

    required = {"volume_id", "method"} | set(FEATURES.values())
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    results = []

    for feature, column in FEATURES.items():
        print("\n" + "=" * 100)
        print(f"FEATURE: {feature}")
        print("=" * 100)

        feature_results = {}

        for method in METHODS:
            subset = df[
                df["method"].isin([GT_METHOD, method])
            ][["volume_id", "method", column]].copy()

            if subset.duplicated(["volume_id", "method"]).any():
                raise ValueError(
                    f"Duplicate volume/method rows for {method}, {feature}"
                )

            paired = subset.pivot(
                index="volume_id",
                columns="method",
                values=column,
            )

            paired = paired[[GT_METHOD, method]].dropna()

            result = calculate_icc_diagnostics(paired, method)
            result["feature"] = feature
            result["method"] = method
            feature_results[method] = result
            results.append(result)

            print(f"\nMETHOD: {method}")
            for key in [
                "n", "ICC", "MSB", "MSJ", "MSE",
                "MSJ/MSE", "v", "f2u", "f2l",
                "CI_lower", "CI_upper", "CI_width",
                "Pingouin_ICC", "Pingouin_CI",
                "ICC_difference",
            ]:
                print(f"{key:20s}: {result[key]}")

        # Direct comparison between methods.
        local = feature_results["local"]
        bspline = feature_results["bspline"]

        print("\nLOCAL minus BSPLINE:")
        for key in [
            "ICC", "MSB", "MSJ", "MSE",
            "MSJ/MSE", "v", "CI_lower",
            "CI_upper", "CI_width",
        ]:
            print(f"{key:20s}: {local[key] - bspline[key]}")

    output = pd.DataFrame(results)
    output_path = "icc_local_vs_bspline_diagnostics.csv"
    output.to_csv(output_path, index=False)

    print("\n" + "=" * 100)
    print(f"Saved detailed results to: {output_path}")
    print("=" * 100)

    print("\nSummary:")
    print(
        output[
            [
                "feature", "method", "ICC",
                "MSJ/MSE", "v", "CI_lower",
                "CI_upper", "CI_width",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
