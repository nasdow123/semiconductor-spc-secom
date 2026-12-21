"""
Phase 1 (Part 2): Outlier Excursion Analysis & Pass/Fail Key Sensor Screening

Builds on data/processed/secom_clean_v1.csv (1,567 wafers x 446 usable sensors):
1. Computes IQR-based outlier rates (overall, Pass, Fail, and Fail/Pass excursion ratio).
2. Runs Mann-Whitney U tests + Benjamini-Hochberg FDR correction across all 446 sensors
   to isolate statistically significant defect-associated sensors without multiple-testing bias.
3. Exports ranked screening tables and publication-ready charts for Phase 2 SPC (Control Charts & Cpk).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "outputs" / "figures"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR-adjusted q-values."""
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked_p = p[order]
    q = ranked_p * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def screen_sensors(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate outlier excursion rates and Pass vs Fail separation per sensor."""
    sensor_cols = [c for c in df.columns if c.startswith("sensor_")]
    fail_mask = df["is_fail"] == 1
    pass_mask = ~fail_mask

    records = []
    for col in sensor_cols:
        s = df[col].values
        s_pass = s[pass_mask]
        s_fail = s[fail_mask]

        # IQR outlier bounds defined on Pass (normal baseline) wafers
        q1, q3 = np.percentile(s_pass, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            out_pass = np.mean((s_pass < lower) | (s_pass > upper)) * 100
            out_fail = np.mean((s_fail < lower) | (s_fail > upper)) * 100
            out_all = np.mean((s < lower) | (s > upper)) * 100
        else:
            out_pass = out_fail = out_all = 0.0

        excursion_ratio = (out_fail + 0.1) / (out_pass + 0.1)

        # Non-parametric Mann-Whitney U test (robust to skewed/heavy-tailed sensors)
        try:
            u_stat, p_val = stats.mannwhitneyu(s_fail, s_pass, alternative="two-sided")
        except ValueError:
            u_stat, p_val = np.nan, 1.0

        # Effect size: standardized mean difference (Cohen's d)
        pooled_std = np.sqrt((np.var(s_pass, ddof=1) + np.var(s_fail, ddof=1)) / 2)
        cohens_d = (np.mean(s_fail) - np.mean(s_pass)) / pooled_std if pooled_std > 0 else 0.0

        records.append({
            "sensor": col,
            "pass_median": float(np.median(s_pass)),
            "fail_median": float(np.median(s_fail)),
            "cohens_d": float(cohens_d),
            "abs_cohens_d": float(abs(cohens_d)),
            "mwu_p_value": float(p_val),
            "outlier_all_pct": float(out_all),
            "outlier_pass_pct": float(out_pass),
            "outlier_fail_pct": float(out_fail),
            "fail_pass_excursion_ratio": float(excursion_ratio),
        })

    res = pd.DataFrame(records)
    res["fdr_q_value"] = benjamini_hochberg(res["mwu_p_value"].values)
    res["neg_log10_p"] = -np.log10(np.clip(res["mwu_p_value"].values, 1e-300, 1.0))
    res = res.sort_values(["mwu_p_value", "abs_cohens_d"], ascending=[True, False]).reset_index(drop=True)
    return res


def plot_top_sensors_ranking(res: pd.DataFrame, top_n: int = 15) -> None:
    """Plot Top N defect-associated sensors by significance and Fail vs Pass outlier rate."""
    sns.set_theme(style="whitegrid")
    top = res.head(top_n).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Left: -log10(p-value)
    colors = ["#E63946" if q < 0.05 else "#457B9D" for q in top["fdr_q_value"]]
    axes[0].barh(top["sensor"], top["neg_log10_p"], color=colors)
    axes[0].axvline(-np.log10(0.05), color="#6C757D", linestyle="--", linewidth=1.2, label="p = 0.05")
    axes[0].set_title(f"Top {top_n} Defect-Associated Sensors (Mann-Whitney U)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("-log10(p-value)  [Red = FDR q < 0.05]")
    axes[0].legend(loc="lower right")

    # Right: Pass vs Fail IQR outlier excursion rate
    y_pos = np.arange(len(top))
    bar_h = 0.38
    axes[1].barh(y_pos + bar_h / 2, top["outlier_fail_pct"], height=bar_h, color="#E63946", label="Fail Wafers")
    axes[1].barh(y_pos - bar_h / 2, top["outlier_pass_pct"], height=bar_h, color="#2E86AB", label="Pass Wafers")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top["sensor"])
    axes[1].set_title("IQR Outlier Excursion Rate: Fail vs Pass (%)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Outlier Rate (%) based on Pass Baseline IQR")
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_top_defect_sensors_ranking.png", dpi=150)
    plt.close()


def plot_top6_distributions(df: pd.DataFrame, res: pd.DataFrame) -> None:
    """Plot Pass vs Fail distributions for the Top 6 defect-driving candidate sensors."""
    sns.set_theme(style="whitegrid")
    top6 = res.head(6)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    plot_df = df.copy()
    plot_df["Status"] = np.where(plot_df["is_fail"] == 1, "Fail", "Pass")

    for ax, (_, row) in zip(axes, top6.iterrows()):
        sensor = row["sensor"]
        q_val = row["fdr_q_value"]
        d_val = row["cohens_d"]

        # Clip extreme 1st-99th percentiles for visual readability
        lo, hi = np.percentile(plot_df[sensor], [1, 99])
        sub = plot_df[(plot_df[sensor] >= lo) & (plot_df[sensor] <= hi)]

        sns.boxplot(
            data=sub,
            x="Status",
            y=sensor,
            hue="Status",
            order=["Pass", "Fail"],
            hue_order=["Pass", "Fail"],
            palette={"Pass": "#2E86AB", "Fail": "#E63946"},
            width=0.5,
            fliersize=2.5,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{sensor} (q={q_val:.4f}, d={d_val:+.2f})", fontsize=11, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("Sensor Reading (1-99% clipped)")

    fig.suptitle("Top 6 Candidate Defect-Driving Sensors: Pass vs Fail Distributions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_top6_sensor_distributions.png", dpi=150)
    plt.close()


def main() -> None:
    clean_path = PROCESSED_DIR / "secom_clean_v1.csv"
    df = pd.read_csv(clean_path)

    res = screen_sensors(df)
    res.to_csv(PROCESSED_DIR / "sensor_screening_results.csv", index=False)
    res.head(20).to_csv(PROCESSED_DIR / "top20_candidate_sensors.csv", index=False)

    plot_top_sensors_ranking(res, top_n=15)
    plot_top6_distributions(df, res)

    n_p05 = int((res["mwu_p_value"] < 0.05).sum())
    n_fdr05 = int((res["fdr_q_value"] < 0.05).sum())
    n_fdr10 = int((res["fdr_q_value"] < 0.10).sum())
    avg_out_pass = res["outlier_pass_pct"].mean()
    avg_out_fail = res["outlier_fail_pct"].mean()

    print("=== Phase 1 (Part 2): Outlier & Key Sensor Screening Summary ===")
    print(f"Screened Sensors       : {len(res)}")
    print(f"Significant (p < 0.05) : {n_p05}")
    print(f"FDR Significant (q<0.05): {n_fdr05}  (q<0.10: {n_fdr10})")
    print(f"Mean IQR Outlier Rate  : Pass {avg_out_pass:.2f}% vs Fail {avg_out_fail:.2f}%")
    print("\nTop 10 Defect-Associated Candidate Sensors:")
    cols = ["sensor", "mwu_p_value", "fdr_q_value", "cohens_d", "outlier_pass_pct", "outlier_fail_pct"]
    print(res[cols].head(10).to_string(index=False))
    print("\nSaved tables  : data/processed/sensor_screening_results.csv, top20_candidate_sensors.csv")
    print("Saved figures : outputs/figures/03_top_defect_sensors_ranking.png, 04_top6_sensor_distributions.png")


if __name__ == "__main__":
    main()
