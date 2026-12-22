"""
Phase 2: Statistical Process Control (SPC) Charts & Process Capability (Cp / Cpk)

Builds on Phase 1 outputs:
- data/processed/secom_clean_v1.csv (1,567 wafers x 446 usable sensors)
- data/processed/sensor_screening_results.csv (25 FDR-significant sensors, q < 0.05)

Implements semiconductor manufacturing SPC analytics:
1. Chronological I-MR (Individuals & Moving Range) Control Charts calibrated on Pass baseline.
2. Western Electric (WE) Run Rules (Rules 1-4) violation detection & Fail vs Pass alarm lift.
3. Rational Subgroup (n = 5 wafers) X-bar & R Control Charts for lot-level drift detection.
4. Process Capability (Cp, Cpk, Pp, Ppk) using symmetric Pass-baseline target specification limits
   (Target = mu_pass, USL/LSL = mu_pass +/- 4*sigma_within, setting short-term baseline Cp = 1.33),
   quantifying long-term Ppk degradation and Out-of-Spec (OOS) jump between Pass and Fail wafers.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "outputs" / "figures"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Standard SPC constants
D2_N2 = 1.128      # Moving range (n = 2) -> sigma_within = MR_bar / d2
D4_N2 = 3.267      # UCL_MR = D4 * MR_bar
A2_N5 = 0.577      # X-bar chart (n = 5)
D3_N5 = 0.000      # R chart LCL (n = 5)
D4_N5 = 2.114      # R chart UCL (n = 5)


def detect_western_electric_rules(values: np.ndarray, cl: float, sigma: float) -> dict:
    """
    Detect Western Electric Rules 1-4 on an Individuals (I) series.
    Returns boolean masks for each rule and combined any-rule alarm.
    """
    n = len(values)
    r1 = np.zeros(n, dtype=bool)
    r2 = np.zeros(n, dtype=bool)
    r3 = np.zeros(n, dtype=bool)
    r4 = np.zeros(n, dtype=bool)

    if sigma <= 0 or np.isnan(sigma):
        return {"rule1": r1, "rule2": r2, "rule3": r3, "rule4": r4, "any_rule": r1}

    z = (values - cl) / sigma

    # Rule 1: 1 point beyond 3 sigma
    r1 = np.abs(z) > 3.0

    # Rule 2: 2 out of 3 consecutive points beyond 2 sigma on the same side
    for i in range(2, n):
        w = z[i - 2 : i + 1]
        if (np.sum(w > 2.0) >= 2) or (np.sum(w < -2.0) >= 2):
            r2[i] = True

    # Rule 3: 4 out of 5 consecutive points beyond 1 sigma on the same side
    for i in range(4, n):
        w = z[i - 4 : i + 1]
        if (np.sum(w > 1.0) >= 4) or (np.sum(w < -1.0) >= 4):
            r3[i] = True

    # Rule 4: 8 consecutive points on the same side of the center line
    for i in range(7, n):
        w = z[i - 7 : i + 1]
        if np.all(w > 0.0) or np.all(w < 0.0):
            r4[i] = True

    any_rule = r1 | r2 | r3 | r4
    return {"rule1": r1, "rule2": r2, "rule3": r3, "rule4": r4, "any_rule": any_rule}


def compute_capability(values: np.ndarray, lsl: float, usl: float, sigma_within: float) -> dict:
    """Compute Cp, Cpk (short-term / within) and Pp, Ppk (overall) capability indices."""
    mu = float(np.mean(values))
    s_overall = float(np.std(values, ddof=1))

    if sigma_within > 0 and usl > lsl:
        cp = (usl - lsl) / (6.0 * sigma_within)
        cpk = min((usl - mu) / (3.0 * sigma_within), (mu - lsl) / (3.0 * sigma_within))
    else:
        cp = cpk = np.nan

    if s_overall > 0 and usl > lsl:
        pp = (usl - lsl) / (6.0 * s_overall)
        ppk = min((usl - mu) / (3.0 * s_overall), (mu - lsl) / (3.0 * s_overall))
    else:
        pp = ppk = np.nan

    oos_pct = float(np.mean((values < lsl) | (values > usl)) * 100.0)
    return {"cp": cp, "cpk": cpk, "pp": pp, "ppk": ppk, "oos_pct": oos_pct}


def analyze_spc_sensors(df: pd.DataFrame, sensors: list[str]) -> pd.DataFrame:
    """Run I-MR calibration, Western Electric rules, and Cpk analysis for selected sensors."""
    fail_mask = (df["is_fail"] == 1).values
    pass_mask = ~fail_mask
    rows = []

    for sensor in sensors:
        x = df[sensor].values.astype(float)
        x_pass = x[pass_mask]
        x_fail = x[fail_mask]

        # Phase I baseline calibrated on Pass wafers
        cl = float(np.mean(x_pass))
        mr_pass = np.abs(np.diff(x_pass))
        mr_bar = float(np.mean(mr_pass))
        sigma_within = mr_bar / D2_N2 if mr_bar > 0 else float(np.std(x_pass, ddof=1))

        ucl_i = cl + 3.0 * sigma_within
        lcl_i = cl - 3.0 * sigma_within
        ucl_mr = D4_N2 * mr_bar

        we = detect_western_electric_rules(x, cl, sigma_within)
        we_pass_pct = float(np.mean(we["any_rule"][pass_mask]) * 100.0)
        we_fail_pct = float(np.mean(we["any_rule"][fail_mask]) * 100.0)
        r1_pass_pct = float(np.mean(we["rule1"][pass_mask]) * 100.0)
        r1_fail_pct = float(np.mean(we["rule1"][fail_mask]) * 100.0)
        alarm_lift = (we_fail_pct + 0.1) / (we_pass_pct + 0.1)

        # Symmetric engineering spec proxy around Pass target (baseline short-term Cp = 1.33)
        lsl = cl - 4.0 * sigma_within
        usl = cl + 4.0 * sigma_within
        cap_all = compute_capability(x, lsl, usl, sigma_within)
        cap_pass = compute_capability(x_pass, lsl, usl, sigma_within)
        cap_fail = compute_capability(x_fail, lsl, usl, sigma_within)
        sd_ratio = float(np.std(x_fail, ddof=1) / np.std(x_pass, ddof=1)) if np.std(x_pass, ddof=1) > 0 else np.nan

        rows.append({
            "sensor": sensor,
            "cl_pass": cl,
            "sigma_within": sigma_within,
            "lcl_i": lcl_i,
            "ucl_i": ucl_i,
            "mr_bar": mr_bar,
            "ucl_mr": ucl_mr,
            "lsl_proxy": float(lsl),
            "usl_proxy": float(usl),
            "cp_overall": cap_all["cp"],
            "cpk_overall": cap_all["cpk"],
            "pp_overall": cap_all["pp"],
            "ppk_overall": cap_all["ppk"],
            "ppk_pass": cap_pass["ppk"],
            "ppk_fail": cap_fail["ppk"],
            "ppk_drop_pass_to_fail": cap_pass["ppk"] - cap_fail["ppk"],
            "fail_pass_sd_ratio": sd_ratio,
            "oos_pass_pct": cap_pass["oos_pct"],
            "oos_fail_pct": cap_fail["oos_pct"],
            "we_rule1_count": int(np.sum(we["rule1"])),
            "we_rule2_count": int(np.sum(we["rule2"])),
            "we_rule3_count": int(np.sum(we["rule3"])),
            "we_rule4_count": int(np.sum(we["rule4"])),
            "we_any_pass_pct": we_pass_pct,
            "we_any_fail_pct": we_fail_pct,
            "we_rule1_pass_pct": r1_pass_pct,
            "we_rule1_fail_pct": r1_fail_pct,
            "we_alarm_lift": alarm_lift,
        })

    return pd.DataFrame(rows)


def plot_imr_sensor059(df: pd.DataFrame, spc_row: pd.Series) -> None:
    """Plot detailed I-MR Control Chart for #1 suspect sensor_059 with WE Rule alarms."""
    sns.set_theme(style="whitegrid")
    sensor = spc_row["sensor"]
    x = df[sensor].values.astype(float)
    is_fail = (df["is_fail"] == 1).values
    idx = np.arange(1, len(x) + 1)

    cl = spc_row["cl_pass"]
    sigma = spc_row["sigma_within"]
    ucl_i = spc_row["ucl_i"]
    lcl_i = spc_row["lcl_i"]
    mr = np.concatenate([[0.0], np.abs(np.diff(x))])
    mr_bar = spc_row["mr_bar"]
    ucl_mr = spc_row["ucl_mr"]

    we = detect_western_electric_rules(x, cl, sigma)

    fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    # Top panel: Individuals (I) Chart
    ax = axes[0]
    ax.plot(idx, x, color="#457B9D", linewidth=0.75, alpha=0.65, label="Wafer Reading")
    ax.scatter(idx[we["rule4"]], x[we["rule4"]], color="#F4A261", s=22, alpha=0.85, zorder=3, label="WE Rule 4 (8-pt Shift)")
    ax.scatter(idx[we["rule1"]], x[we["rule1"]], color="#9B2226", marker="x", s=45, linewidths=1.4, zorder=4, label="WE Rule 1 (>3σ OOC)")
    ax.scatter(idx[is_fail], x[is_fail], facecolors="none", edgecolors="#E63946", s=55, linewidths=1.3, zorder=5, label="Actual Fail Wafer")

    ax.axhline(cl, color="#1D3557", linestyle="-", linewidth=1.3, label=f"CL = {cl:.2f}")
    ax.axhline(ucl_i, color="#E63946", linestyle="--", linewidth=1.3, label=f"UCL (+3σ) = {ucl_i:.2f}")
    ax.axhline(lcl_i, color="#E63946", linestyle="--", linewidth=1.3, label=f"LCL (-3σ) = {lcl_i:.2f}")

    ax.set_title(
        f"I-MR Control Chart: {sensor}  |  WE Rule 1 (>3σ): Pass {spc_row['we_rule1_pass_pct']:.1f}% → Fail {spc_row['we_rule1_fail_pct']:.1f}% "
        f"|  Ppk: Pass {spc_row['ppk_pass']:.2f} → Fail {spc_row['ppk_fail']:.2f}",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylabel(f"{sensor} Reading")
    ax.legend(loc="upper right", ncol=3, fontsize=8.5, framealpha=0.92)

    # Bottom panel: Moving Range (MR) Chart
    ax2 = axes[1]
    ax2.plot(idx[1:], mr[1:], color="#2A9D8F", linewidth=0.8, alpha=0.8, label="Moving Range |Xi - Xi-1|")
    mr_ooc = mr > ucl_mr
    ax2.scatter(idx[mr_ooc], mr[mr_ooc], color="#E63946", s=20, zorder=4, label=f"MR > UCL ({int(mr_ooc.sum())} pts)")
    ax2.axhline(mr_bar, color="#1D3557", linestyle="-", linewidth=1.2, label=f"MR-bar = {mr_bar:.2f}")
    ax2.axhline(ucl_mr, color="#E63946", linestyle="--", linewidth=1.2, label=f"UCL_MR = {ucl_mr:.2f}")
    ax2.set_ylabel("Moving Range")
    ax2.set_xlabel("Chronological Wafer Sequence (1 ~ 1,567)")
    ax2.legend(loc="upper right", ncol=4, fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_imr_control_chart_sensor059.png", dpi=150)
    plt.close()


def plot_xbar_r_top2(df: pd.DataFrame, sensors: list[str] = None, subgroup_size: int = 5) -> None:
    """Plot rational-subgroup (n=5) X-bar & R charts for top 2 defect-driving sensors."""
    sns.set_theme(style="whitegrid")
    if sensors is None:
        sensors = ["sensor_059", "sensor_103"]

    n_groups = len(df) // subgroup_size
    sub_df = df.iloc[: n_groups * subgroup_size].copy()
    sub_df["lot"] = np.repeat(np.arange(1, n_groups + 1), subgroup_size)
    lot_fail_cnt = sub_df.groupby("lot")["is_fail"].sum().values

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), sharex=True)

    for col_idx, sensor in enumerate(sensors):
        grouped = sub_df.groupby("lot")[sensor]
        xbar = grouped.mean().values
        r_vals = (grouped.max() - grouped.min()).values
        lots = np.arange(1, n_groups + 1)

        # Calibrate limits using clean (0-fail) lots as baseline
        clean_lots = lot_fail_cnt == 0
        x_double_bar = float(np.mean(xbar[clean_lots]))
        r_bar = float(np.mean(r_vals[clean_lots]))

        ucl_x = x_double_bar + A2_N5 * r_bar
        lcl_x = x_double_bar - A2_N5 * r_bar
        ucl_r = D4_N5 * r_bar
        lcl_r = D3_N5 * r_bar

        x_ooc = (xbar > ucl_x) | (xbar < lcl_x)
        high_fail_lot = lot_fail_cnt >= 2

        # X-bar chart
        ax_x = axes[0, col_idx]
        ax_x.plot(lots, xbar, color="#2E86AB", linewidth=0.9, alpha=0.8, label="Lot Mean (X-bar)")
        ax_x.scatter(lots[x_ooc], xbar[x_ooc], color="#9B2226", marker="x", s=38, zorder=4, label=f"OOC Lot ({int(x_ooc.sum())})")
        ax_x.scatter(lots[high_fail_lot], xbar[high_fail_lot], facecolors="none", edgecolors="#E63946", s=60, linewidths=1.3, zorder=5, label=f"High-Fail Lot (≥2 fails)")
        ax_x.axhline(x_double_bar, color="#1D3557", linewidth=1.2, label=f"CL = {x_double_bar:.3f}")
        ax_x.axhline(ucl_x, color="#E63946", linestyle="--", linewidth=1.1, label=f"UCL = {ucl_x:.3f}")
        ax_x.axhline(lcl_x, color="#E63946", linestyle="--", linewidth=1.1, label=f"LCL = {lcl_x:.3f}")
        ax_x.set_title(f"{sensor} — X-bar Chart (Subgroup n={subgroup_size}, {n_groups} Lots)", fontsize=11.5, fontweight="bold")
        ax_x.set_ylabel("Subgroup Mean")
        ax_x.legend(loc="upper right", fontsize=8, ncol=2)

        # R chart
        ax_r = axes[1, col_idx]
        r_ooc = r_vals > ucl_r
        ax_r.plot(lots, r_vals, color="#2A9D8F", linewidth=0.9, alpha=0.85, label="Lot Range (R)")
        ax_r.scatter(lots[r_ooc], r_vals[r_ooc], color="#E63946", s=24, zorder=4, label=f"R > UCL ({int(r_ooc.sum())})")
        ax_r.axhline(r_bar, color="#1D3557", linewidth=1.2, label=f"R-bar = {r_bar:.3f}")
        ax_r.axhline(ucl_r, color="#E63946", linestyle="--", linewidth=1.1, label=f"UCL_R = {ucl_r:.3f}")
        ax_r.set_title(f"{sensor} — R Chart (Within-Lot Dispersion)", fontsize=11, fontweight="bold")
        ax_r.set_ylabel("Subgroup Range")
        ax_r.set_xlabel(f"Chronological Lot Index (1 Lot = {subgroup_size} Wafers)")
        ax_r.legend(loc="upper right", fontsize=8, ncol=2)

    fig.suptitle("Phase 2 SPC: Rational Subgroup (n=5) X-bar & R Control Charts", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_xbar_r_chart_top_sensors.png", dpi=150)
    plt.close()


def plot_cpk_and_we_summary(spc_df: pd.DataFrame, top_n: int = 10) -> None:
    """Plot Ppk degradation (Pass vs Fail) and Western Electric Rule 1 OOC rate across Top N sensors."""
    sns.set_theme(style="whitegrid")
    valid = spc_df.dropna(subset=["ppk_pass", "ppk_fail"]).head(top_n).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
    y = np.arange(len(valid))
    h = 0.36

    # Left: Ppk Pass vs Fail (vs baseline short-term Cp = 1.33)
    axes[0].barh(y + h / 2, valid["ppk_pass"], height=h, color="#2E86AB", label="Pass Wafers Ppk")
    axes[0].barh(y - h / 2, valid["ppk_fail"], height=h, color="#E63946", label="Fail Wafers Ppk")
    axes[0].axvline(1.33, color="#2A9D8F", linestyle="--", linewidth=1.3, label="Short-Term Baseline (Cp = 1.33)")
    axes[0].axvline(1.00, color="#F4A261", linestyle=":", linewidth=1.3, label="Marginal (Ppk = 1.00)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(valid["sensor"])
    axes[0].set_title(f"Process Performance (Ppk) Degradation: Pass vs Fail (Top {len(valid)})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Ppk (Target ± 4σ_within Spec Proxy; Baseline Cp = 1.33)")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right: Western Electric Rule 1 (>3σ OOC) Rate
    axes[1].barh(y + h / 2, valid["we_rule1_fail_pct"], height=h, color="#E63946", label="Fail Wafers (>3σ OOC %)")
    axes[1].barh(y - h / 2, valid["we_rule1_pass_pct"], height=h, color="#457B9D", label="Pass Wafers (>3σ OOC %)")
    axes[1].set_title("SPC Rule 1 (>3σ Out-of-Control) Rate: Fail vs Pass", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Wafers Beyond ±3σ Control Limits (%)")
    axes[1].legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_cpk_and_we_rules_summary.png", dpi=150)
    plt.close()


def main() -> None:
    df = pd.read_csv(PROCESSED_DIR / "secom_clean_v1.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    screen = pd.read_csv(PROCESSED_DIR / "sensor_screening_results.csv")
    fdr_sensors = screen.loc[screen["fdr_q_value"] < 0.05, "sensor"].tolist()

    spc_df = analyze_spc_sensors(df, fdr_sensors)
    spc_df.to_csv(PROCESSED_DIR / "spc_capability_summary.csv", index=False)

    # Generate Phase 2 figures
    plot_imr_sensor059(df, spc_df.iloc[0])
    plot_xbar_r_top2(df, sensors=["sensor_059", "sensor_103"], subgroup_size=5)
    plot_cpk_and_we_summary(spc_df, top_n=10)

    print("=== Phase 2: SPC Control Charts & Process Capability Summary ===")
    print(f"Analyzed FDR-Significant Sensors (q < 0.05): {len(spc_df)}")
    cols = [
        "sensor",
        "cp_overall",
        "cpk_overall",
        "ppk_pass",
        "ppk_fail",
        "oos_pass_pct",
        "oos_fail_pct",
        "we_rule1_pass_pct",
        "we_rule1_fail_pct",
        "we_any_fail_pct",
    ]
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width", 160)
    print("\nTop 10 Sensors SPC & Capability Table:")
    print(spc_df[cols].head(10).round(3).to_string(index=False))

    s59 = spc_df.iloc[0]
    print(f"\n[Highlight] {s59['sensor']}:")
    print(f"  I-MR Limits : LCL={s59['lcl_i']:.3f}, CL={s59['cl_pass']:.3f}, UCL={s59['ucl_i']:.3f} (sigma_within={s59['sigma_within']:.3f})")
    print(f"  WE Rule 1   : Pass {s59['we_rule1_pass_pct']:.2f}% -> Fail {s59['we_rule1_fail_pct']:.2f}% (Total {int(s59['we_rule1_count'])} OOC wafers)")
    print(f"  WE Any Rule : Pass {s59['we_any_pass_pct']:.2f}% -> Fail {s59['we_any_fail_pct']:.2f}% (Lift {s59['we_alarm_lift']:.2f}x)")
    print(f"  Capability  : Cp={s59['cp_overall']:.2f}, Cpk(Overall)={s59['cpk_overall']:.2f} | Ppk(Pass)={s59['ppk_pass']:.2f} -> Ppk(Fail)={s59['ppk_fail']:.2f}")
    print(f"  OOS Rate    : Pass {s59['oos_pass_pct']:.2f}% -> Fail {s59['oos_fail_pct']:.2f}%")
    print("\nSaved table   : data/processed/spc_capability_summary.csv")
    print("Saved figures : 05_imr_control_chart_sensor059.png, 06_xbar_r_chart_top_sensors.png, 07_cpk_and_we_rules_summary.png")


if __name__ == "__main__":
    main()
