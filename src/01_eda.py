"""
Phase 1: UCI SECOM Semiconductor Process Data - Exploratory Data Analysis (EDA) & Preprocessing

Dataset:
- secom.data: 1,567 wafer samples x 590 process sensor measurements (space-separated, NaN for missing)
- secom_labels.data: Pass (-1) / Fail (1) classification + timestamp
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
FIG_DIR = ROOT_DIR / "outputs" / "figures"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_secom() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw SECOM sensor features and labels."""
    x_raw = pd.read_csv(
        RAW_DIR / "secom.data",
        sep=r"\s+",
        header=None,
        na_values=["NaN"],
    )
    x_raw.columns = [f"sensor_{i:03d}" for i in range(x_raw.shape[1])]

    y_raw = pd.read_csv(
        RAW_DIR / "secom_labels.data",
        sep=r"\s+",
        header=None,
        names=["label", "timestamp"],
    )
    y_raw["timestamp"] = pd.to_datetime(
        y_raw["timestamp"].str.strip('"'),
        format="%d/%m/%Y %H:%M:%S",
    )
    y_raw["is_fail"] = (y_raw["label"] == 1).astype(int)
    return x_raw, y_raw


def analyze_sensors(x_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute missing rate, variance, and basic stats per sensor."""
    summary = pd.DataFrame({
        "sensor": x_raw.columns,
        "missing_count": x_raw.isna().sum().values,
        "missing_pct": (x_raw.isna().mean() * 100).values,
        "nunique": x_raw.nunique(dropna=True).values,
        "mean": x_raw.mean(skipna=True).values,
        "std": x_raw.std(skipna=True).values,
        "min": x_raw.min(skipna=True).values,
        "max": x_raw.max(skipna=True).values,
    })
    summary["is_constant"] = summary["nunique"] <= 1
    summary["high_missing_50pct"] = summary["missing_pct"] >= 50.0
    summary["status"] = np.where(
        summary["is_constant"],
        "Constant (Zero Variance)",
        np.where(summary["high_missing_50pct"], "High Missing (>=50%)", "Usable"),
    )
    return summary


def plot_yield_overview(y_raw: pd.DataFrame) -> None:
    """Save Pass/Fail class imbalance and weekly defect-rate trend chart."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # 1) Class distribution
    counts = y_raw["is_fail"].value_counts().sort_index()
    labels = ["Pass (-1)", "Fail (1)"]
    colors = ["#2E86AB", "#E63946"]
    bars = axes[0].bar(labels, [counts[0], counts[1]], color=colors, width=0.55)
    axes[0].set_title("SECOM Wafer Pass / Fail Distribution", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Number of Wafers")
    total = len(y_raw)
    for bar, cnt in zip(bars, [counts[0], counts[1]]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 20,
            f"{cnt:,} ({cnt / total * 100:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.15)

    # 2) Weekly defect rate trend
    weekly = (
        y_raw.set_index("timestamp")
        .resample("W")["is_fail"]
        .agg(["count", "mean"])
        .query("count >= 5")
    )
    axes[1].plot(weekly.index, weekly["mean"] * 100, marker="o", color="#E63946", linewidth=2)
    axes[1].axhline(
        y_raw["is_fail"].mean() * 100,
        color="#2E86AB",
        linestyle="--",
        label=f"Overall Defect Rate ({y_raw['is_fail'].mean() * 100:.2f}%)",
    )
    axes[1].set_title("Weekly Defect Rate Trend (Wafers/Week >= 5)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Defect Rate (%)")
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_class_imbalance_yield.png", dpi=150)
    plt.close()


def plot_sensor_health(summary: pd.DataFrame) -> None:
    """Save sensor missingness distribution and sensor usability breakdown."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    # 1) Missing % histogram
    axes[0].hist(summary["missing_pct"], bins=25, color="#457B9D", edgecolor="white")
    axes[0].axvline(50, color="#E63946", linestyle="--", linewidth=1.8, label="50% Drop Threshold")
    axes[0].set_title("Missing Value Rate Across 590 Sensors", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Missing Rate (%)")
    axes[0].set_ylabel("Number of Sensors")
    axes[0].legend()

    # 2) Sensor usability breakdown
    status_counts = summary["status"].value_counts()
    palette = {
        "Usable": "#2A9D8F",
        "Constant (Zero Variance)": "#F4A261",
        "High Missing (>=50%)": "#E63946",
    }
    colors = [palette[s] for s in status_counts.index]
    bars = axes[1].bar(status_counts.index, status_counts.values, color=colors, width=0.55)
    axes[1].set_title("Sensor Filtering Breakdown (590 Total)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Number of Sensors")
    axes[1].tick_params(axis="x", rotation=12)
    for bar, cnt in zip(bars, status_counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f"{cnt} ({cnt / len(summary) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    axes[1].set_ylim(0, status_counts.max() * 1.15)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_missing_and_constant_sensors.png", dpi=150)
    plt.close()


def main() -> None:
    x_raw, y_raw = load_secom()
    summary = analyze_sensors(x_raw)

    n_wafers, n_sensors = x_raw.shape
    n_fail = int(y_raw["is_fail"].sum())
    n_pass = n_wafers - n_fail
    yield_pct = n_pass / n_wafers * 100
    defect_pct = n_fail / n_wafers * 100

    n_constant = int(summary["is_constant"].sum())
    n_high_missing = int((~summary["is_constant"] & summary["high_missing_50pct"]).sum())
    usable_sensors = summary.loc[summary["status"] == "Usable", "sensor"].tolist()

    # Clean v1 dataset: drop constant & >=50% missing sensors, median-impute remaining NaNs
    x_clean = x_raw[usable_sensors].copy()
    x_clean = x_clean.fillna(x_clean.median())
    clean_df = pd.concat([y_raw[["timestamp", "is_fail"]], x_clean], axis=1)

    summary.to_csv(PROCESSED_DIR / "eda_sensor_summary.csv", index=False)
    clean_df.to_csv(PROCESSED_DIR / "secom_clean_v1.csv", index=False)

    plot_yield_overview(y_raw)
    plot_sensor_health(summary)

    print("=== UCI SECOM Phase 1 EDA Summary ===")
    print(f"Wafers           : {n_wafers:,}")
    print(f"Date Range       : {y_raw['timestamp'].min()} ~ {y_raw['timestamp'].max()}")
    print(f"Pass / Fail      : {n_pass:,} Pass ({yield_pct:.2f}% Yield) / {n_fail:,} Fail ({defect_pct:.2f}% Defect)")
    print(f"Raw Sensors      : {n_sensors}")
    print(f"  - Constant     : {n_constant} (dropped)")
    print(f"  - >=50% Missing: {n_high_missing} (dropped)")
    print(f"  - Usable       : {len(usable_sensors)} (median-imputed for v1)")
    print(f"Total Missing %  : {x_raw.isna().mean().mean() * 100:.2f}% (raw)")
    print("Saved outputs    : data/processed/eda_sensor_summary.csv, secom_clean_v1.csv")
    print("Saved figures    : outputs/figures/01_class_imbalance_yield.png, 02_missing_and_constant_sensors.png")


if __name__ == "__main__":
    main()
