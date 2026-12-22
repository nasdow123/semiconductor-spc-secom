# Semiconductor Yield & SPC Analytics (UCI SECOM)

Statistical Process Control (SPC), Process Capability ($C_p / C_{pk}$), and Root-Cause Sensor Analysis on the **UCI SECOM Semiconductor Manufacturing Dataset** (1,567 wafers × 590 process sensors).

## Project Roadmap (8-Week Sprint: 2026-12-21 ~ 2027-02-14)
- **Phase 1 (W1~W2):** Data Ingestion, Preprocessing, EDA & Outlier/Key Sensor Screening — *Completed*
- **Phase 2 (W3~W4):** SPC Control Charts ($\bar{X}$-R, I-MR, Western Electric Rules) & Process Capability ($C_p, C_{pk}, P_{pk}$) — *Completed*
- **Phase 3 (W5~W6):** Key Defect-Driving Sensor Isolation & Root-Cause Visualization
- **Phase 4 (W7~W8):** Portfolio Documentation & Engineering Insights

## Phase 1 Highlights (EDA + Outlier & Sensor Screening)
| Metric | Result |
| :--- | :--- |
| **Total Wafers** | 1,567 (`2008-07-19` ~ `2008-10-17`) |
| **Yield / Defect Rate** | **93.36% Pass** (1,463) / **6.64% Fail** (104) |
| **Raw Process Sensors** | 590 (overall missing rate: 4.54%) |
| **Dropped Sensors** | 116 Constant (zero variance) + 28 High-Missing ($\ge 50\%$) |
| **Usable Sensors (v1)** | **446** (median-imputed baseline in `data/processed/secom_clean_v1.csv`) |
| **FDR-Significant Sensors ($q < 0.05$)** | **25 / 446** (Mann-Whitney U + Benjamini-Hochberg FDR) |
| **Mean IQR Outlier Rate** | **3.82% (Pass)** vs **4.76% (Fail)** |
| **Top Defect Suspect (`sensor_059`)** | $q = 2.31 \times 10^{-8}$, Cohen's $d = +0.59$, Outlier rate **11.96% → 34.62%** (2.9x) |

![Wafer Yield & Weekly Defect Trend](outputs/figures/01_class_imbalance_yield.png)
![Sensor Missingness & Filtering](outputs/figures/02_missing_and_constant_sensors.png)
![Top Defect-Associated Sensors & Outlier Rate](outputs/figures/03_top_defect_sensors_ranking.png)
![Top 6 Candidate Sensors Pass vs Fail](outputs/figures/04_top6_sensor_distributions.png)

## Phase 2 Highlights (SPC Control Charts & Process Capability)
Calibrated Pass-only Phase I baselines chronologically (`2008-07-19` ~ `2008-10-17`) across all **25 FDR-significant sensors**, evaluating **I-MR**, **$\bar{X}$-R (subgroup $n=5$, 313 lots)**, **Western Electric Rules (1–4)**, and **Process Capability ($C_p / C_{pk} / P_{pk}$)** under symmetric target spec limits ($\mu_{\text{pass}} \pm 4\hat{\sigma}_{\text{within}}$, baseline short-term $C_p = 1.33$).

| Key Finding | Metric / Result |
| :--- | :--- |
| **Regime Instability Discovery** | **Wafers 1–450 (Lots 1–90):** Simultaneous upper excursion & dispersion spike on `sensor_059` and `sensor_103`, concentrating most High-Fail Lots ($\ge 2$ fails/lot), followed by post-Lot-90 stabilization |
| **`sensor_059` I-MR & WE Rule 1** | $>3\sigma$ OOC rate jumps **8.34% (Pass) → 20.19% (Fail)** (2.4x, 143 OOC wafers); OOS rate **4.78% → 13.46%** (2.8x) |
| **`sensor_103` WE Rules (1–4)** | **54.81%** of Fail wafers trigger $\ge 1$ Western Electric SPC alarm vs **31.37%** Pass (**1.75x lift**) |
| **Capability Collapse ($C_p$ vs $P_{pk}$)** | Short-term $C_p = 1.33$ vs long-term $P_{pk}$ collapse: `sensor_059` **0.74 → 0.46**, `sensor_103` **0.87 → 0.57**, `sensor_510` **0.85 → 0.43** (-49%) — quantifying severe lot-to-lot drift ($\sigma_{\text{overall}} \gg \sigma_{\text{within}}$) |

![I-MR Control Chart sensor_059](outputs/figures/05_imr_control_chart_sensor059.png)
![X-bar and R Control Charts](outputs/figures/06_xbar_r_chart_top_sensors.png)
![Ppk Degradation and WE Rule 1 Summary](outputs/figures/07_cpk_and_we_rules_summary.png)

## Project Structure
```text
semiconductor-spc-secom/
├── data/
│   ├── raw/              # UCI SECOM raw files (secom.data, secom_labels.data)
│   └── processed/        # Cleaned dataset, sensor summary & top-20 screening tables
├── src/
│   ├── 01_eda.py                     # Phase 1-1: EDA & preprocessing pipeline
│   ├── 02_outlier_and_screening.py   # Phase 1-2: IQR outlier excursion & FDR sensor screening
│   └── 03_spc_control_charts.py      # Phase 2: I-MR, X-bar/R, Western Electric rules & Cp/Cpk/Ppk
├── outputs/
│   └── figures/          # Generated EDA & SPC charts
├── requirements.txt
└── README.md
```

## Quick Start
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/01_eda.py
python src/02_outlier_and_screening.py
python src/03_spc_control_charts.py
```
