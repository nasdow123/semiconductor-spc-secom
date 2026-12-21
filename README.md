# Semiconductor Yield & SPC Analytics (UCI SECOM)

Statistical Process Control (SPC), Process Capability ($C_p / C_{pk}$), and Root-Cause Sensor Analysis on the **UCI SECOM Semiconductor Manufacturing Dataset** (1,567 wafers × 590 process sensors).

## Project Roadmap (8-Week Sprint: 2026-12-21 ~ 2027-02-14)
- **Phase 1 (W1~W2):** Data Ingestion, Preprocessing, EDA & Outlier/Key Sensor Screening — *Completed*
- **Phase 2 (W3~W4):** SPC Control Charts ($\bar{X}$-R, I-MR, Western Electric Rules) & Process Capability ($C_p, C_{pk}$)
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

## Project Structure
```text
semiconductor-spc-secom/
├── data/
│   ├── raw/              # UCI SECOM raw files (secom.data, secom_labels.data)
│   └── processed/        # Cleaned dataset, sensor summary & top-20 screening tables
├── src/
│   ├── 01_eda.py                     # Phase 1-1: EDA & preprocessing pipeline
│   └── 02_outlier_and_screening.py   # Phase 1-2: IQR outlier excursion & FDR sensor screening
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
```
