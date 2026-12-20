# FPT Stock Closing Price Forecasting with ARIMA

**English** | [Tiếng Việt](README.vi.md)

An automated Python time-series modeling pipeline for analyzing and forecasting the daily closing price of **FPT Corporation (HOSE: FPT)** stock (`2024–2026`) using **ARIMA** models, complete with stationarity testing, residual diagnostics, out-of-sample evaluation in VND, and publication-ready visual outputs.

---

## Pipeline Overview

1. **Data Preparation & Cleaning:** Parses wide/long daily trading CSV files (`train.csv`, `val.csv`), converts dates, strips formatting artifacts, sorts chronologically, removes duplicates, and saves `du_lieu_sach.csv`.
2. **Exploratory Data Analysis (EDA):** Computes log prices (`log(Close)`) and log returns (%), exports descriptive statistics (`thong_ke_mo_ta_loi_suat.csv`), and plots price trajectory alongside return volatility clustering.
3. **Stationarity Testing & Correlograms:** Runs **ADF** and **KPSS** tests on log price (`d = 0`) and log returns (`d = 1`), and exports comparative ACF/PACF plots.
4. **ARIMA Candidate Selection:** Fits six candidate specifications — `(0,1,0)`, `(1,1,0)`, `(0,1,1)`, `(1,1,1)`, `(2,1,1)`, `(1,1,2)` — on the training set and ranks them by **AIC**, **AICc**, **BIC**, and Log-Likelihood.
5. **Residual Diagnostics:** Performs the **Ljung-Box** autocorrelation test (`lag = 10`) and generates standardized residual, Q-Q normality, and residual ACF plots.
6. **Out-of-Sample Evaluation:** Forecasts the validation horizon, inverts log predictions back to VND, and evaluates **MAE**, **RMSE**, and **MASE** (against the in-sample naïve random walk).
7. **Forecast Visualization:** Plots the last 60 training sessions, actual validation prices, point forecasts, and **95% prediction intervals** on the VND scale.

---

## Dataset Splits

| Split | File | Date Range | Trading Days |
| :--- | :--- | :---: | :---: |
| **Train** | `02_Du_lieu_goc/train.csv` | `2024-01-02` → `2025-12-10` | 507 |
| **Validation** | `02_Du_lieu_goc/val.csv` | `2025-12-11` → `2026-05-12` | 109 |
| **Test (held-out)** | `02_Du_lieu_goc/test.csv` | `2026-05-13` → `2026-10-13` | 109 |

*(The cleaned combined development file `du_lieu_sach.csv` contains `616` observations covering train + validation.)*

---

## Key Results

### Log-Return Descriptive Statistics (`N = 615`)
- **Mean:** `-0.0043%` | **Std Dev:** `1.8245%`
- **Min / Max:** `-7.2475%` / `6.7151%`
- **Skewness:** `0.0954` | **Kurtosis:** `2.7836`

### Stationarity Tests
| Series | Test | Statistic | p-value | Conclusion |
| :--- | :---: | :---: | :---: | :--- |
| Log Price (`d = 0`) | ADF | -1.1486 | 0.6953 | Non-stationary |
| Log Return (`d = 1`) | ADF | -18.7978 | 0.0000 | Stationary |
| Log Price (`d = 0`) | KPSS | 0.7641 | 0.0100 | Non-stationary |
| Log Return (`d = 1`) | KPSS | 0.7771 | 0.0100 | Stationary |

### ARIMA Model Comparison (sorted by AIC)
| Model | AIC | AICc | BIC | Log-Likelihood |
| :--- | :---: | :---: | :---: | :---: |
| **`ARIMA(0, 1, 0)`** | **-2654.65** | **-2654.64** | **-2650.43** | 1328.33 |
| `ARIMA(0, 1, 1)` | -2654.09 | -2654.07 | -2645.64 | 1329.05 |
| `ARIMA(1, 1, 2)` | -2654.01 | -2653.93 | -2637.10 | 1331.01 |
| `ARIMA(2, 1, 1)` | -2653.92 | -2653.84 | -2637.02 | 1330.96 |
| `ARIMA(1, 1, 0)` | -2653.85 | -2653.82 | -2645.39 | 1328.92 |
| `ARIMA(1, 1, 1)` | -2653.30 | -2653.25 | -2640.62 | 1329.65 |

### Diagnostics & Validation Forecast (`ARIMA(0, 1, 0)`)
- **Ljung-Box (`lag = 10`):** `stat = 0.0027`, `p-value = 1.0`
- **Out-of-Sample Validation Error:** `MAE = 9,944.12 VND`, `RMSE = 12,668.26 VND`, `MASE = 8.8852`

*(Note: A random-walk `ARIMA(0, 1, 0)` produces a flat multi-step point forecast in log space, highlighting the limitation of linear univariate ARIMA across long trending/regime-shifting equity horizons.)*

---

## Project Structure

```text
.
├── 02_Du_lieu_goc/
│   ├── train.csv                              # Raw training split (507 sessions)
│   ├── val.csv                                # Raw validation split (109 sessions)
│   └── test.csv                               # Raw held-out test split (109 sessions)
├── 03_MaLenhSauKhiGopvaDuLieuSach/
│   ├── main.py                                # Automated end-to-end ARIMA pipeline
│   ├── train.csv                              # Working copy of train split
│   ├── val.csv                                # Working copy of validation split
│   ├── du_lieu_sach.csv                       # Cleaned merged series (616 sessions)
│   └── output/
│       ├── pic/                               # Generated diagnostic & forecast charts (PNG)
│       └── tables/                            # Exported metrics & test tables (CSV)
├── README.md                                  # English README
└── README.vi.md                               # Vietnamese README
```

---

## Installation & Usage

Requires Python >= 3.8.

```bash
pip install pandas numpy matplotlib scikit-learn statsmodels scipy
cd 03_MaLenhSauKhiGopvaDuLieuSach
python main.py
```

All generated CSV tables are written to `output/tables/` and charts to `output/pic/`.
