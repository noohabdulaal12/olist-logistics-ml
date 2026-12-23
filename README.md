# Olist E-Commerce ETA & Late-Delivery Risk Forecasting

End-to-end chronological machine learning pipeline built with **DuckDB**, **Parquet**, **Polars**, **LightGBM**, and **XGBoost** on the public [Brazilian E-Commerce Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (110,189 item rows across 96,470 unique delivered orders, 2016–2018).

## Key Findings

1. **Decoupling physical transit time from shifting ETA policies unlocks late-delivery prediction.**
   In mid-2018, physical delivery speed steadily improved (16.9d in Feb → 7.7d in Aug), while Olist abruptly swung its promised `est_days` from 28.4d (June, 1.36% late) down to 15.8d (August, 10.39% late). Frozen historical late-rate baselines inverted (`ROC-AUC = 0.3826`), and direct late-delivery classifiers struggled under the shift. Predicting physical transit time (median + 85th percentile) first and calibrating against the promised deadline (`eta_2stage`) lifted late-risk **ROC-AUC to 0.8252** and **PR-AUC to 0.2662** (4.9× the 5.48% base rate) while sweeping LogLoss and Brier score.
2. **Walk-forward LightGBM cut delivery ETA error by 71.6% vs. Olist's own estimates.**
   Across June–August 2018 (`18,603` orders), recency-weighted LightGBM achieved **3.80 days MAE** (49.8% within ±3 days) vs. Olist's **13.36 days MAE** (11.6% within ±3 days).
3. **On small aggregated time series (Track A), simple baselines are hard to beat.**
   On 770 weekly category-demand rows (top 10 categories, 24-week walk-forward backtest), XGBoost with a log-delta target and L1 loss achieved **21.35% WAPE** vs. **21.58%** for `naive_1w` (-0.23 pp, winning 6/10 categories).

![ETA Policy Regime Shift](assets/regime_shift.png)

---

## Architecture & Anti-Leakage Design

| Layer | Tool | Responsibility |
| :--- | :--- | :--- |
| **Relational Join** | DuckDB | Reads raw Kaggle CSVs directly, deduplicates geolocation by zip prefix, enforces delivered-order integrity, and writes a single ZSTD Parquet snapshot (`processed/olist_base.parquet`). |
| **Order Aggregation** | Polars | Collapses multi-item orders to 1 row per `order_id` so multi-item orders do not leak or double-count metrics. |
| **Leak-Free History** | Min-Heap + Deque | 30-day rolling transit and late rates absorb an order's outcome **strictly after** `order_delivered_customer_date < current_order_purchase_timestamp`. |
| **Validation** | Walk-Forward | Monthly expanding retraining with a **21-day maturity buffer** before each cutoff to prevent right-censoring bias from in-transit orders. |

---

## Benchmark Results

### Track B — Delivery ETA Regression (`2018-06` → `2018-08`, 18,603 Orders)

| Model | MAE (days) | RMSE (days) | Bias (days) | Within ±3 Days |
| :--- | :---: | :---: | :---: | :---: |
| `olist_est_days` (Platform Baseline) | 13.36 | 16.00 | +12.88 | 11.6% |
| `route_roll30` (30d Route Mean) | 3.87 | 5.54 | +1.32 | 49.2% |
| `xgboost_eta` (Walk-Forward, L1) | 4.17 | 5.57 | +2.36 | 39.9% |
| **`lgbm_eta` (Walk-Forward, L1 + 90d Recency)** | **3.80** | **5.37** | **+1.79** | **49.8%** |

### Track B — Late-Delivery Risk Classification (`2018-06` → `2018-08`, Base Rate: 5.48%)

| Model | ROC-AUC | PR-AUC | LogLoss | Brier |
| :--- | :---: | :---: | :---: | :---: |
| Frozen `state_hist` (v1 baseline — inverted under ETA shift) | 0.3826 | 0.0459 | 0.2273 | 0.0544 |
| Frozen `xgboost` (v1 single split `< 2018-03`) | 0.5662 | 0.0629 | 0.2589 | 0.0640 |
| Walk-Forward `state_roll30` (30d rolling state late rate) | 0.4467 | 0.0477 | 0.2488 | 0.0553 |
| Walk-Forward `lgbm_clf` (direct binary classifier) | 0.6887 | 0.0917 | 0.2052 | 0.0519 |
| Walk-Forward `xgboost_clf` (direct binary classifier) | 0.6838 | 0.0883 | 0.2063 | 0.0521 |
| **`eta_2stage` (P50 + P85 LightGBM ETA → Logistic Calibrator)** | **0.8252** | **0.2662** | **0.1878** | **0.0510** |

![Track B ETA & Precision-Recall Results](assets/track_b_results.png)

### Track A — Weekly Category Demand Forecasting (`2018-03-05` → `2018-08-13`, 24-Week Walk-Forward)

| Model | MAE | RMSE | WAPE |
| :--- | :---: | :---: | :---: |
| `naive_4w` | 34.83 | 46.30 | 30.33% |
| `roll_mean_4` | 26.47 | 34.66 | 23.05% |
| `lgbm` (Log-Delta + L1) | 24.91 | 32.15 | 21.69% |
| `naive_1w` | 24.78 | 32.44 | 21.58% |
| **`xgboost` (Log-Delta + L1)** | **24.51** | **31.42** | **21.35%** |

---

## Reproducing Locally

1. Download the [Olist Kaggle CSVs](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/`.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   pip install -r requirements.txt