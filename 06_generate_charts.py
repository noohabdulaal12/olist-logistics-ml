from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from sklearn.metrics import average_precision_score, precision_recall_curve

ASSETS = Path("assets")
ASSETS.mkdir(exist_ok=True)


def plot_regime_shift():
    orders = (
        pl.scan_parquet("processed/olist_base.parquet")
        .group_by("order_id")
        .agg([
            pl.col("order_purchase_timestamp").first(),
            pl.col("est_days").first(),
            pl.col("actual_days").first(),
            pl.col("is_late").first(),
        ])
        .with_columns(pl.col("order_purchase_timestamp").dt.strftime("%Y-%m").alias("ym"))
        .filter(pl.col("ym") >= "2017-01")
        .group_by("ym")
        .agg([
            pl.col("est_days").mean().alias("avg_est_days"),
            pl.col("actual_days").mean().alias("avg_actual_days"),
            (pl.col("is_late").mean() * 100.0).alias("late_pct"),
        ])
        .sort("ym")
        .collect()
        .to_pandas()
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    x = np.arange(len(orders))

    # Top: Promised ETA vs Actual Transit Days
    ax1.plot(x, orders["avg_est_days"], marker="o", lw=2.2, color="#D84315", label="Olist Promised ETA (est_days)")
    ax1.plot(x, orders["avg_actual_days"], marker="o", lw=2.2, color="#1565C0", label="Actual Transit Time (actual_days)")
    ax1.fill_between(x, orders["avg_actual_days"], orders["avg_est_days"], color="#90CAF9", alpha=0.25, label="ETA Safety Buffer")
    ax1.axvspan(17 - 0.4, len(orders) - 0.6, color="#EEEEEE", alpha=0.7, zorder=0, label="Walk-Forward Test Window (Jun–Aug 2018)")
    ax1.set_title("Why Naive Late-Delivery Classifiers Fail: Physical Transit Improved While ETA Policy Shifted", fontweight="bold")
    ax1.set_ylabel("Days")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Bottom: Monthly Late Rate
    bars = ax2.bar(x, orders["late_pct"], color="#546E7A", alpha=0.85)
    for i in range(17, len(orders)):
        bars[i].set_color("#2E7D32")
    ax2.set_ylabel("Late Orders (%)")
    ax2.set_xlabel("Purchase Month")
    ax2.set_xticks(x)
    ax2.set_xticklabels(orders["ym"], rotation=45, ha="right")
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = ASSETS / "regime_shift.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


def plot_track_b_results():
    res = pd.read_csv("processed/track_b_walkforward_predictions.csv")
    y_days = res["actual_days"].to_numpy()
    y_late = res["is_late"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: ETA Absolute Error Distribution (clipped at 30d for readability)
    err_olist = np.clip(res["eta_olist"].to_numpy() - y_days, -15, 35)
    err_lgbm = np.clip(res["eta_lgbm"].to_numpy() - y_days, -15, 35)
    bins = np.linspace(-15, 35, 51)
    ax1.hist(err_olist, bins=bins, density=True, alpha=0.45, color="#D84315", label="Olist ETA (MAE 13.36d)")
    ax1.hist(err_lgbm, bins=bins, density=True, alpha=0.60, color="#1565C0", label="LightGBM ETA (MAE 3.80d)")
    ax1.axvline(0, color="black", ls="--", lw=1.2, label="Exact Delivery (0d error)")
    ax1.set_title("Delivery ETA Error Distribution (Predicted - Actual)", fontweight="bold")
    ax1.set_xlabel("Prediction Error (Days)")
    ax1.set_ylabel("Density")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Right: Precision-Recall Curves for Late Delivery Risk
    curves = [
        ("2-Stage ETA -> Late Risk", "late_eta2stage", "#2E7D32", 2.4),
        ("Direct LightGBM Classifier", "late_lgbm", "#1565C0", 1.8),
        ("Direct XGBoost Classifier", "late_xgboost", "#F57C00", 1.5),
        ("30-Day State Late Rate", "late_state30", "#757575", 1.4),
    ]
    for label, col, color, lw in curves:
        prec, rec, _ = precision_recall_curve(y_late, res[col])
        ap = average_precision_score(y_late, res[col])
        ax2.plot(rec, prec, lw=lw, color=color, label=f"{label} (PR-AUC={ap:.3f})")

    base_rate = y_late.mean()
    ax2.axhline(base_rate, color="black", ls=":", lw=1.2, label=f"Base Late Rate ({base_rate:.3f})")
    ax2.set_title("Late-Delivery Precision-Recall (Jun–Aug 2018)", fontweight="bold")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 0.75)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    out = ASSETS / "track_b_results.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    plot_regime_shift()
    plot_track_b_results()