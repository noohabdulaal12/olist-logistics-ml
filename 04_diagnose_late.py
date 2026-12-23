import pandas as pd
import polars as pl
from sklearn.metrics import roc_auc_score

# 1. Inspect Test predictions month-by-month
preds = pd.read_csv(
    "processed/late_delivery_predictions.csv",
    parse_dates=["order_purchase_timestamp"],
)
preds["ym"] = preds["order_purchase_timestamp"].dt.strftime("%Y-%m")

print("=== Test Breakdown by Month ===")
print(f"{'Month':7s} | {'N':>5s} | {'Actual':>6s} | {'XGB Mean':>8s} | {'AUC state':>9s} | {'AUC lgbm':>8s} | {'AUC xgb':>7s}")
print("-" * 68)
for ym, g in preds.groupby("ym"):
    print(
        f"{ym:7s} | {len(g):5d} | {g['is_late'].mean()*100:5.2f}% | "
        f"{g['pred_xgboost'].mean()*100:7.2f}% | "
        f"{roc_auc_score(g['is_late'], g['pred_state_hist']):9.4f} | "
        f"{roc_auc_score(g['is_late'], g['pred_lgbm']):8.4f} | "
        f"{roc_auc_score(g['is_late'], g['pred_xgboost']):7.4f}"
    )

# 2. Check est_days vs actual_days & state flip directly from Parquet
orders = (
    pl.scan_parquet("processed/olist_base.parquet")
    .group_by("order_id")
    .agg([
        pl.col("order_purchase_timestamp").first(),
        pl.col("customer_state").first(),
        pl.col("is_late").first(),
        pl.col("est_days").first(),
        pl.col("actual_days").first(),
    ])
    .with_columns(pl.col("order_purchase_timestamp").dt.strftime("%Y-%m").alias("ym"))
    .collect()
)

print("\n=== 2018 Monthly ETA vs Actual Transit Days ===")
print(
    orders.filter(pl.col("ym") >= "2018-01")
    .group_by("ym")
    .agg([
        pl.len().alias("orders"),
        pl.col("est_days").mean().round(1).alias("avg_est_days"),
        pl.col("actual_days").mean().round(1).alias("avg_actual_days"),
        (pl.col("is_late").mean() * 100).round(2).alias("late_pct"),
    ])
    .sort("ym")
)

print("\n=== Top 8 States: Train (< 2018-03) vs Test (>= 2018-06) ===")
top_states = (
    orders.group_by("customer_state")
    .agg(pl.len().alias("n"))
    .sort("n", descending=True)
    .head(8)["customer_state"]
    .to_list()
)
train_st = (
    orders.filter((pl.col("ym") >= "2017-01") & (pl.col("ym") < "2018-03") & pl.col("customer_state").is_in(top_states))
    .group_by("customer_state")
    .agg([
        (pl.col("is_late").mean() * 100).round(2).alias("train_late_pct"),
        pl.col("est_days").mean().round(1).alias("train_est_days"),
    ])
)
test_st = (
    orders.filter((pl.col("ym") >= "2018-06") & pl.col("customer_state").is_in(top_states))
    .group_by("customer_state")
    .agg([
        (pl.col("is_late").mean() * 100).round(2).alias("test_late_pct"),
        pl.col("est_days").mean().round(1).alias("test_est_days"),
    ])
)
print(train_st.join(test_st, on="customer_state").sort("train_late_pct", descending=True))