import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

res = pd.read_csv("processed/weekly_demand_predictions.csv", parse_dates=["week"])


def wape(y, p):
    return np.sum(np.abs(y - p)) / np.sum(np.abs(y)) * 100.0


print(f"{'Category':24s} | {'Mean':>5s} | {'naive_1w':>8s} | {'roll_4':>7s} | {'lgbm':>7s} | {'xgboost':>7s} | {'XGB-N1':>7s} | {'LGB-N1':>7s}")
print("-" * 93)

xgb_beats_n1 = lgb_beats_n1 = xgb_beats_r4 = lgb_beats_r4 = 0
for cat, g in res.groupby("category"):
    n1 = wape(g["actual"], g["naive_1w"])
    r4 = wape(g["actual"], g["roll_mean_4"])
    lg = wape(g["actual"], g["lgbm"])
    xg = wape(g["actual"], g["xgboost"])

    xgb_beats_n1 += int(xg < n1)
    lgb_beats_n1 += int(lg < n1)
    xgb_beats_r4 += int(xg < r4)
    lgb_beats_r4 += int(lg < r4)

    print(
        f"{cat:24s} | {g['actual'].mean():5.1f} | {n1:7.2f}% | {r4:6.2f}% | "
        f"{lg:6.2f}% | {xg:6.2f}% | {xg - n1:+6.2f}% | {lg - n1:+6.2f}%"
    )

print("-" * 93)
n_cats = res["category"].nunique()
print(f"Beat naive_1w    -> XGBoost: {xgb_beats_n1}/{n_cats} | LightGBM: {lgb_beats_n1}/{n_cats}")
print(f"Beat roll_mean_4 -> XGBoost: {xgb_beats_r4}/{n_cats} | LightGBM: {lgb_beats_r4}/{n_cats}")

tot = res.groupby("week")[["actual", "naive_1w", "roll_mean_4", "lgbm", "xgboost"]].sum()
ax = tot.plot(
    figsize=(11, 4.2),
    marker="o",
    markersize=3.5,
    title="Track A Final (Log-Delta + L1): Total Weekly Demand (Top 10 Categories)",
)
ax.set_ylabel("Units Sold")
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("processed/demand_backtest_final.png", dpi=150)
plt.show()