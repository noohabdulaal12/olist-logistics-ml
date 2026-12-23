import numpy as np
import polars as pl
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

PARQUET_PATH = "processed/olist_base.parquet"
START_WEEK = pd.Timestamp("2017-01-02")  # Monday, skips sparse 2016 ramp-up
END_WEEK = pd.Timestamp("2018-08-13")    # Trims late-August dataset cutoff taper
TOP_N_CATEGORIES = 10
TEST_WEEKS = 24                          # Final 24 complete weeks evaluated walk-forward


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100.0) if denom > 0 else 0.0


def load_weekly_panel() -> pd.DataFrame:
    lf = (
        pl.scan_parquet(PARQUET_PATH)
        .with_columns([
            pl.col("order_purchase_timestamp").dt.truncate("1w").alias("week"),
            pl.col("category").fill_null("unknown"),
        ])
    )

    top_cats = (
        lf.group_by("category")
        .agg(pl.len().alias("total"))
        .sort("total", descending=True)
        .head(TOP_N_CATEGORIES)
        .collect()["category"]
        .to_list()
    )

    weekly = (
        lf.filter(pl.col("category").is_in(top_cats))
        .group_by(["week", "category"])
        .agg(pl.len().alias("units"))
        .collect()
        .to_pandas()
    )
    weekly["week"] = pd.to_datetime(weekly["week"])

    all_weeks = pd.date_range(START_WEEK, END_WEEK, freq="W-MON")
    grid = pd.MultiIndex.from_product(
        [all_weeks, top_cats], names=["week", "category"]
    )
    panel = (
        weekly.set_index(["week", "category"])
        .reindex(grid, fill_value=0)
        .reset_index()
        .sort_values(["category", "week"])
        .reset_index(drop=True)
    )
    return panel


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values(["category", "week"]).reset_index(drop=True)
    g = df.groupby("category")["units"]

    # Past-only lags
    for lag in [1, 2, 3, 4, 8]:
        df[f"lag_{lag}"] = g.shift(lag)

    # Past-only rolling stats (shifted by 1 before rolling)
    df["roll_mean_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    df["roll_std_4"] = g.transform(lambda s: s.shift(1).rolling(4).std())
    df["roll_mean_8"] = g.transform(lambda s: s.shift(1).rolling(8).mean())

    # Calendar seasonality
    iso_week = df["week"].dt.isocalendar().week.astype(int)
    df["week_sin"] = np.sin(2 * np.pi * iso_week / 52.0)
    df["week_cos"] = np.cos(2 * np.pi * iso_week / 52.0)
    df["month"] = df["week"].dt.month

    # Scale-invariant log-delta target relative to lag_1
    df["target_log_delta"] = np.log1p(df["units"]) - np.log1p(df["lag_1"])

    df = df.dropna().reset_index(drop=True)
    df["category_cat"] = df["category"].astype("category")
    return df


def walk_forward_eval(df: pd.DataFrame):
    feature_cols = [
        "lag_1", "lag_2", "lag_3", "lag_4", "lag_8",
        "roll_mean_4", "roll_std_4", "roll_mean_8",
        "week_sin", "week_cos", "month", "category_cat",
    ]
    weeks = sorted(df["week"].unique())
    test_weeks = weeks[-TEST_WEEKS:]

    records = []
    for target_week in test_weeks:
        train = df[df["week"] < target_week]
        test = df[df["week"] == target_week]

        X_train = train[feature_cols]
        y_train_log_delta = train["target_log_delta"].values
        X_test = test[feature_cols]
        y_test = test["units"].values
        lag_1_test = test["lag_1"].values
        log_lag_1_test = np.log1p(lag_1_test)

        # 1. Simple baselines
        pred_naive1 = lag_1_test
        pred_naive4 = test["lag_4"].values
        pred_roll4 = test["roll_mean_4"].values

        # 2. LightGBM (L1/MAE loss on log-delta, native categorical)
        m_lgb = lgb.LGBMRegressor(
            objective="regression_l1",
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1,
        )
        m_lgb.fit(X_train, y_train_log_delta, categorical_feature=["category_cat"])
        pred_lgb = np.expm1(np.maximum(log_lag_1_test + m_lgb.predict(X_test), 0.0))

        # 3. XGBoost (L1/MAE loss on log-delta, native categorical)
        m_xgb = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            tree_method="hist",
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            enable_categorical=True,
            random_state=42,
            verbosity=0,
        )
        m_xgb.fit(X_train, y_train_log_delta)
        pred_xgb = np.expm1(np.maximum(log_lag_1_test + m_xgb.predict(X_test), 0.0))

        for i in range(len(test)):
            records.append({
                "week": target_week,
                "category": test.iloc[i]["category"],
                "actual": y_test[i],
                "naive_1w": pred_naive1[i],
                "naive_4w": pred_naive4[i],
                "roll_mean_4": pred_roll4[i],
                "lgbm": pred_lgb[i],
                "xgboost": pred_xgb[i],
            })

    res = pd.DataFrame(records)
    print(f"\n=== Final Track A Backtest: Log-Delta + L1 ({len(test_weeks)} weeks, {TOP_N_CATEGORIES} categories) ===")
    print(f"Test range: {test_weeks[0].date()} -> {test_weeks[-1].date()}\n")
    print(f"{'Model':12s} | {'MAE':>7s} | {'RMSE':>7s} | {'WAPE %':>7s}")
    print("-" * 42)
    for col in ["naive_1w", "naive_4w", "roll_mean_4", "lgbm", "xgboost"]:
        mae = mean_absolute_error(res["actual"], res[col])
        rmse = root_mean_squared_error(res["actual"], res[col])
        err_wape = wape(res["actual"].values, res[col].values)
        print(f"{col:12s} | {mae:7.2f} | {rmse:7.2f} | {err_wape:6.2f}%")

    res.to_csv("processed/weekly_demand_predictions.csv", index=False)
    print("\nSaved predictions to processed/weekly_demand_predictions.csv")


if __name__ == "__main__":
    panel = load_weekly_panel()
    feat_df = add_features(panel)
    print(f"Prepared {len(feat_df)} category-week rows across {feat_df['week'].nunique()} weeks.")
    walk_forward_eval(feat_df)