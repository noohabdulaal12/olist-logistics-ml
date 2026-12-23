import heapq
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)

PARQUET_PATH = "processed/olist_base.parquet"
TRAIN_START = pd.Timestamp("2017-01-01")  # 2016 warms up historical counters only
VAL_START = pd.Timestamp("2018-03-01")    # ~3 months validation (early stopping)
TEST_START = pd.Timestamp("2018-06-01")   # ~3 months chronological test set

M_SELLER = 10.0
M_STATE = 20.0
M_ROUTE = 15.0
M_CAT = 20.0


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_order_table() -> pd.DataFrame:
    # Collapse item rows -> 1 row per unique order_id (sorted chronologically)
    df = (
        pl.scan_parquet(PARQUET_PATH)
        .group_by("order_id")
        .agg([
            pl.col("order_purchase_timestamp").first(),
            pl.col("order_delivered_customer_date").first(),
            pl.col("order_estimated_delivery_date").first(),
            pl.col("is_late").first(),
            pl.col("actual_days").first(),
            pl.col("est_days").first(),
            pl.col("customer_state").fill_null("UNK").first(),
            pl.col("seller_id").sort_by("order_item_id").first(),
            pl.col("seller_state").sort_by("order_item_id").fill_null("UNK").first(),
            pl.col("category").sort_by("order_item_id").fill_null("unknown").first(),
            pl.col("seller_lat").sort_by("order_item_id").first(),
            pl.col("seller_lng").sort_by("order_item_id").first(),
            pl.col("cust_lat").first(),
            pl.col("cust_lng").first(),
            pl.len().alias("n_items"),
            pl.col("seller_id").n_unique().alias("n_sellers"),
            pl.col("product_id").n_unique().alias("n_unique_products"),
            pl.col("price").sum().alias("order_price"),
            pl.col("freight_value").sum().alias("order_freight"),
            pl.col("product_weight_g").fill_null(0.0).sum().alias("order_weight_g"),
        ])
        .sort(["order_purchase_timestamp", "order_id"])
        .collect()
        .to_pandas()
    )

    for col in [
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        df[col] = pd.to_datetime(df[col])

    # Static checkout-time features
    df["route"] = df["seller_state"] + "_" + df["customer_state"]
    df["is_same_state"] = (df["seller_state"] == df["customer_state"]).astype(np.int8)
    df["haversine_km"] = haversine_km(
        df["seller_lat"].to_numpy(),
        df["seller_lng"].to_numpy(),
        df["cust_lat"].to_numpy(),
        df["cust_lng"].to_numpy(),
    )
    df["freight_ratio"] = df["order_freight"] / np.maximum(df["order_price"], 0.01)
    df["freight_per_kg"] = df["order_freight"] / np.maximum(df["order_weight_g"] / 1000.0, 0.1)
    df["dist_per_est_day"] = df["haversine_km"] / np.maximum(df["est_days"], 1.0)
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    return df


def add_strict_past_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes strictly past-available historical late rates and transit times.
    An order's outcome (is_late, actual_days) enters the stats ONLY after its
    order_delivered_customer_date < current order_purchase_timestamp.
    """
    n = len(df)
    epoch = pd.Timestamp("2016-01-01")
    p_sec = (df["order_purchase_timestamp"] - epoch).dt.total_seconds().to_numpy()
    d_sec = (df["order_delivered_customer_date"] - epoch).dt.total_seconds().to_numpy()
    is_late = df["is_late"].to_numpy(dtype=np.float64)
    actual_days = df["actual_days"].to_numpy(dtype=np.float64)

    sellers = df["seller_id"].to_numpy()
    states = df["customer_state"].to_numpy()
    routes = df["route"].to_numpy()
    cats = df["category"].to_numpy()

    # Output arrays
    out_seller_rate = np.full(n, np.nan)
    out_seller_days = np.full(n, np.nan)
    out_seller_deliv_cnt = np.zeros(n, dtype=np.float64)
    out_state_rate = np.full(n, np.nan)
    out_route_rate = np.full(n, np.nan)
    out_route_days = np.full(n, np.nan)
    out_cat_rate = np.full(n, np.nan)
    out_global_rate = np.full(n, np.nan)

    # Pure purchase-time volume/congestion counters (zero outcome dependency)
    out_seller_prev_orders = np.zeros(n, dtype=np.float64)
    out_seller_orders_7d = np.zeros(n, dtype=np.float64)
    out_seller_orders_30d = np.zeros(n, dtype=np.float64)
    out_mkt_orders_7d = np.zeros(n, dtype=np.float64)

    # Running delivered-outcome counters: [count, late_sum, actual_days_sum]
    g_cnt = 0.0
    g_late = 0.0
    g_days = 0.0
    s_stats = defaultdict(lambda: [0.0, 0.0, 0.0])
    st_stats = defaultdict(lambda: [0.0, 0.0, 0.0])
    rt_stats = defaultdict(lambda: [0.0, 0.0, 0.0])
    c_stats = defaultdict(lambda: [0.0, 0.0])

    # Purchase-time queues
    s_total_seen = defaultdict(int)
    s_q7 = defaultdict(deque)
    s_q30 = defaultdict(deque)
    mkt_q7 = deque()
    sec_7d = 7 * 86400.0
    sec_30d = 30 * 86400.0

    # Min-heap of completed deliveries: (delivered_sec, order_idx)
    heap = []

    for i in range(n):
        cur_p = p_sec[i]

        # 1. Absorb ONLY orders already delivered strictly before cur_p
        while heap and heap[0][0] < cur_p:
            _, j = heapq.heappop(heap)
            jl = is_late[j]
            jd = actual_days[j]
            g_cnt += 1.0
            g_late += jl
            g_days += jd

            ss = s_stats[sellers[j]]
            ss[0] += 1.0
            ss[1] += jl
            ss[2] += jd

            sts = st_stats[states[j]]
            sts[0] += 1.0
            sts[1] += jl
            sts[2] += jd

            rts = rt_stats[routes[j]]
            rts[0] += 1.0
            rts[1] += jl
            rts[2] += jd

            cs = c_stats[cats[j]]
            cs[0] += 1.0
            cs[1] += jl

        # 2. Read smoothed historical rates & transit times for order i
        s_id = sellers[i]
        st_id = states[i]
        rt_id = routes[i]
        c_id = cats[i]

        if g_cnt > 0:
            g_r = g_late / g_cnt
            g_d = g_days / g_cnt
            out_global_rate[i] = g_r

            ss = s_stats[s_id]
            out_seller_deliv_cnt[i] = ss[0]
            out_seller_rate[i] = (ss[1] + M_SELLER * g_r) / (ss[0] + M_SELLER)
            out_seller_days[i] = (ss[2] + M_SELLER * g_d) / (ss[0] + M_SELLER)

            sts = st_stats[st_id]
            out_state_rate[i] = (sts[1] + M_STATE * g_r) / (sts[0] + M_STATE)

            rts = rt_stats[rt_id]
            out_route_rate[i] = (rts[1] + M_ROUTE * g_r) / (rts[0] + M_ROUTE)
            out_route_days[i] = (rts[2] + M_ROUTE * g_d) / (rts[0] + M_ROUTE)

            cs = c_stats[c_id]
            out_cat_rate[i] = (cs[1] + M_CAT * g_r) / (cs[0] + M_CAT)

        # 3. Read purchase-time congestion counts (excluding order i)
        q7 = s_q7[s_id]
        while q7 and (cur_p - q7[0]) > sec_7d:
            q7.popleft()
        q30 = s_q30[s_id]
        while q30 and (cur_p - q30[0]) > sec_30d:
            q30.popleft()
        while mkt_q7 and (cur_p - mkt_q7[0]) > sec_7d:
            mkt_q7.popleft()

        out_seller_prev_orders[i] = s_total_seen[s_id]
        out_seller_orders_7d[i] = len(q7)
        out_seller_orders_30d[i] = len(q30)
        out_mkt_orders_7d[i] = len(mkt_q7)

        # 4. Register order i after recording its features
        s_total_seen[s_id] += 1
        q7.append(cur_p)
        q30.append(cur_p)
        mkt_q7.append(cur_p)
        if d_sec[i] >= cur_p and actual_days[i] >= 0:
            heapq.heappush(heap, (d_sec[i], i))

    df = df.copy()
    df["global_hist_rate"] = out_global_rate
    df["seller_hist_rate"] = out_seller_rate
    df["seller_hist_days"] = out_seller_days
    df["seller_deliv_cnt"] = out_seller_deliv_cnt
    df["state_hist_rate"] = out_state_rate
    df["route_hist_rate"] = out_route_rate
    df["route_hist_days"] = out_route_days
    df["cat_hist_rate"] = out_cat_rate
    df["seller_eta_buffer"] = df["est_days"] - df["seller_hist_days"]
    df["route_eta_buffer"] = df["est_days"] - df["route_hist_days"]
    df["seller_prev_orders"] = out_seller_prev_orders
    df["seller_orders_7d"] = out_seller_orders_7d
    df["seller_orders_30d"] = out_seller_orders_30d
    df["mkt_orders_7d"] = out_mkt_orders_7d
    return df


def print_monthly_summary(df: pd.DataFrame):
    m = (
        df.assign(ym=df["order_purchase_timestamp"].dt.to_period("M"))
        .groupby("ym")["is_late"]
        .agg(["count", "mean"])
    )
    print("\n=== Monthly Order Count & Late Rate (Check Regime Shifts) ===")
    for ym, row in m.iterrows():
        print(f"  {str(ym):7s} | orders: {int(row['count']):5d} | late: {row['mean']*100:5.2f}%")


def train_and_eval(df: pd.DataFrame):
    # Assign shared categorical dtypes across all splits before slicing
    cat_cols = ["category", "customer_state", "seller_state"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    feature_cols = [
        "est_days",
        "haversine_km",
        "dist_per_est_day",
        "is_same_state",
        "n_items",
        "n_sellers",
        "n_unique_products",
        "order_price",
        "order_freight",
        "order_weight_g",
        "freight_ratio",
        "freight_per_kg",
        "purchase_month",
        "purchase_dow",
        "purchase_hour",
        "seller_hist_rate",
        "seller_hist_days",
        "seller_deliv_cnt",
        "seller_eta_buffer",
        "state_hist_rate",
        "route_hist_rate",
        "route_hist_days",
        "route_eta_buffer",
        "cat_hist_rate",
        "seller_prev_orders",
        "seller_orders_7d",
        "seller_orders_30d",
        "mkt_orders_7d",
        *cat_cols,
    ]

    usable = df[df["order_purchase_timestamp"] >= TRAIN_START].reset_index(drop=True)
    print_monthly_summary(usable)

    train = usable[usable["order_purchase_timestamp"] < VAL_START]
    val = usable[
        (usable["order_purchase_timestamp"] >= VAL_START)
        & (usable["order_purchase_timestamp"] < TEST_START)
    ]
    test = usable[usable["order_purchase_timestamp"] >= TEST_START]

    print(f"\nSplit sizes:")
    print(f"  Train (< {VAL_START.date()}): {len(train):6d} orders | late: {train['is_late'].mean()*100:.2f}%")
    print(f"  Val   ({VAL_START.date()}..{(TEST_START - pd.Timedelta(days=1)).date()}): {len(val):6d} orders | late: {val['is_late'].mean()*100:.2f}%")
    print(f"  Test  (>= {TEST_START.date()}): {len(test):6d} orders | late: {test['is_late'].mean()*100:.2f}%")

    X_train, y_train = train[feature_cols], train["is_late"].to_numpy()
    X_val, y_val = val[feature_cols], val["is_late"].to_numpy()
    X_test, y_test = test[feature_cols], test["is_late"].to_numpy()

    # 1. Baselines (strictly past-available)
    train_rate = float(y_train.mean())
    preds = {
        "global_rate": np.full(len(test), train_rate),
        "state_hist": test["state_hist_rate"].fillna(train_rate).to_numpy(),
        "seller_hist": test["seller_hist_rate"].fillna(train_rate).to_numpy(),
    }

    # 2. LightGBM (calibrated probability via binary_logloss)
    m_lgb = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
    )
    m_lgb.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    preds["lgbm"] = m_lgb.predict_proba(X_test)[:, 1]

    # 3. XGBoost (calibrated probability via logloss)
    m_xgb = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=5,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        early_stopping_rounds=50,
        enable_categorical=True,
        random_state=42,
    )
    m_xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    preds["xgboost"] = m_xgb.predict_proba(X_test)[:, 1]

    print(f"\n=== Chronological Test Evaluation ({TEST_START.date()} -> {test['order_purchase_timestamp'].max().date()}) ===")
    print(f"Best iterations -> LightGBM: {m_lgb.best_iteration_} | XGBoost: {m_xgb.best_iteration}\n")
    print(f"{'Model':13s} | {'ROC-AUC':>7s} | {'PR-AUC':>7s} | {'LogLoss':>7s} | {'Brier':>7s}")
    print("-" * 53)
    for name, p in preds.items():
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        roc = roc_auc_score(y_test, p_clip)
        pr = average_precision_score(y_test, p_clip)
        ll = log_loss(y_test, p_clip)
        br = brier_score_loss(y_test, p_clip)
        print(f"{name:13s} | {roc:7.4f} | {pr:7.4f} | {ll:7.4f} | {br:7.4f}")

    # Top feature importances from LightGBM
    imp = (
        pd.Series(m_lgb.booster_.feature_importance(importance_type="gain"), index=feature_cols)
        .sort_values(ascending=False)
        .head(12)
    )
    print("\n=== Top 12 LightGBM Features (by gain) ===")
    for feat, val_gain in imp.items():
        print(f"  {feat:22s}: {val_gain:10.1f}")

    out_df = test[["order_id", "order_purchase_timestamp", "seller_state", "customer_state", "is_late"]].copy()
    for name, p in preds.items():
        out_df[f"pred_{name}"] = p
    out_df.to_csv("processed/late_delivery_predictions.csv", index=False)
    print("\nSaved predictions to processed/late_delivery_predictions.csv")


if __name__ == "__main__":
    orders = load_order_table()
    print(f"Loaded {len(orders)} unique delivered orders ({orders['order_purchase_timestamp'].min().date()} -> {orders['order_purchase_timestamp'].max().date()}).")
    orders = add_strict_past_features(orders)
    train_and_eval(orders)