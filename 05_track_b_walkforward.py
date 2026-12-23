import heapq
import inspect
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import polars as pl
import lightgbm as lgb
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PARQUET_PATH = "processed/olist_base.parquet"
TRAIN_START = pd.Timestamp("2017-01-01")
TEST_MONTHS = ["2018-06-01", "2018-07-01", "2018-08-01"]
MATURITY_DAYS = 21          # Avoid right-censoring orders still in transit at retrain date
RECENCY_HALF_LIFE_DAYS = 90.0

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


def recency_weights(
    ts: pd.Series, ref_time: pd.Timestamp, half_life_days: float = RECENCY_HALF_LIFE_DAYS
) -> np.ndarray:
    age_days = np.maximum((ref_time - ts).dt.total_seconds().to_numpy() / 86400.0, 0.0)
    w = np.power(0.5, age_days / half_life_days)
    return w / np.mean(w)


def load_order_table() -> pd.DataFrame:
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
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.day_of_week
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    return df


def add_rolling30_delivery_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Exact 30-day sliding window of recently delivered outcomes.
    An order enters ONLY when delivered_date < current purchase_timestamp,
    and exits once delivered_date < current purchase_timestamp - 30 days.
    """
    n = len(df)
    epoch = pd.Timestamp("2016-01-01")
    p_sec = (df["order_purchase_timestamp"] - epoch).dt.total_seconds().to_numpy()
    d_sec = (df["order_delivered_customer_date"] - epoch).dt.total_seconds().to_numpy()
    is_late = df["is_late"].to_numpy(dtype=np.int64)
    actual_days = np.rint(df["actual_days"].to_numpy(dtype=np.float64)).astype(np.int64)

    sellers = df["seller_id"].to_numpy()
    states = df["customer_state"].to_numpy()
    routes = df["route"].to_numpy()
    cats = df["category"].to_numpy()

    out_g_rate30 = np.full(n, np.nan)
    out_g_days30 = np.full(n, np.nan)
    out_st_rate30 = np.full(n, np.nan)
    out_st_days30 = np.full(n, np.nan)
    out_rt_rate30 = np.full(n, np.nan)
    out_rt_days30 = np.full(n, np.nan)
    out_s_rate30 = np.full(n, np.nan)
    out_s_days30 = np.full(n, np.nan)
    out_s_deliv30 = np.zeros(n, dtype=np.float64)
    out_c_rate30 = np.full(n, np.nan)

    out_s_orders_7d = np.zeros(n, dtype=np.float64)
    out_s_orders_30d = np.zeros(n, dtype=np.float64)

    g_cnt = 0
    g_late = 0
    g_days = 0
    s_stats = defaultdict(lambda: [0, 0, 0])
    st_stats = defaultdict(lambda: [0, 0, 0])
    rt_stats = defaultdict(lambda: [0, 0, 0])
    c_stats = defaultdict(lambda: [0, 0])

    s_q7 = defaultdict(deque)
    s_q30 = defaultdict(deque)
    sec_7d = 7 * 86400.0
    sec_30d = 30 * 86400.0

    heap = []
    recent_30d = deque()

    for i in range(n):
        cur_p = p_sec[i]

        while heap and heap[0][0] < cur_p:
            dt_j, j = heapq.heappop(heap)
            jl = int(is_late[j])
            jd = int(actual_days[j])
            recent_30d.append((dt_j, j))

            g_cnt += 1
            g_late += jl
            g_days += jd

            ss = s_stats[sellers[j]]
            ss[0] += 1; ss[1] += jl; ss[2] += jd
            sts = st_stats[states[j]]
            sts[0] += 1; sts[1] += jl; sts[2] += jd
            rts = rt_stats[routes[j]]
            rts[0] += 1; rts[1] += jl; rts[2] += jd
            cs = c_stats[cats[j]]
            cs[0] += 1; cs[1] += jl

        cutoff_30d = cur_p - sec_30d
        while recent_30d and recent_30d[0][0] < cutoff_30d:
            _, j = recent_30d.popleft()
            jl = int(is_late[j])
            jd = int(actual_days[j])

            g_cnt -= 1
            g_late -= jl
            g_days -= jd

            ss = s_stats[sellers[j]]
            ss[0] -= 1; ss[1] -= jl; ss[2] -= jd
            sts = st_stats[states[j]]
            sts[0] -= 1; sts[1] -= jl; sts[2] -= jd
            rts = rt_stats[routes[j]]
            rts[0] -= 1; rts[1] -= jl; rts[2] -= jd
            cs = c_stats[cats[j]]
            cs[0] -= 1; cs[1] -= jl

        s_id, st_id, rt_id, c_id = sellers[i], states[i], routes[i], cats[i]
        if g_cnt > 0:
            gr = g_late / g_cnt
            gd = g_days / g_cnt
            out_g_rate30[i] = gr
            out_g_days30[i] = gd

            sts = st_stats[st_id]
            str_ = (sts[1] + M_STATE * gr) / (sts[0] + M_STATE)
            std_ = (sts[2] + M_STATE * gd) / (sts[0] + M_STATE)
            out_st_rate30[i] = str_
            out_st_days30[i] = std_

            rts = rt_stats[rt_id]
            out_rt_rate30[i] = (rts[1] + M_ROUTE * str_) / (rts[0] + M_ROUTE)
            out_rt_days30[i] = (rts[2] + M_ROUTE * std_) / (rts[0] + M_ROUTE)

            ss = s_stats[s_id]
            out_s_deliv30[i] = ss[0]
            out_s_rate30[i] = (ss[1] + M_SELLER * gr) / (ss[0] + M_SELLER)
            out_s_days30[i] = (ss[2] + M_SELLER * gd) / (ss[0] + M_SELLER)

            cs = c_stats[c_id]
            out_c_rate30[i] = (cs[1] + M_CAT * gr) / (cs[0] + M_CAT)

        q7 = s_q7[s_id]
        while q7 and (cur_p - q7[0]) > sec_7d:
            q7.popleft()
        q30 = s_q30[s_id]
        while q30 and (cur_p - q30[0]) > sec_30d:
            q30.popleft()
        out_s_orders_7d[i] = len(q7)
        out_s_orders_30d[i] = len(q30)

        q7.append(cur_p)
        q30.append(cur_p)
        if d_sec[i] >= cur_p and actual_days[i] >= 0:
            heapq.heappush(heap, (d_sec[i], i))

    df = df.copy()
    df["global_roll30_rate"] = out_g_rate30
    df["global_roll30_days"] = out_g_days30
    df["state_roll30_rate"] = out_st_rate30
    df["state_roll30_days"] = out_st_days30
    df["route_roll30_rate"] = out_rt_rate30
    df["route_roll30_days"] = out_rt_days30
    df["seller_roll30_rate"] = out_s_rate30
    df["seller_roll30_days"] = out_s_days30
    df["seller_deliv_30d"] = out_s_deliv30
    df["cat_roll30_rate"] = out_c_rate30
    df["seller_eta_buffer_30d"] = df["est_days"] - df["seller_roll30_days"]
    df["route_eta_buffer_30d"] = df["est_days"] - df["route_roll30_days"]
    df["seller_orders_7d"] = out_s_orders_7d
    df["seller_orders_30d"] = out_s_orders_30d
    return df


def fit_lgb_compat(model, X_tr, y_tr, X_va, y_va, cat_cols, sample_weight=None):
    params = inspect.signature(model.fit).parameters
    callbacks = [lgb.early_stopping(40, verbose=False)]
    kwargs = {
        "sample_weight": sample_weight,
        "categorical_feature": cat_cols,
        "callbacks": callbacks,
    }
    if "eval_X" in params:
        model.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, **kwargs)
    else:
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], **kwargs)
    return model


def build_cal_features(p50: np.ndarray, p85: np.ndarray, est: np.ndarray) -> np.ndarray:
    margin_p50 = p50 - est
    margin_p85 = p85 - est
    ratio_p50 = p50 / np.maximum(est, 1.0)
    spread = np.log1p(np.maximum(p85 - p50, 0.0))
    return np.column_stack([margin_p50, margin_p85, ratio_p50, spread])


def run_walk_forward(df: pd.DataFrame):
    cat_cols = ["category", "customer_state", "seller_state"]
    for c in cat_cols:
        df[c] = df[c].astype("category")

    eta_features = [
        "haversine_km",
        "is_same_state",
        "n_items",
        "n_sellers",
        "n_unique_products",
        "order_price",
        "order_freight",
        "order_weight_g",
        "freight_ratio",
        "freight_per_kg",
        "purchase_dow",
        "purchase_hour",
        "global_roll30_days",
        "state_roll30_days",
        "route_roll30_days",
        "seller_roll30_days",
        "seller_deliv_30d",
        "seller_orders_7d",
        "seller_orders_30d",
        *cat_cols,
    ]
    late_features = eta_features + [
        "est_days",
        "dist_per_est_day",
        "global_roll30_rate",
        "state_roll30_rate",
        "route_roll30_rate",
        "seller_roll30_rate",
        "cat_roll30_rate",
        "seller_eta_buffer_30d",
        "route_eta_buffer_30d",
    ]

    usable = df[df["order_purchase_timestamp"] >= TRAIN_START].reset_index(drop=True)
    all_parts = []

    print(
        f"=== Monthly Walk-Forward Retraining "
        f"(maturity={MATURITY_DAYS}d, half-life={RECENCY_HALF_LIFE_DAYS:.0f}d) ==="
    )
    for m_str in TEST_MONTHS:
        m_start = pd.Timestamp(m_str)
        m_end = m_start + pd.offsets.MonthBegin(1)
        purch_cutoff = m_start - pd.Timedelta(days=MATURITY_DAYS)

        avail = usable[
            (usable["order_purchase_timestamp"] < purch_cutoff)
            & (usable["order_delivered_customer_date"] < m_start)
        ].reset_index(drop=True)
        test = usable[
            (usable["order_purchase_timestamp"] >= m_start)
            & (usable["order_purchase_timestamp"] < m_end)
        ].copy()

        split_idx = int(len(avail) * 0.85)
        tr = avail.iloc[:split_idx]
        va = avail.iloc[split_idx:]

        w_tr = recency_weights(tr["order_purchase_timestamp"], m_start)
        w_va = recency_weights(va["order_purchase_timestamp"], m_start, half_life_days=60.0)

        print(
            f"  Month {m_start.strftime('%Y-%m')} | Train: {len(tr):5d} | Val: {len(va):5d} "
            f"| Test: {len(test):5d} (late: {test['is_late'].mean()*100:5.2f}%)"
        )

        # ------------------------------------------------------------------
        # OPTION 2: Recency-Weighted Physical Transit Time Regression
        # ------------------------------------------------------------------
        X_tr_e, y_tr_e = tr[eta_features], tr["actual_days"].to_numpy(dtype=np.float64)
        X_va_e, y_va_e = va[eta_features], va["actual_days"].to_numpy(dtype=np.float64)
        X_te_e = test[eta_features]

        eta_lgb = fit_lgb_compat(
            lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=800,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=42,
                verbose=-1,
            ),
            X_tr_e, y_tr_e, X_va_e, y_va_e, cat_cols, sample_weight=w_tr,
        )
        eta_lgb_p85 = fit_lgb_compat(
            lgb.LGBMRegressor(
                objective="quantile",
                alpha=0.85,
                n_estimators=800,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=42,
                verbose=-1,
            ),
            X_tr_e, y_tr_e, X_va_e, y_va_e, cat_cols, sample_weight=w_tr,
        )
        eta_xgb = xgb.XGBRegressor(
            objective="reg:absoluteerror",
            eval_metric="mae",
            tree_method="hist",
            n_estimators=800,
            learning_rate=0.04,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            early_stopping_rounds=40,
            enable_categorical=True,
            random_state=42,
        )
        eta_xgb.fit(
            X_tr_e, y_tr_e, sample_weight=w_tr, eval_set=[(X_va_e, y_va_e)], verbose=False
        )

        pred_p50_va = np.clip(eta_lgb.predict(X_va_e), 1.0, None)
        pred_p85_va = np.maximum(eta_lgb_p85.predict(X_va_e), pred_p50_va)

        pred_p50_te = np.clip(eta_lgb.predict(X_te_e), 1.0, None)
        pred_p85_te = np.maximum(eta_lgb_p85.predict(X_te_e), pred_p50_te)
        pred_xgb_te = np.clip(eta_xgb.predict(X_te_e), 1.0, None)

        # ------------------------------------------------------------------
        # OPTION 1: Recency-Weighted Direct Classifiers & 2-Stage Calibrator
        # ------------------------------------------------------------------
        X_tr_l, y_tr_l = tr[late_features], tr["is_late"].to_numpy(dtype=np.int64)
        X_va_l, y_va_l = va[late_features], va["is_late"].to_numpy(dtype=np.int64)
        X_te_l = test[late_features]

        clf_lgb = fit_lgb_compat(
            lgb.LGBMClassifier(
                objective="binary",
                n_estimators=800,
                learning_rate=0.03,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=2.0,
                random_state=42,
                verbose=-1,
            ),
            X_tr_l, y_tr_l, X_va_l, y_va_l, cat_cols, sample_weight=w_tr,
        )
        clf_xgb = xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=800,
            learning_rate=0.03,
            max_depth=5,
            min_child_weight=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            early_stopping_rounds=40,
            enable_categorical=True,
            random_state=42,
        )
        clf_xgb.fit(
            X_tr_l, y_tr_l, sample_weight=w_tr, eval_set=[(X_va_l, y_va_l)], verbose=False
        )

        # 2-Stage policy-agnostic calibrator: median & P85 transit vs promised est_days
        est_va = va["est_days"].to_numpy(dtype=np.float64)
        est_te = test["est_days"].to_numpy(dtype=np.float64)
        X_cal_va = build_cal_features(pred_p50_va, pred_p85_va, est_va)
        X_cal_te = build_cal_features(pred_p50_te, pred_p85_te, est_te)

        cal = make_pipeline(StandardScaler(), LogisticRegression())
        cal.fit(X_cal_va, y_va_l, logisticregression__sample_weight=w_va)

        part = test[[
            "order_id", "order_purchase_timestamp", "customer_state",
            "actual_days", "est_days", "is_late",
            "global_roll30_rate", "state_roll30_rate", "route_roll30_days",
        ]].copy()
        part["ym"] = m_start.strftime("%Y-%m")
        part["eta_olist"] = part["est_days"]
        part["eta_route30"] = part["route_roll30_days"].fillna(y_tr_e.mean())
        part["eta_lgbm"] = pred_p50_te
        part["eta_lgbm_p85"] = pred_p85_te
        part["eta_xgboost"] = pred_xgb_te

        part["late_global30"] = part["global_roll30_rate"].fillna(y_tr_l.mean())
        part["late_state30"] = part["state_roll30_rate"].fillna(y_tr_l.mean())
        part["late_lgbm"] = clf_lgb.predict_proba(X_te_l)[:, 1]
        part["late_xgboost"] = clf_xgb.predict_proba(X_te_l)[:, 1]
        part["late_eta2stage"] = cal.predict_proba(X_cal_te)[:, 1]
        all_parts.append(part)

    res = pd.concat(all_parts, ignore_index=True)

    # ======================================================================
    # REPORT OPTION 2: ETA Regression
    # ======================================================================
    y_days = res["actual_days"].to_numpy(dtype=np.float64)
    print("\n=== OPTION 2: Walk-Forward Delivery ETA Regression (2018-06 -> 2018-08) ===")
    print(f"{'Model':14s} | {'MAE (d)':>7s} | {'RMSE (d)':>8s} | {'Bias (d)':>8s} | {'Within ±3d':>10s}")
    print("-" * 58)
    for name, col in [
        ("olist_est_days", "eta_olist"),
        ("route_roll30", "eta_route30"),
        ("lgbm_eta", "eta_lgbm"),
        ("xgboost_eta", "eta_xgboost"),
    ]:
        p = res[col].to_numpy(dtype=np.float64)
        mae = mean_absolute_error(y_days, p)
        rmse = root_mean_squared_error(y_days, p)
        bias = float(np.mean(p - y_days))
        w3 = float(np.mean(np.abs(p - y_days) <= 3.0) * 100.0)
        print(f"{name:14s} | {mae:7.2f} | {rmse:8.2f} | {bias:+8.2f} | {w3:9.1f}%")

    # ======================================================================
    # REPORT OPTION 1: Late Delivery Classification
    # ======================================================================
    y_late = res["is_late"].to_numpy(dtype=np.int64)
    print("\n=== OPTION 1: Walk-Forward Late Delivery Classification (2018-06 -> 2018-08) ===")
    print(f"{'Model':14s} | {'ROC-AUC':>7s} | {'PR-AUC':>7s} | {'LogLoss':>7s} | {'Brier':>7s}")
    print("-" * 54)
    for name, col in [
        ("global_roll30", "late_global30"),
        ("state_roll30", "late_state30"),
        ("lgbm_clf", "late_lgbm"),
        ("xgboost_clf", "late_xgboost"),
        ("eta_2stage", "late_eta2stage"),
    ]:
        p = np.clip(res[col].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
        print(
            f"{name:14s} | {roc_auc_score(y_late, p):7.4f} | "
            f"{average_precision_score(y_late, p):7.4f} | "
            f"{log_loss(y_late, p):7.4f} | {brier_score_loss(y_late, p):7.4f}"
        )

    print("\n=== Option 1 Monthly Breakdown (ROC-AUC & Calibration) ===")
    print(
        f"{'Month':7s} | {'Actual':>6s} | {'2StgMean':>8s} | {'state30':>7s} | "
        f"{'lgbm':>7s} | {'xgb':>7s} | {'eta2stg':>7s}"
    )
    print("-" * 67)
    for ym, g in res.groupby("ym"):
        yl = g["is_late"].to_numpy()
        print(
            f"{ym:7s} | {yl.mean()*100:5.2f}% | {g['late_eta2stage'].mean()*100:7.2f}% | "
            f"{roc_auc_score(yl, g['late_state30']):7.4f} | "
            f"{roc_auc_score(yl, g['late_lgbm']):7.4f} | "
            f"{roc_auc_score(yl, g['late_xgboost']):7.4f} | "
            f"{roc_auc_score(yl, g['late_eta2stage']):7.4f}"
        )

    res.to_csv("processed/track_b_walkforward_predictions.csv", index=False)
    print("\nSaved predictions to processed/track_b_walkforward_predictions.csv")


if __name__ == "__main__":
    orders = load_order_table()
    orders = add_rolling30_delivery_features(orders)
    run_walk_forward(orders)