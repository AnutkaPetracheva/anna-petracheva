from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from .features import FeatureBuilder
from .metrics import mean_iou_1d

log = logging.getLogger(__name__)


def setup_log() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def fit_cb(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_ev: pd.DataFrame,
    y_ev: np.ndarray,
    cat_idx: list[int],
    seed: int,
    q: float,
) -> CatBoostRegressor:
    tr = Pool(X_tr, y_tr, cat_features=cat_idx)
    ev = Pool(X_ev, y_ev, cat_features=cat_idx)

    params = dict(
        loss_function=f"Quantile:alpha={q}",
        eval_metric=f"Quantile:alpha={q}",
        random_seed=seed,
        iterations=2000,
        learning_rate=0.06,
        depth=7,
        l2_leaf_reg=4.0,
        subsample=0.8,
        od_type="Iter",
        od_wait=100,
        allow_writing_files=False,
        verbose=200,
        thread_count=int(os.environ.get("CB_THREADS", "4")),
    )

    tt = os.environ.get("CB_TASK_TYPE", "CPU").upper()
    if tt == "GPU":
        params.update({"task_type": "GPU", "devices": os.environ.get("CB_DEVICES", "0")})

    m = CatBoostRegressor(**params)
    m.fit(tr, eval_set=ev, use_best_model=True)
    return m


def tune_interval(
    p05: np.ndarray,
    p95: np.ndarray,
    y05: np.ndarray,
    y95: np.ndarray,
) -> tuple[float, float, float]:
    best = -1.0
    best_add = 0.0
    best_mul = 0.0

    for add_val in [0.0, 0.5, 1.0, 2.0]:
        for mul_val in [0.0, 0.05, 0.10, 0.15]:
            w = np.maximum(p95 - p05, 1e-6)
            c = p05 + w / 2.0
            half = (w / 2.0) * (1.0 + mul_val) + (add_val / 2.0)

            a = np.maximum(0.0, c - half)
            b = np.maximum(a + 1e-4, c + half)

            s = mean_iou_1d(y05, y95, a, b)
            if s > best:
                best = s
                best_add = float(add_val)
                best_mul = float(mul_val)

    return float(best), best_add, best_mul


def train(train_csv: str, model_dir: str, seed: int = 322) -> None:
    setup_log()
    mp = Path(model_dir)
    mp.mkdir(parents=True, exist_ok=True)

    log.info("Reading data...")
    df = pd.read_csv(train_csv)
    df["dt"] = pd.to_datetime(df["dt"])

    fb = FeatureBuilder(seed=seed)
    fb.fit(df)

    feat = fb.make_train_with_lags(df)
    feat = fb.add_static(feat)
    feat = fb.fill_missing(feat)

    max_dt = feat["dt"].max()
    split_dt = max_dt - pd.Timedelta(days=14)

    tr = feat[feat["dt"] < split_dt]
    ev = feat[feat["dt"] >= split_dt]

    cols = fb.feature_columns()
    cat_cols = fb.art.cat_features
    cat_idx = [cols.index(c) for c in cat_cols]

    log.info("Train shape: %s, Val shape: %s", tr.shape, ev.shape)

    log.info("Training P05...")
    m05 = fit_cb(
        tr[cols], tr["price_p05"].values,
        ev[cols], ev["price_p05"].values,
        cat_idx, seed, 0.05
    )

    log.info("Training P95...")
    m95 = fit_cb(
        tr[cols], tr["price_p95"].values,
        ev[cols], ev["price_p95"].values,
        cat_idx, seed, 0.95
    )

    log.info("Optimizing IoU on validation...")
    ev_pool = Pool(ev[cols], cat_features=cat_idx)
    p05 = np.maximum(0.0, m05.predict(ev_pool))
    p95 = np.maximum(p05, m95.predict(ev_pool))

    iou, addv, mulv = tune_interval(p05, p95, ev["price_p05"].values, ev["price_p95"].values)
    log.info("Best Val IoU: %.5f | Add: %s, Mul: %s", iou, addv, mulv)

    fb.art.expansion_factor = float(mulv)
    fb.art.expansion_add = float(addv)

    m05.save_model(str(mp / "model_p05.cbm"))
    m95.save_model(str(mp / "model_p95.cbm"))
    joblib.dump(fb.art, mp / "artifacts.pkl")

    (mp / "meta.json").write_text(
        json.dumps({"val_iou": iou, "params": {"add": addv, "mul": mulv}}),
        encoding="utf-8",
    )


def load_models(model_dir: str):
    mp = Path(model_dir)
    art = joblib.load(mp / "artifacts.pkl")

    fb = FeatureBuilder()
    fb.art = art

    m05 = CatBoostRegressor()
    m05.load_model(str(mp / "model_p05.cbm"))

    m95 = CatBoostRegressor()
    m95.load_model(str(mp / "model_p95.cbm"))

    return m05, m95, fb


def predict(train_csv: str, test_csv: str, model_dir: str, out_csv: str) -> None:
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    train_df["dt"] = pd.to_datetime(train_df["dt"])
    test_df["dt"] = pd.to_datetime(test_df["dt"])

    m_low, m_high, fb = load_models(model_dir)

    test_static = fb.add_static(test_df)

    cols = fb.feature_columns()
    cat_cols = fb.art.cat_features
    cat_idx = [cols.index(c) for c in cat_cols]

    histories: dict[int, list[tuple[float, float]]] = {}

    train_sub = train_df[train_df["product_id"].isin(test_static["product_id"].unique())].copy()
    train_sub = train_sub.sort_values("dt")

    w = np.maximum(train_sub["price_p95"] - train_sub["price_p05"], 1e-6)
    train_sub["log_width"] = np.log(w)

    for pid, df_p in train_sub.groupby("product_id"):
        vals = list(zip(df_p["price_p05"].values, df_p["log_width"].values))
        histories[int(pid)] = vals[-14:]

    test_static["pred_p05"] = 0.0
    test_static["pred_p95"] = 0.0

    dates = sorted(test_static["dt"].unique())
    test_static["_orig_idx"] = np.arange(len(test_static))

    exp_mul = getattr(fb.art, "expansion_factor", 0.0)
    exp_add = getattr(fb.art, "expansion_add", 0.0)

    for dt in dates:
        mask = (test_static["dt"] == dt)
        batch = test_static[mask].copy()

        idx = batch["_orig_idx"].values
        pids = batch["product_id"].values

        dyn = []
        for pid, (_, row) in zip(pids, batch.iterrows()):
            hist = histories.get(int(pid), [])
            dyn.append(fb.compute_dynamic_time_features(hist, row))

        dyn_df = pd.DataFrame(dyn, index=batch.index)

        static_cols = [c for c in cols if c in batch.columns and c not in dyn_df.columns]
        X = pd.concat([batch[static_cols], dyn_df], axis=1)

        X = fb.fill_missing(X)
        X = X[cols]

        pool = Pool(X, cat_features=cat_idx)
        p05 = m_low.predict(pool)
        p95 = m_high.predict(pool)

        p05 = np.maximum(0.0, p05)
        p95 = np.maximum(p05 + 1e-4, p95)

        width = p95 - p05
        center = p05 + width / 2.0

        half_new = (width / 2.0) * (1.0 + exp_mul) + (exp_add / 2.0)
        p05_f = np.maximum(0.0, center - half_new)
        p95_f = np.maximum(p05_f + 1e-4, center + half_new)

        test_static.loc[idx, "pred_p05"] = p05_f
        test_static.loc[idx, "pred_p95"] = p95_f

        lw = np.log(np.maximum(p95_f - p05_f, 1e-6))
        for pid, v05, v_lw in zip(pids, p05_f, lw):
            h = histories.get(int(pid), [])
            h.append((float(v05), float(v_lw)))
            if len(h) > 20:
                h.pop(0)
            histories[int(pid)] = h

    sub = test_static[["row_id", "pred_p05", "pred_p95"]].rename(
        columns={"pred_p05": "price_p05", "pred_p95": "price_p95"}
    )
    sub["row_id"] = sub["row_id"].astype(int)
    sub = sub.sort_values("row_id")

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out_csv, index=False)
