from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


@dataclass
class Artifacts:
    product_stats: pd.DataFrame
    cat3_stats: pd.DataFrame
    cat3_dow_stats: pd.DataFrame
    cat3_month_stats: pd.DataFrame

    scaler: StandardScaler
    pca: PCA
    kmeans: KMeans
    product_cluster: Dict[int, int]
    cat3_cluster: Dict[int, int]

    cat_features: List[str]

    expansion_factor: float = 0.0
    expansion_add: float = 0.0


class FeatureBuilder:
    def __init__(self, seed: int = 322):
        self.seed = seed
        self.art: Artifacts | None = None

    @staticmethod
    def _to_dt(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["dt"] = pd.to_datetime(out["dt"])
        return out

    @staticmethod
    def _add_cyc(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7.0)
        out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7.0)
        out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12.0)
        out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12.0)
        out["is_weekend"] = (out["dow"] >= 5).astype(int)
        out["holiday_x_activity"] = out["holiday_flag"] * out["activity_flag"]
        return out

    def fit(self, train: pd.DataFrame, alpha_width: float = 1.0) -> Artifacts:
        df = self._to_dt(train)

        df["width"] = np.maximum(df["price_p95"] - df["price_p05"], 1e-6)
        df["log_width"] = np.log(df["width"])

        product_stats = (
            df.groupby("product_id")
            .agg(
                prod_mean_low=("price_p05", "mean"),
                prod_std_low=("price_p05", "std"),
                prod_mean_logw=("log_width", "mean"),
            )
            .reset_index()
        ).fillna(0)

        cat3_stats = (
            df.groupby("third_category_id")
            .agg(
                cat3_mean_low=("price_p05", "mean"),
                cat3_mean_logw=("log_width", "mean"),
            )
            .reset_index()
        )

        cat3_dow_stats = (
            df.groupby(["third_category_id", "dow"])
            .agg(
                cat3dow_med_low=("price_p05", "median"),
                cat3dow_med_logw=("log_width", "median"),
            )
            .reset_index()
        )

        cat3_month_stats = (
            df.groupby(["third_category_id", "month"])
            .agg(
                cat3m_med_low=("price_p05", "median"),
                cat3m_med_logw=("log_width", "median"),
            )
            .reset_index()
        )

        profile = (
            df.groupby("product_id")
            .agg(
                mean_low=("price_p05", "mean"),
                std_low=("price_p05", "std"),
                mean_width=("width", "mean"),
                mean_nstores=("n_stores", "mean"),
                third_category_id=("third_category_id", "first"),
            )
            .reset_index()
        ).fillna(0)

        X = profile[["mean_low", "std_low", "mean_width", "mean_nstores"]].values
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)

        pca = PCA(n_components=2, random_state=self.seed)
        Xp = pca.fit_transform(Xs)

        kmeans = KMeans(n_clusters=10, random_state=self.seed, n_init=10)
        clusters = kmeans.fit_predict(Xp)

        product_cluster = dict(zip(profile["product_id"].tolist(), clusters.tolist()))

        tmp = profile[["product_id", "third_category_id"]].copy()
        tmp["cluster"] = tmp["product_id"].map(product_cluster)
        cat3_cluster = (
            tmp.groupby("third_category_id")["cluster"]
            .agg(lambda s: int(s.mode()[0]) if not s.mode().empty else 0)
            .to_dict()
        )

        cat_features = [
            "product_id",
            "management_group_id",
            "first_category_id",
            "second_category_id",
            "third_category_id",
            "cluster_id",
        ]

        self.art = Artifacts(
            product_stats=product_stats,
            cat3_stats=cat3_stats,
            cat3_dow_stats=cat3_dow_stats,
            cat3_month_stats=cat3_month_stats,
            scaler=scaler,
            pca=pca,
            kmeans=kmeans,
            product_cluster=product_cluster,
            cat3_cluster=cat3_cluster,
            cat_features=cat_features,
            expansion_factor=0.0,
            expansion_add=0.0,
        )
        return self.art

    def add_static(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.art is None:
            raise RuntimeError("Run fit() first")

        out = self._to_dt(df)
        out = self._add_cyc(out)
        a = self.art

        out["cluster_id"] = out["product_id"].map(a.product_cluster)
        out["cluster_id"] = (
            out["cluster_id"]
            .fillna(out["third_category_id"].map(a.cat3_cluster))
            .fillna(0)
            .astype(int)
        )

        out = out.merge(a.product_stats, on="product_id", how="left")
        out = out.merge(a.cat3_stats, on="third_category_id", how="left")
        out = out.merge(a.cat3_dow_stats, on=["third_category_id", "dow"], how="left")
        out = out.merge(a.cat3_month_stats, on=["third_category_id", "month"], how="left")

        out["cat3_mean_low"] = out["cat3_mean_low"].fillna(0)
        out["prod_mean_low"] = out["prod_mean_low"].fillna(out["cat3_mean_low"])
        out["prod_std_low"] = out["prod_std_low"].fillna(0)

        out["cat3dow_med_low"] = out["cat3dow_med_low"].fillna(out["cat3_mean_low"])
        out["cat3dow_med_logw"] = out["cat3dow_med_logw"].fillna(-2.0)
        out["cat3m_med_low"] = out["cat3m_med_low"].fillna(out["cat3_mean_low"])
        out["cat3m_med_logw"] = out["cat3m_med_logw"].fillna(-2.0)

        return out

    def make_train_with_lags(self, train: pd.DataFrame) -> pd.DataFrame:
        return FeatureBuilder.add_train_time_features(train)

    @staticmethod
    def add_train_time_features(train: pd.DataFrame) -> pd.DataFrame:
        df = train.copy()
        df["dt"] = pd.to_datetime(df["dt"])

        df["width"] = np.maximum(df["price_p95"] - df["price_p05"], 1e-6)
        df["log_width"] = np.log(df["width"])

        df = df.sort_values(["product_id", "dt"])
        g = df.groupby("product_id", sort=False)

        df["lag1_low"] = g["price_p05"].shift(1)
        df["lag7_low"] = g["price_p05"].shift(7)
        df["lag14_low"] = g["price_p05"].shift(14)

        df["lag1_logw"] = g["log_width"].shift(1)

        df["roll7_mean_low"] = g["price_p05"].shift(1).rolling(7).mean()
        df["roll7_std_low"] = g["price_p05"].shift(1).rolling(7).std().fillna(0)

        return df

    @staticmethod
    def compute_dynamic_time_features(hist: List[Tuple[float, float]], row_static: pd.Series) -> Dict[str, float]:
        base_low = float(row_static["cat3dow_med_low"])
        base_logw = float(row_static["cat3dow_med_logw"])

        def get(idx: int, j: int, default: float) -> float:
            if len(hist) >= idx:
                return float(hist[-idx][j])
            return float(default)

        lag1_low = get(1, 0, base_low)
        lag7_low = get(7, 0, base_low)
        lag14_low = get(14, 0, base_low)
        lag1_logw = get(1, 1, base_logw)

        if len(hist) > 0:
            last7 = [x[0] for x in hist[-7:]]
            roll7_mean_low = float(np.mean(last7))
            roll7_std_low = float(np.std(last7)) if len(last7) > 1 else 0.0
        else:
            roll7_mean_low = float(base_low)
            roll7_std_low = 0.0

        return {
            "lag1_low": lag1_low,
            "lag7_low": lag7_low,
            "lag14_low": lag14_low,
            "lag1_logw": lag1_logw,
            "roll7_mean_low": roll7_mean_low,
            "roll7_std_low": roll7_std_low,
        }

    def fill_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        if "cat3_mean_low" in out.columns:
            out["lag1_low"] = out["lag1_low"].fillna(out["cat3_mean_low"])
            out["lag7_low"] = out["lag7_low"].fillna(out["cat3_mean_low"])
            out["lag14_low"] = out["lag14_low"].fillna(out["cat3_mean_low"])
            out["roll7_mean_low"] = out["roll7_mean_low"].fillna(out["cat3_mean_low"])

        out = out.fillna(0.0)

        eps = 1e-4
        out["trend_1_7"] = out["lag1_low"] - out["lag7_low"]
        out["trend_ratio_1_7"] = out["lag1_low"] / (out["lag7_low"] + eps)
        out["rel_price_cat3"] = out["lag1_low"] / (out["cat3_mean_low"] + eps)
        out["rel_price_prod"] = out["lag1_low"] / (out["prod_mean_low"] + eps)
        out["is_volatile"] = (out["roll7_std_low"] > 0.1).astype(int)

        return out

    def feature_columns(self) -> List[str]:
        cat = self.art.cat_features if self.art else []
        num = [
            "n_stores",
            "precpt",
            "avg_temperature",
            "holiday_flag",
            "activity_flag",
            "dow_sin",
            "dow_cos",
            "month_sin",
            "month_cos",
            "is_weekend",
            "holiday_x_activity",
            "prod_mean_low",
            "prod_std_low",
            "cat3_mean_low",
            "cat3dow_med_low",
            "cat3m_med_low",
            "lag1_low",
            "lag7_low",
            "lag14_low",
            "lag1_logw",
            "roll7_mean_low",
            "roll7_std_low",
            "trend_1_7",
            "trend_ratio_1_7",
            "rel_price_cat3",
            "rel_price_prod",
            "is_volatile",
        ]
        return cat + num

    def fill_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        out = self.fill_derived_features(df)

        for c in self.feature_columns():
            if c not in out.columns:
                out[c] = 0.0
            if c in self.art.cat_features:
                out[c] = out[c].fillna(0).astype(int)
            else:
                out[c] = out[c].fillna(0.0)

        return out
