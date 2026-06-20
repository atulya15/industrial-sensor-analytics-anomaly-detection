"""Feature engineering pipeline extracted from the notebook."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold

from src.config import (
    DATE_COL,
    ID_COL,
    IFOREST_SAMPLE,
    LOG_EPS,
    ROLL_BASE_COLS,
    ROLLING_WINDOW,
    SEED,
    TARGET,
)


def _season(month: pd.Series) -> pd.Series:
    m = month.astype(int)
    return np.select(
        [m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])],
        [0, 1, 2],
        default=3,
    ).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Core transforms (no rolling / Isolation Forest)."""
    out = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(out[DATE_COL]):
        out[DATE_COL] = pd.to_datetime(out[DATE_COL])

    out["logX3"] = np.log(out["X3"].clip(lower=LOG_EPS)).round().astype(int)
    out["logX4"] = np.log(out["X4"].clip(lower=LOG_EPS)).round().astype(int)
    out["logX5"] = np.log1p(out["X5"])

    dt = out[DATE_COL]
    out["year"] = dt.dt.year
    out["month"] = dt.dt.month
    out["dayofweek"] = dt.dt.dayofweek
    out["quarter"] = dt.dt.quarter
    out["dayofyear"] = dt.dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    out["season"] = _season(out["month"])

    out["logX3_logX4_sum"] = out["logX3"] + out["logX4"]
    out["logX3_logX4_diff"] = out["logX3"] - out["logX4"]
    out["X1_X2_ratio"] = out["X1"] / (out["X2"] + LOG_EPS)
    out["X1_logX3"] = out["X1"] * out["logX3"]
    out["X2_logX4"] = out["X2"] * out["logX4"]

    out["X1_sq"] = out["X1"] ** 2
    out["X2_sq"] = out["X2"] ** 2
    out["logX3_sq"] = out["logX3"] ** 2
    out["logX4_sq"] = out["logX4"] ** 2
    out["logX5_sq"] = out["logX5"] ** 2

    return out


def add_rolling_features(
    df: pd.DataFrame,
    base_cols: list[str] | None = None,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Daily rolling stats for a single frame (inference / demo)."""
    base_cols = base_cols or ROLL_BASE_COLS
    daily = (
        df[[DATE_COL] + base_cols]
        .groupby(DATE_COL)[base_cols]
        .mean()
        .sort_index()
    )
    roll = daily.rolling(window, min_periods=1).agg(["mean", "std", "max"])
    roll.columns = [f"roll{window}_{c}_{stat}" for c, stat in roll.columns]
    roll = roll.reset_index()
    return df.merge(roll, on=DATE_COL, how="left")


def add_rolling_features_pair(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    base_cols: list[str] | None = None,
    window: int = ROLLING_WINDOW,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Daily rolling stats merged by Date (train ∪ test — matches notebook)."""
    base_cols = base_cols or ROLL_BASE_COLS
    tr = train_df[[DATE_COL] + base_cols].copy()
    te = test_df[[DATE_COL] + base_cols].copy()
    daily = (
        pd.concat([tr, te], ignore_index=True)
        .groupby(DATE_COL)[base_cols]
        .mean()
        .sort_index()
    )
    roll = daily.rolling(window, min_periods=1).agg(["mean", "std", "max"])
    roll.columns = [f"roll{window}_{c}_{stat}" for c, stat in roll.columns]
    roll = roll.reset_index()
    return train_df.merge(roll, on=DATE_COL, how="left"), test_df.merge(
        roll, on=DATE_COL, how="left"
    )


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    skip = {DATE_COL, TARGET, ID_COL}
    return [
        c
        for c in df.columns
        if c not in skip and pd.api.types.is_numeric_dtype(df[c])
    ]


def fit_isolation_forest(train_df: pd.DataFrame, feature_cols: list[str]) -> IsolationForest:
    if len(train_df) > IFOREST_SAMPLE:
        idx = train_df.sample(IFOREST_SAMPLE, random_state=SEED).index
        fit_x = train_df.loc[idx, feature_cols]
    else:
        fit_x = train_df[feature_cols]

    model = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(fit_x)
    return model


def add_iforest_score(
    df: pd.DataFrame,
    feature_cols: list[str],
    model: IsolationForest,
) -> pd.DataFrame:
    out = df.copy()
    out["iforest_score"] = model.decision_function(out[feature_cols])
    return out


def finalize_feature_columns(train_df: pd.DataFrame) -> list[str]:
    cols = numeric_feature_columns(train_df)
    vt = VarianceThreshold(0.0)
    vt.fit(train_df[cols])
    return [cols[i] for i, keep in enumerate(vt.get_support()) if keep]


def engineer_batch(
    df: pd.DataFrame,
    *,
    iforest: IsolationForest | None = None,
    pre_if_cols: list[str] | None = None,
    feature_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Full feature pipeline for inference rows.
    If iforest / feature_cols are None, only core + rolling features are returned.
    """
    fe = build_features(df)
    fe = add_rolling_features(fe)

    if iforest is None or pre_if_cols is None:
        cols = feature_cols or numeric_feature_columns(fe)
        return fe, cols

    fe = add_iforest_score(fe, pre_if_cols, iforest)
    cols = feature_cols or finalize_feature_columns(fe)
    return fe, cols
