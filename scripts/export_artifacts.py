"""
Train champion ensemble on full data and export artifacts to models/.

Requires train.parquet and test.parquet in the project root (or DATA_DIR).

Usage:
    python scripts/export_artifacts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    BOOSTER_NAMES,
    CAT_EARLY_STOPPING,
    CAT_PARAMS,
    DATE_COL,
    DEFAULT_ENSEMBLE_METHOD,
    DEFAULT_THRESHOLD,
    LGBM_EARLY_STOPPING,
    LGBM_PARAMS,
    MODELS_DIR,
    PROJECT_ROOT,
    SEED,
    TARGET,
    XGB_EARLY_STOPPING,
    XGB_PARAMS,
)
from src.features import (  # noqa: E402
    add_iforest_score,
    add_rolling_features_pair,
    build_features,
    finalize_feature_columns,
    fit_isolation_forest,
    numeric_feature_columns,
)
from src.inference import stack_probas  # noqa: E402


def _resolve_paths() -> tuple[Path, Path]:
    return PROJECT_ROOT / "train.parquet", PROJECT_ROOT / "test.parquet"


def train_and_export(
    ensemble_method: str = DEFAULT_ENSEMBLE_METHOD,
    final_threshold: float = DEFAULT_THRESHOLD,
    weights: dict[str, float] | None = None,
) -> None:
    train_path, test_path = _resolve_paths()
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Place train.parquet and test.parquet in {PROJECT_ROOT} before exporting."
        )

    try:
        import lightgbm as lgb
    except ImportError as exc:
        raise ImportError("lightgbm is required. pip install lightgbm") from exc

    try:
        import xgboost as xgb
    except ImportError:
        xgb = None

    try:
        import catboost as cb
    except ImportError:
        cb = None

    print("Loading data...")
    train = pd.read_parquet(train_path)
    test = pd.read_parquet(test_path)

    print("Engineering features...")
    train_fe = build_features(train)
    test_fe = build_features(test)
    train_fe, test_fe = add_rolling_features_pair(train_fe, test_fe)

    pre_if_cols = numeric_feature_columns(train_fe)
    iforest = fit_isolation_forest(train_fe, pre_if_cols)
    train_fe = add_iforest_score(train_fe, pre_if_cols, iforest)
    test_fe = add_iforest_score(test_fe, pre_if_cols, iforest)

    feature_cols = finalize_feature_columns(train_fe)
    print(f"Feature count: {len(feature_cols)}")

    train_full = train_fe.sort_values(DATE_COL).reset_index(drop=True)
    x_full = train_full[feature_cols].astype(np.float32).values
    y_full = (train_full[TARGET].astype(str) == "1").astype(int).values

    scaler = StandardScaler()
    x_full_sc = scaler.fit_transform(x_full)

    es_frac = 0.12
    cut = int(len(x_full_sc) * (1 - es_frac))
    x_tr, x_es = x_full_sc[:cut], x_full_sc[cut:]
    y_tr, y_es = y_full[:cut], y_full[cut:]

    final_models: dict[str, object] = {}

    print("Training LightGBM...")
    lgb_model = lgb.LGBMClassifier(**LGBM_PARAMS)
    lgb_model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_es, y_es)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
    )
    final_models["lightgbm"] = lgb_model

    if xgb is not None:
        print("Training XGBoost...")
        xgb_model = xgb.XGBClassifier(**XGB_PARAMS, early_stopping_rounds=XGB_EARLY_STOPPING)
        xgb_model.fit(x_tr, y_tr, eval_set=[(x_es, y_es)], verbose=False)
        final_models["xgboost"] = xgb_model

    if cb is not None:
        print("Training CatBoost...")
        cat_model = cb.CatBoostClassifier(
            **CAT_PARAMS,
            early_stopping_rounds=CAT_EARLY_STOPPING,
        )
        cat_model.fit(x_tr, y_tr, eval_set=(x_es, y_es), use_best_model=True)
        final_models["catboost"] = cat_model

    booster_names = [n for n in BOOSTER_NAMES if n in final_models]

    # Default weights from validation leaderboard if not supplied
    if weights is None:
        default_w = {"lightgbm": 0.495, "xgboost": 0.505, "catboost": 0.0}
        weights = {n: default_w.get(n, 1.0) for n in booster_names}
        w_sum = sum(weights.values())
        if w_sum > 0:
            weights = {n: weights[n] / w_sum for n in booster_names}
        else:
            weights = {n: 1.0 / len(booster_names) for n in booster_names}

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Saving artifacts to {MODELS_DIR}...")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(iforest, MODELS_DIR / "isolation_forest.joblib")

    for name, model in final_models.items():
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

    meta_model = None
    if ensemble_method == "ensemble_stacking":
        p_train = {n: final_models[n].predict_proba(x_full_sc)[:, 1] for n in booster_names}
        meta_model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=SEED)
        meta_model.fit(stack_probas(p_train, booster_names), y_full)
        joblib.dump(meta_model, MODELS_DIR / "meta_model.joblib")

    manifest = {
        "ensemble_method": ensemble_method,
        "final_threshold": final_threshold,
        "booster_names": booster_names,
        "weights": weights,
        "feature_cols": feature_cols,
        "pre_if_cols": pre_if_cols,
        "seed": SEED,
    }
    with open(MODELS_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("Export complete.")
    print(f"  Ensemble : {ensemble_method}")
    print(f"  Threshold: {final_threshold}")
    print(f"  Boosters : {booster_names}")
    print(f"  Weights  : {weights}")


if __name__ == "__main__":
    train_and_export()
