"""Load saved artifacts and run ensemble inference."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASS_ANOMALY,
    CLASS_NORMAL,
    DEFAULT_ENSEMBLE_METHOD,
    DEFAULT_THRESHOLD,
    MODELS_DIR,
)
from src.features import engineer_batch


def stack_probas(proba_map: dict[str, np.ndarray], names: list[str]) -> np.ndarray:
    return np.column_stack([proba_map[n] for n in names])


class AnomalyPredictor:
    """Champion ensemble loaded from models/."""

    def __init__(self, models_dir: Path | None = None):
        self.models_dir = Path(models_dir or MODELS_DIR)
        self.manifest: dict[str, Any] = {}
        self.feature_cols: list[str] = []
        self.pre_if_cols: list[str] = []
        self.scaler: StandardScaler | None = None
        self.iforest = None
        self.boosters: dict[str, Any] = {}
        self.meta_model: LogisticRegression | None = None
        self.weights: np.ndarray | None = None
        self.booster_names: list[str] = []
        self.ensemble_method = DEFAULT_ENSEMBLE_METHOD
        self.threshold = DEFAULT_THRESHOLD

    @property
    def is_ready(self) -> bool:
        return bool(self.boosters) and self.scaler is not None and bool(self.feature_cols)

    def load(self) -> None:
        manifest_path = self.models_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"No trained models in {self.models_dir}. "
                "Run: python scripts/export_artifacts.py"
            )

        with open(manifest_path, encoding="utf-8") as f:
            self.manifest = json.load(f)

        self.feature_cols = self.manifest["feature_cols"]
        self.pre_if_cols = self.manifest["pre_if_cols"]
        self.booster_names = self.manifest["booster_names"]
        self.ensemble_method = self.manifest.get("ensemble_method", DEFAULT_ENSEMBLE_METHOD)
        self.threshold = float(self.manifest.get("final_threshold", DEFAULT_THRESHOLD))

        self.scaler = joblib.load(self.models_dir / "scaler.joblib")
        self.iforest = joblib.load(self.models_dir / "isolation_forest.joblib")

        for name in self.booster_names:
            path = self.models_dir / f"{name}.joblib"
            if path.exists():
                self.boosters[name] = joblib.load(path)

        if not self.boosters:
            raise FileNotFoundError("No booster models found in models/.")

        weights = self.manifest.get("weights")
        if weights:
            self.weights = np.array([weights[n] for n in self.booster_names], dtype=float)
            self.weights /= self.weights.sum()
        else:
            self.weights = np.ones(len(self.booster_names)) / len(self.booster_names)

        meta_path = self.models_dir / "meta_model.joblib"
        if meta_path.exists():
            self.meta_model = joblib.load(meta_path)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        if not self.is_ready:
            self.load()

        fe, _ = engineer_batch(
            df,
            iforest=self.iforest,
            pre_if_cols=self.pre_if_cols,
            feature_cols=self.feature_cols,
        )
        x_df = pd.DataFrame(fe[self.feature_cols].astype(np.float32), columns=self.feature_cols)
        x_sc = self.scaler.transform(x_df)

        proba_map = {n: m.predict_proba(x_sc)[:, 1] for n, m in self.boosters.items()}
        names = [n for n in self.booster_names if n in proba_map]

        if self.ensemble_method.startswith("single_"):
            return proba_map[self.ensemble_method.replace("single_", "")]
        if self.ensemble_method == "ensemble_weighted":
            w = self.weights[: len(names)]
            w = w / w.sum()
            return sum(w[i] * proba_map[n] for i, n in enumerate(names))
        if self.ensemble_method == "ensemble_stacking" and self.meta_model is not None:
            return self.meta_model.predict_proba(stack_probas(proba_map, names))[:, 1]
        return np.mean(stack_probas(proba_map, names), axis=1)

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        proba = self.predict_proba(df)
        labels = np.where(proba >= self.threshold, CLASS_ANOMALY, CLASS_NORMAL)
        return proba, labels
