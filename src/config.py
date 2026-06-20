"""Shared constants for feature engineering and inference."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"
TRAIN_PATH = PROJECT_ROOT / "train.parquet"
TEST_PATH = PROJECT_ROOT / "test.parquet"

SEED = 42
DATE_COL = "Date"
TARGET = "target"
ID_COL = "ID"
RAW_X = ["X1", "X2", "X3", "X4", "X5"]
CLASS_NORMAL = "0"
CLASS_ANOMALY = "1"

IMBALANCE_RATIO = 115.9
ROLLING_WINDOW = 7
ROLL_BASE_COLS = ["X1", "X2", "logX3", "logX4", "logX5"]

LOG_EPS = 1e-10
IFOREST_SAMPLE = 200_000

LGBM_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 8,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "is_unbalance": True,
    "random_state": SEED,
    "verbose": -1,
}
LGBM_EARLY_STOPPING = 50

XGB_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 8,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "scale_pos_weight": IMBALANCE_RATIO,
    "random_state": SEED,
    "eval_metric": "logloss",
    "verbosity": 0,
}
XGB_EARLY_STOPPING = 50

CAT_PARAMS = {
    "iterations": 1000,
    "depth": 8,
    "learning_rate": 0.05,
    "auto_class_weights": "Balanced",
    "random_seed": SEED,
    "verbose": 0,
}
CAT_EARLY_STOPPING = 50

BOOSTER_NAMES = ["lightgbm", "xgboost", "catboost"]
DEFAULT_ENSEMBLE_METHOD = "ensemble_weighted"
DEFAULT_THRESHOLD = 0.78

REQUIRED_INPUT_COLS = [DATE_COL] + RAW_X
