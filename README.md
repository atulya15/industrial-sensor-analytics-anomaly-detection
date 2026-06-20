# Plant Sensor Anomaly Detection

**Atulya Tripathi** · [GitHub](https://github.com/atulya15)

End-to-end machine learning pipeline for **binary anomaly classification** on industrial plant sensor telemetry — 1.6M daily readings, severe class imbalance (~115:1), and time-ordered data that demands leakage-safe validation.

- Built end-to-end anomaly detection pipeline on **1.6M rows** with leakage-safe `TimeSeriesSplit` validation
- Achieved **0.82 F1 macro** (Linear SVM) with probability threshold tuning on a 115:1 imbalanced dataset
- Engineered features from exponential sensor encoding (`e^n` → `log-round`) and deployed a **Streamlit inference demo**

**Primary metric:** F1 macro (accuracy is misleading when 99%+ of rows are normal).

📓 **Static notebook view:** [`docs/anomaly_detection.html`](docs/anomaly_detection.html)

---

## Problem

A manufacturing plant records five sensor channels (X1–X5) every day over four years. The goal is to flag rare operational anomalies (`target = 1`) without drowning in false negatives.

| Challenge | Approach |
|-----------|----------|
| **~115:1 class imbalance** | F1 macro optimisation, class weights, probability threshold tuning |
| **Temporal data (2020–2024)** | `TimeSeriesSplit` — train always precedes validation |
| **Exponential sensor encoding (X3–X5)** | `log(x).round()` → discrete integer features |
| **1.6M rows** | Stratified subsampling for EDA; full data for final training |

---

## Results

Validation scores on a held-out temporal fold (5-fold time-series CV).

| Model | F1 Macro | ROC-AUC | Notes |
|-------|:--------:|:-------:|-------|
| **Linear SVM** | **0.820** | 0.994 | Best single model; 30k subsample + calibration |
| Logistic Regression | 0.819 | 0.994 | Strong interpretable baseline |
| XGBoost | 0.807 | 0.991 | `scale_pos_weight` for imbalance |
| **Ensemble (weighted)** | **0.807** | 0.994 | LightGBM + XGBoost + CatBoost — **submission model** |
| LightGBM | 0.790 | 0.993 | SHAP interpretability; primary booster |
| Neural Network (Keras) | 0.802 | 0.990 | Class-weighted loss; ensemble diversity |

Full leaderboard: [`model_leaderboard.csv`](model_leaderboard.csv)

**Key finding:** Optimal decision thresholds sit at **0.55–0.98** (not 0.5). At 115:1 imbalance, a default 0.5 threshold collapses recall on the minority class.

---

## Solution Overview

```
Raw sensors (X1–X5)
        │
        ▼
┌───────────────────────────────────────┐
│  Feature engineering                  │
│  · log-round encoding (X3, X4, X5)    │
│  · calendar & interaction features    │
│  · 7-day rolling stats (no labels)    │
│  · Isolation Forest anomaly score     │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│  TimeSeriesSplit (5 folds)            │
│  · StandardScaler fit on train only   │
│  · Class weights / is_unbalance       │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│  Models                               │
│  Classical → GBDT → Neural Net        │
└───────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────┐
│  Threshold tuning + ensembling        │
│  → Streamlit app / submission.csv     │
└───────────────────────────────────────┘
```

**Top engineered feature:** `logX3_logX4_sum` — confirmed across EDA, mutual information, permutation importance, and SHAP.

---

## Repository Structure

```
celebal/
├── app.py                       # Streamlit inference demo
├── anomaly_detection.ipynb      # Main notebook (11-phase pipeline)
├── docs/
│   └── anomaly_detection.html   # Static notebook export (no install needed)
├── model_leaderboard.csv        # All model metrics, ranked
├── models/                      # Saved artifacts (after export script)
├── requirements.txt
├── sample_data/
│   └── demo_input.csv           # Demo CSV for Streamlit
├── scripts/
│   └── export_artifacts.py      # Train & save champion ensemble
└── src/
    ├── config.py
    ├── features.py              # build_features() pipeline
    └── inference.py             # AnomalyPredictor loader
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Explore the notebook

Open [`anomaly_detection.ipynb`](anomaly_detection.ipynb) or browse the static HTML export in [`docs/`](docs/).

Place competition parquet files in the project root to re-run training:

```
train.parquet
test.parquet
```

### 3. Export model artifacts (for Streamlit)

After the notebook completes — or with parquet files present:

```bash
python scripts/export_artifacts.py
```

This writes `models/scaler.joblib`, booster models, `isolation_forest.joblib`, and `manifest.json`.

### 4. Launch the Streamlit demo

```bash
streamlit run app.py
```

Upload a CSV with columns `Date`, `X1`–`X5`, or click **Load demo sample**.

---

## Notebook Pipeline

| Phase | Description |
|:-----:|-------------|
| 1 | Config, seeds, paths, results tracker |
| 2 | Data loading, schema checks, e^n encoding forensics |
| 3 | EDA — imbalance, temporal drift, correlations (Plotly) |
| 4 | Feature engineering & selection |
| 5 | `TimeSeriesSplit` validation, SMOTE experiment |
| 6 | Classical baselines (LogReg, Tree, KNN, SVM) |
| 7 | LightGBM, XGBoost, CatBoost, Keras + SHAP |
| 8 | Threshold sweep & precision–recall curves |
| 9 | Ensembling (soft vote, weighted, stacking) |
| 10 | Monthly backtesting, FP/FN analysis, calibration |
| 11 | Full retrain & submission export |

---

## Design Decisions

**Why F1 macro over accuracy?**  
A naive "always predict normal" model achieves ~99.1% accuracy but 0% anomaly recall. F1 macro balances performance across both classes.

**Why TimeSeriesSplit over K-Fold?**  
Random splits leak future sensor readings into training folds, producing optimistically biased validation scores that do not reflect deployment.

**Why log-round on X3–X5?**  
Forensic analysis proved 100% of values satisfy `x ≈ exp(round(log(x)))`. The log transform converts exponential storage into clean categorical levels that separate anomalies.

**Why threshold tuning?**  
At 115:1 imbalance, models need tuned probability cutoffs to catch rare events. Each model gets an independent optimal threshold before ensembling.

**Why class weights over SMOTE?**  
A fold-0 experiment showed SMOTE did not consistently beat class weights on F1 macro. We kept the simpler, faster approach for production models.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data & features | pandas, NumPy |
| Classical ML | scikit-learn |
| Gradient boosting | LightGBM, XGBoost, CatBoost |
| Deep learning | TensorFlow / Keras |
| Interpretability | SHAP |
| Visualisation | Plotly, matplotlib |
| Demo | Streamlit |

---

## Author

**Atulya Tripathi**  
[github.com/atulya15](https://github.com/atulya15) · Data Analyst · ML & Forecasting

---

## License

This project was developed for the **CT DS May '26** data science challenge. Dataset and competition rules apply to redistribution of raw data.
