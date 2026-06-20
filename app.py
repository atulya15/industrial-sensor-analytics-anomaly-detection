"""Streamlit inference app — plant sensor anomaly detection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import CLASS_ANOMALY, CLASS_NORMAL, REQUIRED_INPUT_COLS, SAMPLE_DATA_DIR  # noqa: E402
from src.inference import AnomalyPredictor  # noqa: E402

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SensorGuard | Anomaly Detection",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom styling ───────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .block-container { padding-top: 1.2rem; max-width: 1200px; }
    .hero-title {
        font-size: 2rem; font-weight: 700; letter-spacing: -0.02em;
        background: linear-gradient(90deg, #60A5FA, #34D399);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero-sub { color: #94A3B8; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: #1E293B; border: 1px solid #334155; border-radius: 12px;
        padding: 1rem 1.25rem; text-align: center;
    }
    .metric-card .label { color: #94A3B8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-card .value { color: #F8FAFC; font-size: 1.75rem; font-weight: 700; margin-top: 0.25rem; }
    .status-ok  { color: #34D399; font-weight: 600; }
    .status-warn { color: #FBBF24; font-weight: 600; }
    .status-alert { color: #F87171; font-weight: 600; }
    div[data-testid="stSidebar"] { background: #0F172A; border-right: 1px solid #334155; }
    .stDownloadButton button {
        background: #3B82F6 !important; color: white !important;
        border-radius: 8px !important; border: none !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading ML pipeline…")
def load_predictor() -> AnomalyPredictor | None:
    predictor = AnomalyPredictor()
    try:
        predictor.load()
        return predictor
    except FileNotFoundError:
        return None


def validate_input(df: pd.DataFrame) -> list[str]:
    errors: list[str] = []
    missing = [c for c in REQUIRED_INPUT_COLS if c not in df.columns]
    if missing:
        errors.append(f"Missing columns: {', '.join(missing)}")
    for col in ["X1", "X2", "X3", "X4", "X5"]:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            errors.append(f"{col} must be numeric")
    if "Date" in df.columns:
        try:
            pd.to_datetime(df["Date"])
        except Exception:
            errors.append("Date column could not be parsed")
    if df.empty:
        errors.append("CSV is empty")
    return errors


def run_inference(df: pd.DataFrame, predictor: AnomalyPredictor, threshold: float) -> pd.DataFrame:
    proba, labels = predictor.predict(df)
    # Allow live threshold override in UI
    labels = np.where(proba >= threshold, CLASS_ANOMALY, CLASS_NORMAL)

    out = df.copy()
    out["anomaly_probability"] = np.round(proba, 4)
    out["risk_pct"] = np.round(proba * 100, 2)
    out["prediction"] = labels
    out["status"] = out["prediction"].map({CLASS_ANOMALY: "Anomaly", CLASS_NORMAL: "Normal"})
    out["severity"] = pd.cut(
        out["anomaly_probability"],
        bins=[-0.001, 0.25, 0.55, 0.78, 1.001],
        labels=["Low", "Medium", "High", "Critical"],
    )
    return out.sort_values("anomaly_probability", ascending=False).reset_index(drop=True)


def risk_gauge(max_proba: float, threshold: float) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=max_proba * 100,
            number={"suffix": "%", "font": {"size": 28, "color": "#F8FAFC"}},
            title={"text": "Peak anomaly score", "font": {"size": 14, "color": "#94A3B8"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#64748B"},
                "bar": {"color": "#3B82F6"},
                "bgcolor": "#1E293B",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": "#14532D"},
                    {"range": [25, 55], "color": "#713F12"},
                    {"range": [55, 78], "color": "#7C2D12"},
                    {"range": [78, 100], "color": "#7F1D1D"},
                ],
                "threshold": {
                    "line": {"color": "#F87171", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#94A3B8"},
    )
    return fig


def probability_chart(df: pd.DataFrame, threshold: float) -> go.Figure:
    plot_df = df.copy()
    plot_df["Date"] = plot_df["Date"].astype(str)
    plot_df["color"] = np.where(plot_df["prediction"] == CLASS_ANOMALY, "Anomaly", "Normal")
    fig = px.bar(
        plot_df.sort_values("Date"),
        x="Date",
        y="risk_pct",
        color="color",
        color_discrete_map={"Anomaly": "#F87171", "Normal": "#34D399"},
        labels={"risk_pct": "Anomaly probability (%)", "Date": "Date"},
        title="Anomaly probability by reading",
    )
    fig.add_hline(
        y=threshold * 100,
        line_dash="dash",
        line_color="#FBBF24",
        annotation_text=f"Threshold ({threshold:.0%})",
        annotation_font_color="#FBBF24",
    )
    fig.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#1E293B",
        font={"color": "#94A3B8"},
        legend={"title": "Classification"},
        xaxis={"gridcolor": "#334155"},
        yaxis={"gridcolor": "#334155"},
    )
    return fig


def styled_results_table(df: pd.DataFrame) -> None:
    display_cols = [c for c in ["Date", "X1", "X2", "X3", "X4", "X5", "risk_pct", "status", "severity"] if c in df.columns]
    st.dataframe(
        df[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Date": st.column_config.TextColumn("Date", width="medium"),
            "risk_pct": st.column_config.ProgressColumn(
                "Risk score",
                format="%.1f%%",
                min_value=0,
                max_value=100,
            ),
            "status": st.column_config.TextColumn("Status", width="small"),
            "severity": st.column_config.TextColumn("Severity", width="small"),
        },
    )


def init_session_state() -> None:
    defaults = {"input_df": None, "results_df": None, "last_source": None}
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ── Session state ────────────────────────────────────────────────────────────
init_session_state()
predictor = load_predictor()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Control panel")
    st.markdown("---")

    if predictor is None:
        st.error("Models not loaded")
        st.code("python scripts/export_artifacts.py", language="bash")
    else:
        st.markdown('<p class="status-ok">● Pipeline online</p>', unsafe_allow_html=True)
        st.markdown(f"**Ensemble:** `{predictor.ensemble_method}`")
        st.markdown(f"**Boosters:** {', '.join(predictor.booster_names)}")
        default_thr = predictor.threshold
        threshold = st.slider(
            "Decision threshold",
            min_value=0.05,
            max_value=0.99,
            value=float(default_thr),
            step=0.01,
            help="Probability cutoff for flagging an anomaly.",
        )
        st.caption(f"Default from training: **{default_thr:.2f}**")

if predictor is not None:
    active_threshold = threshold
else:
    active_threshold = 0.78

    st.markdown("---")
    st.markdown("**Author:** [Atulya Tripathi](https://github.com/atulya15)")
    st.markdown("F1 macro **0.82** · 1.6M rows · Time-series CV")

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown('<p class="hero-title">SensorGuard</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">Industrial plant sensor monitoring · '
    "Weighted LightGBM + XGBoost ensemble · Real-time batch scoring</p>",
    unsafe_allow_html=True,
)

# ── Input controls ───────────────────────────────────────────────────────────
col_a, col_b, col_c = st.columns([2, 1, 1])

with col_a:
    uploaded = st.file_uploader(
        "Upload sensor batch (CSV)",
        type=["csv"],
        help="Required columns: Date, X1, X2, X3, X4, X5",
    )

with col_b:
    load_demo = st.button("Load demo data", use_container_width=True)

with col_c:
    run_btn = st.button(
        "Run prediction",
        type="primary",
        use_container_width=True,
        disabled=predictor is None,
    )

# Persist uploaded / demo data across reruns (fixes the "no output" bug)
if uploaded is not None:
    st.session_state.input_df = pd.read_csv(uploaded)
    st.session_state.last_source = uploaded.name

if load_demo:
    demo_path = SAMPLE_DATA_DIR / "demo_input.csv"
    if demo_path.exists():
        st.session_state.input_df = pd.read_csv(demo_path)
        st.session_state.last_source = "demo_input.csv"
        st.session_state.results_df = None  # clear stale results
    else:
        st.error("Demo file not found.")

input_df: pd.DataFrame | None = st.session_state.input_df

# ── Input preview ──────────────────────────────────────────────────────────────
if input_df is not None:
    st.markdown(f"**Data source:** `{st.session_state.last_source}` · **{len(input_df):,} rows**")
    with st.expander("Preview input data", expanded=False):
        st.dataframe(input_df.head(20), use_container_width=True, hide_index=True)

    errors = validate_input(input_df)
    for err in errors:
        st.error(err)
else:
    errors = []
    st.info("Upload a CSV or load the demo dataset to begin.")

# ── Run inference ──────────────────────────────────────────────────────────────
if run_btn:
    if input_df is None:
        st.warning("Load data first — upload a CSV or click **Load demo data**.")
    elif errors:
        st.warning("Fix validation errors before running prediction.")
    elif predictor is None:
        st.warning("Train and export models first.")
    else:
        with st.spinner("Running feature engineering & ensemble inference…"):
            try:
                st.session_state.results_df = run_inference(input_df, predictor, active_threshold)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                st.exception(exc)

# ── Results ────────────────────────────────────────────────────────────────────
results: pd.DataFrame | None = st.session_state.results_df

if results is not None and not results.empty:
    st.markdown("---")
    st.markdown("### 📊 Scoring results")

    n_anom = int((results["prediction"] == CLASS_ANOMALY).sum())
    n_total = len(results)
    max_proba = float(results["anomaly_probability"].max())
    thr = active_threshold

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            f'<div class="metric-card"><div class="label">Rows scored</div>'
            f'<div class="value">{n_total:,}</div></div>',
            unsafe_allow_html=True,
        )
    with m2:
        css = "status-alert" if n_anom else "status-ok"
        st.markdown(
            f'<div class="metric-card"><div class="label">Anomalies flagged</div>'
            f'<div class="value {css}">{n_anom:,}</div></div>',
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f'<div class="metric-card"><div class="label">Anomaly rate</div>'
            f'<div class="value">{100 * n_anom / n_total:.1f}%</div></div>',
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            f'<div class="metric-card"><div class="label">Peak risk score</div>'
            f'<div class="value">{max_proba:.1%}</div></div>',
            unsafe_allow_html=True,
        )

    if n_anom == 0:
        st.info(
            f"No rows exceeded the **{thr:.0%}** threshold. "
            f"Highest score was **{max_proba:.1%}** — try lowering the threshold in the sidebar "
            "or upload readings with elevated X3/X4 sensors (anomalies cluster at high log-sensor levels)."
        )
    else:
        st.warning(f"**{n_anom}** reading(s) classified as anomalies — review highlighted rows below.")

    chart_l, chart_r = st.columns([1, 2])
    with chart_l:
        st.plotly_chart(risk_gauge(max_proba, thr), use_container_width=True)
    with chart_r:
        st.plotly_chart(probability_chart(results, thr), use_container_width=True)

    tab_all, tab_anom, tab_export = st.tabs(["All readings", "Anomalies only", "Export"])

    with tab_all:
        styled_results_table(results)

    with tab_anom:
        anom_df = results[results["prediction"] == CLASS_ANOMALY]
        if anom_df.empty:
            st.success("No anomalies detected at the current threshold.")
        else:
            styled_results_table(anom_df)

    with tab_export:
        st.download_button(
            label="⬇️ Download full predictions (CSV)",
            data=results.to_csv(index=False),
            file_name="sensorguard_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )

elif run_btn and input_df is not None and not errors:
    st.warning("Prediction ran but returned no rows — check your input file.")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
with st.expander("📋 Expected CSV schema"):
    st.markdown(
        """
| Column | Type | Description |
|--------|------|-------------|
| `Date` | date | Daily timestamp (`YYYY-MM-DD`) |
| `X1`–`X5` | float | Plant sensor readings |
| `ID` | int *(optional)* | Row identifier |

**Tip:** Load demo data → click **Run prediction**. Results persist until you load new data.
        """
    )
