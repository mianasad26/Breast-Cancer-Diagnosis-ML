"""Interactive Streamlit Dashboard for Topic A1: Breast Cancer Diagnosis.

Loads pre-trained models (.joblib) and verified project metrics (.json) exported
from A1_Breast_Cancer.ipynb without retraining.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Breast Cancer Diagnosis ML Dashboard",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = BASE_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: #ffffff;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 1.0rem;
    }
    .kpi-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.82rem;
        color: #64748b;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.15rem;
    }
    .pred-card-benign {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border: 2px solid #10b981;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        color: #065f46;
    }
    .pred-card-malignant {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 2px solid #ef4444;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        color: #991b1b;
    }
    .section-note {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        padding: 0.85rem 1.1rem;
        border-radius: 6px;
        color: #1e293b;
        margin: 0.75rem 0 1.2rem 0;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Cached Artifact & Model Loaders (Zero Retraining)
# -----------------------------------------------------------------------------
@st.cache_data
def load_artifacts() -> dict:
    artifacts_path = MODELS_DIR / "project_artifacts.json"
    with open(artifacts_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_pretrained_models(model_metrics: dict) -> tuple[dict, dict]:
    loaded = {}
    errors = {}
    for model_name, info in model_metrics.items():
        model_path = MODELS_DIR / info["model_file"]
        try:
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path.name}")
            loaded[model_name] = joblib.load(model_path)
        except Exception as exc:
            errors[model_name] = str(exc)
    return loaded, errors


@st.cache_data
def load_figure_image(filename: str) -> Image.Image:
    return Image.open(FIGURES_DIR / filename)


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(
        f"Failed to load project artifacts (`models/project_artifacts.json`): {exc}. "
        "Please run `python export_artifacts.py` from `A1_Breast_Cancer/`."
    )
    st.stop()

dataset_summary = artifacts["dataset_summary"]
model_metrics = artifacts["model_metrics"]
threshold_sweeps = artifacts["threshold_sweeps"]
feature_metadata = artifacts["feature_metadata"]
sample_cases = artifacts["sample_cases"]
best_model_name = artifacts["best_model"]
models, model_load_errors = load_pretrained_models(model_metrics)


# -----------------------------------------------------------------------------
# Sidebar Navigation
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 A1 Breast Cancer ML")
    st.caption("Wisconsin Diagnostic Dataset Dashboard")
    page = st.radio(
        "Navigation",
        [
            "Overview & EDA",
            "Model Performance",
            "Threshold Analysis",
            "Interactive Prediction",
            "Figures Gallery",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### Project Snapshot")
    st.markdown(
        f"""
        - **Samples:** `{dataset_summary['total_samples']}` (`{dataset_summary['num_features']}` features)
        - **Split:** `80%` Train (`{dataset_summary['train_samples']}`) / `20%` Test (`{dataset_summary['test_samples']}`)
        - **Target Mapping:** `1 = Malignant`, `0 = Benign`
        - **Best Model:** `{best_model_name}` (`AUC {model_metrics[best_model_name]['test']['roc_auc']:.4f}`)
        - **Optimal Threshold:** `0.32` (`Recall 0.9762`)
        """
    )
    st.info("Pre-trained `.joblib` pipelines and verified metrics are loaded directly without retraining.")


# -----------------------------------------------------------------------------
# Page 1: Overview & EDA
# -----------------------------------------------------------------------------
if page == "Overview & EDA":
    st.markdown(
        """
        <div class="main-header">
            <h1>Breast Cancer Diagnosis Dashboard (Topic A1)</h1>
            <p>End-to-end, leak-free Machine Learning pipeline on the Breast Cancer Wisconsin (Diagnostic) dataset</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Samples", f"{dataset_summary['total_samples']}", "0 missing values")
    with c2:
        render_kpi_card("Numerical Features", f"{dataset_summary['num_features']}", "10 mean · 10 error · 10 worst")
    with c3:
        benign_pct = dataset_summary["benign_count"] / dataset_summary["total_samples"] * 100
        render_kpi_card("Benign (0)", f"{dataset_summary['benign_count']}", f"{benign_pct:.2f}% of dataset")
    with c4:
        mal_pct = dataset_summary["malignant_count"] / dataset_summary["total_samples"] * 100
        render_kpi_card("Malignant (1)", f"{dataset_summary['malignant_count']}", f"{mal_pct:.2f}% of dataset")

    st.markdown(
        """
        <div class="section-note">
            <b>Clinical Target Mapping & Leakage Prevention:</b> In <code>sklearn.datasets.load_breast_cancer</code>,
            <code>0</code> represents malignant and <code>1</code> represents benign. For diagnostic screening,
            labels were mapped so <b>1 = Malignant (Positive Class)</b> and <b>0 = Benign (Negative Class)</b>.
            All preprocessing (<code>StandardScaler</code>) is encapsulated inside <code>sklearn.pipeline.Pipeline</code>
            and fitted strictly on the 80% stratified training set (<code>random_state=42</code>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1, 1.35], gap="large")
    with col_left:
        st.subheader("Class Distribution")
        st.image(load_figure_image("class_distribution.png"), width="stretch")
        st.caption("Stratified 80/20 splitting preserves the ~37.3% malignant class proportion across both train (170/455) and test (42/114) sets.")

    with col_right:
        st.subheader("Feature Correlation Heatmap (30 Features)")
        st.image(load_figure_image("correlation_heatmap.png"), width="stretch")
        st.caption(
            f"Exploratory correlation analysis identified {dataset_summary['high_corr_pairs_count']} feature pairs with |r| >= 0.90, "
            "primarily among mathematically linked geometric measurements (radius, perimeter, area)."
        )

    st.subheader("Dataset Feature Summary Statistics")
    feat_df = pd.DataFrame(feature_metadata)
    feat_df = feat_df.rename(
        columns={
            "name": "Feature",
            "min": "Min",
            "mean": "Mean",
            "median": "Median",
            "max": "Max",
            "std": "Std Dev",
            "benign_mean": "Benign Mean",
            "malignant_mean": "Malignant Mean",
        }
    )
    st.dataframe(feat_df.round(4), width="stretch", hide_index=True)


# -----------------------------------------------------------------------------
# Page 2: Model Performance
# -----------------------------------------------------------------------------
elif page == "Model Performance":
    st.markdown(
        """
        <div class="main-header">
            <h1>Model Performance & Comparison</h1>
            <p>5-Fold Stratified Cross-Validation and Held-Out Test Set (n = 114) results across tuned models</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Summary KPI cards for the best model
    best_test = model_metrics[best_model_name]["test"]
    best_cv = model_metrics[best_model_name]["cv"]
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Best Model", "LogReg", f"CV AUC {best_cv['roc_auc_mean']:.4f} ± {best_cv['roc_auc_std']:.4f}")
    with k2:
        render_kpi_card("Test Accuracy", f"{best_test['accuracy']:.4f}", "111 / 114 correct")
    with k3:
        render_kpi_card("Test Precision", f"{best_test['precision']:.4f}", f"FP = {best_test['confusion_matrix']['fp']}")
    with k4:
        render_kpi_card("Malignant Recall", f"{best_test['recall']:.4f}", f"FN = {best_test['confusion_matrix']['fn']}")
    with k5:
        render_kpi_card("Test ROC-AUC", f"{best_test['roc_auc']:.4f}", f"F1 = {best_test['f1']:.4f}")

    st.subheader("Model Comparison Table (Test Set & 5-Fold Stratified CV)")
    rows = []
    for name, m in model_metrics.items():
        t = m["test"]
        cv = m["cv"]
        cm = t["confusion_matrix"]
        rows.append({
            "Model": name,
            "Test Accuracy": round(t["accuracy"], 4),
            "Test Precision": round(t["precision"], 4),
            "Test Recall": round(t["recall"], 4),
            "Test F1-score": round(t["f1"], 4),
            "Test ROC-AUC": round(t["roc_auc"], 4),
            "FP": cm["fp"],
            "FN": cm["fn"],
            "CV Accuracy (Mean ± Std)": f"{cv['accuracy_mean']:.4f} ± {cv['accuracy_std']:.4f}",
            "CV ROC-AUC (Mean ± Std)": f"{cv['roc_auc_mean']:.4f} ± {cv['roc_auc_std']:.4f}",
            "Best Tuned Parameters": ", ".join(f"{k.replace('clf__', '')}={v}" for k, v in m["best_params"].items()),
        })
    comp_df = pd.DataFrame(rows)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    # Interactive Plotly charts
    col_bar, col_roc = st.columns(2, gap="large")
    with col_bar:
        st.subheader("Interactive Metric Comparison (Test Set)")
        metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]
        metric_labels = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
        colors = {"Logistic Regression": "#2563eb", "SVM (RBF)": "#dc2626", "Random Forest": "#16a34a"}

        fig_bar = go.Figure()
        for name, m in model_metrics.items():
            vals = [m["test"][k] for k in metric_keys]
            fig_bar.add_trace(
                go.Bar(
                    name=name,
                    x=metric_labels,
                    y=vals,
                    text=[f"{v:.4f}" for v in vals],
                    textposition="outside",
                    marker_color=colors[name],
                )
            )
        fig_bar.update_layout(
            barmode="group",
            yaxis=dict(range=[0.88, 1.03], title="Score"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=40, b=20, l=40, r=20),
            height=420,
        )
        st.plotly_chart(fig_bar, width="stretch")

    with col_roc:
        st.subheader("Interactive ROC Curves (Test Set)")
        fig_roc = go.Figure()
        for name, m in model_metrics.items():
            roc = m["test"]["roc_curve"]
            auc_val = m["test"]["roc_auc"]
            fig_roc.add_trace(
                go.Scatter(
                    x=roc["fpr"],
                    y=roc["tpr"],
                    mode="lines",
                    name=f"{name} (AUC = {auc_val:.4f})",
                    line=dict(width=2.8, color=colors[name]),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random Classifier (0.5000)",
                line=dict(dash="dash", color="gray", width=1.5),
            )
        )
        fig_roc.update_layout(
            xaxis=dict(title="False Positive Rate (1 - Specificity)", range=[-0.02, 1.02]),
            yaxis=dict(title="True Positive Rate (Malignant Recall)", range=[-0.02, 1.02]),
            legend=dict(x=0.45, y=0.08, bgcolor="rgba(255,255,255,0.85)", bordercolor="#e2e8f0", borderwidth=1),
            margin=dict(t=40, b=20, l=40, r=20),
            height=420,
        )
        st.plotly_chart(fig_roc, width="stretch")

    st.divider()
    st.subheader("Project Diagnostic Plots (from `figures/`)")
    tab_cm, tab_roc_img, tab_fi = st.tabs(["Confusion Matrices", "Notebook ROC Curves", "Feature Importance"])
    with tab_cm:
        st.image(load_figure_image("confusion_matrices.png"), width="stretch")
    with tab_roc_img:
        st.image(load_figure_image("roc_curves.png"), width="stretch")
    with tab_fi:
        st.image(load_figure_image("feature_importance.png"), width="stretch")


# -----------------------------------------------------------------------------
# Page 3: Threshold Analysis
# -----------------------------------------------------------------------------
elif page == "Threshold Analysis":
    st.markdown(
        """
        <div class="main-header">
            <h1>Decision Threshold Analysis</h1>
            <p>Balancing Malignant Recall (Sensitivity >= 0.95) against Precision, False Positives, and False Negatives</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_ctrl1, col_ctrl2 = st.columns([1.2, 2.2], gap="large")
    with col_ctrl1:
        selected_model = st.selectbox(
            "Select Tuned Model",
            list(model_metrics.keys()),
            index=0,
        )

        if "thresh_slider" not in st.session_state:
            st.session_state["thresh_slider"] = 0.32

        st.markdown("**Quick Operating Presets (Logistic Regression):**")
        p1, p2, p3 = st.columns(3)
        if p1.button("Default (0.50)", width="stretch"):
            st.session_state["thresh_slider"] = 0.50
        if p2.button("Optimal (0.32)", width="stretch"):
            st.session_state["thresh_slider"] = 0.32
        if p3.button("0 FN (0.06)", width="stretch"):
            st.session_state["thresh_slider"] = 0.06

        chosen_thresh = st.slider(
            "Classification Threshold P(Malignant)",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="thresh_slider",
        )

    sweep_df = pd.DataFrame(threshold_sweeps[selected_model])
    current_row = sweep_df.iloc[(sweep_df["threshold"] - chosen_thresh).abs().argsort().iloc[0]]

    with col_ctrl2:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Accuracy", f"{current_row['accuracy']:.4f}", f"Threshold = {current_row['threshold']:.2f}")
        with m2:
            render_kpi_card("Precision", f"{current_row['precision']:.4f}", f"False Positives = {int(current_row['fp'])}")
        with m3:
            render_kpi_card("Malignant Recall", f"{current_row['recall']:.4f}", f"False Negatives = {int(current_row['fn'])}")
        with m4:
            render_kpi_card("F1-score", f"{current_row['f1']:.4f}", f"TP = {int(current_row['tp'])} / {int(current_row['tp'] + current_row['fn'])}")

        if current_row["recall"] >= 0.95:
            st.success(
                f"Target met: Malignant Recall = {current_row['recall']:.4f} (>= 0.95). "
                f"False Negatives = {int(current_row['fn'])}, False Positives = {int(current_row['fp'])}."
            )
        else:
            st.warning(
                f"Target not met at threshold {current_row['threshold']:.2f}: "
                f"Malignant Recall = {current_row['recall']:.4f} (< 0.95). Lower the threshold to catch more malignant cases."
            )

    c_curve, c_cm = st.columns([1.45, 1], gap="large")
    with c_curve:
        st.subheader(f"{selected_model}: Precision, Recall & F1 vs. Threshold")
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["precision"], name="Precision", line=dict(color="#2563eb", width=2.5)))
        fig_t.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["recall"], name="Malignant Recall", line=dict(color="#dc2626", width=2.5)))
        fig_t.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["f1"], name="F1-score", line=dict(color="#16a34a", width=2.2, dash="dashdot")))
        fig_t.add_hline(y=0.95, line_dash="dot", line_color="darkred", annotation_text="Target Recall = 0.95")
        fig_t.add_vline(x=float(current_row["threshold"]), line_dash="dash", line_color="#7c3aed", annotation_text=f"Selected ({current_row['threshold']:.2f})")
        fig_t.update_layout(
            xaxis=dict(title="Decision Threshold P(Malignant)", range=[0.05, 0.95]),
            yaxis=dict(title="Metric Score", range=[0.5, 1.03]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=40, b=20, l=40, r=20),
            height=400,
        )
        st.plotly_chart(fig_t, width="stretch")

    with c_cm:
        st.subheader("Confusion Matrix at Selected Threshold")
        cm_z = [
            [int(current_row["tn"]), int(current_row["fp"])],
            [int(current_row["fn"]), int(current_row["tp"])],
        ]
        cm_text = [
            [f"TN: {int(current_row['tn'])}", f"FP: {int(current_row['fp'])}"],
            [f"FN: {int(current_row['fn'])}", f"TP: {int(current_row['tp'])}"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Pred: Benign (0)", "Pred: Malignant (1)"],
                y=["True: Benign (0)", "True: Malignant (1)"],
                text=cm_text,
                texttemplate="%{text}",
                textfont={"size": 16},
                colorscale="Blues",
                showscale=False,
            )
        )
        fig_cm.update_layout(
            yaxis=dict(autorange="reversed"),
            margin=dict(t=30, b=20, l=20, r=20),
            height=400,
        )
        st.plotly_chart(fig_cm, width="stretch")

    st.subheader("Original Threshold Analysis Graph (from `figures/threshold_analysis.png`)")
    st.image(load_figure_image("threshold_analysis.png"), width="stretch")


# -----------------------------------------------------------------------------
# Page 4: Interactive Prediction
# -----------------------------------------------------------------------------
elif page == "Interactive Prediction":
    st.markdown(
        """
        <div class="main-header">
            <h1>Interactive Tumor Diagnosis Prediction</h1>
            <p>Enter all 30 cell-nucleus measurements and click <b>Predict Tumor</b> to classify using the pre-trained Logistic Regression pipeline</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    feature_names = [feat["name"] for feat in feature_metadata]

    # Initialize session state feature values with dataset medians
    for feat in feature_metadata:
        key = f"feat_{feat['name']}"
        if key not in st.session_state:
            st.session_state[key] = round(feat["median"], 5)

    def load_sample_callback(sample: dict) -> None:
        for fname, fval in sample["features"].items():
            st.session_state[f"feat_{fname}"] = round(float(fval), 5)
        st.session_state["loaded_note"] = (
            f"Loaded **{sample['label']}** (Actual Label: `{sample['true_diagnosis']}`). "
            "Click **Predict Tumor** below to run prediction."
        )
        st.session_state.pop("prediction_output", None)

    def reset_inputs_callback() -> None:
        for feat in feature_metadata:
            st.session_state[f"feat_{feat['name']}"] = round(feat["median"], 5)
        st.session_state["loaded_note"] = "Inputs reset to dataset median baseline values."
        st.session_state.pop("prediction_output", None)

    # Preset Loader Bar
    st.markdown("#### Quick Load Sample Biopsy")
    preset_cols = st.columns(len(sample_cases))
    for idx, sample in enumerate(sample_cases):
        preset_cols[idx].button(
            sample["label"],
            key=f"preset_btn_{idx}",
            on_click=load_sample_callback,
            args=(sample,),
            width="stretch",
        )

    if "loaded_note" in st.session_state:
        st.info(st.session_state["loaded_note"])

    # Model & Threshold Selection (defaults to trained Logistic Regression model)
    available_model_names = list(model_metrics.keys())
    default_model_idx = available_model_names.index("Logistic Regression") if "Logistic Regression" in available_model_names else 0

    cfg_col1, cfg_col2 = st.columns([1.2, 1.2], gap="large")
    with cfg_col1:
        pred_model_name = st.selectbox(
            "Pre-Trained Model",
            available_model_names,
            index=default_model_idx,
            help="Uses the pre-trained Logistic Regression pipeline by default (Test ROC-AUC = 0.9960).",
        )
    with cfg_col2:
        pred_threshold = st.slider(
            "Decision Threshold for Malignant Classification",
            min_value=0.05,
            max_value=0.95,
            value=0.32 if pred_model_name == "Logistic Regression" else 0.50,
            step=0.01,
            help="0.32 is the optimal high-sensitivity threshold for Logistic Regression (Malignant Recall = 0.9762).",
        )

    st.markdown("#### Enter 30 Tumor Measurements")
    tab_mean, tab_err, tab_worst = st.tabs(
        ["Mean Features (10)", "Standard Error Features (10)", "Worst (Largest) Features (10)"]
    )

    mean_feats = feature_metadata[0:10]
    err_feats = feature_metadata[10:20]
    worst_feats = feature_metadata[20:30]

    def render_feature_inputs(feat_list: list, tab_container) -> None:
        with tab_container:
            cols = st.columns(2, gap="medium")
            for i, feat in enumerate(feat_list):
                col_widget = cols[i % 2]
                max_bound = max(feat["max"] * 1.5, feat["max"] + 1.0)
                step_val = max((feat["max"] - feat["min"]) / 200.0, 0.0001)
                fmt = "%.5f" if feat["max"] < 1.0 else "%.4f"
                col_widget.number_input(
                    label=feat["name"],
                    min_value=0.0,
                    max_value=float(round(max_bound, 4)),
                    step=float(step_val),
                    format=fmt,
                    key=f"feat_{feat['name']}",
                    help=(
                        f"Range in dataset: [{feat['min']:.4f}, {feat['max']:.4f}] | "
                        f"Benign mean: {feat['benign_mean']:.4f} | Malignant mean: {feat['malignant_mean']:.4f}"
                    ),
                )

    render_feature_inputs(mean_feats, tab_mean)
    render_feature_inputs(err_feats, tab_err)
    render_feature_inputs(worst_feats, tab_worst)

    st.markdown("---")
    btn_col1, btn_col2 = st.columns([2, 1], gap="medium")
    with btn_col1:
        predict_clicked = st.button("Predict Tumor", type="primary", width="stretch")
    with btn_col2:
        st.button("Reset Inputs", on_click=reset_inputs_callback, width="stretch")

    # Run prediction only when Predict Tumor is clicked
    if predict_clicked:
        active_pipe = models.get(pred_model_name)
        if active_pipe is None:
            err_detail = model_load_errors.get(pred_model_name, "Trained model file is missing.")
            st.session_state["prediction_output"] = {
                "error": (
                    f"Unable to run prediction because the trained **{pred_model_name}** model is unavailable "
                    f"({err_detail}). Run `python export_artifacts.py` inside `A1_Breast_Cancer/` to restore it."
                )
            }
        else:
            try:
                # Preserve exact training feature order and preprocessing pipeline
                expected_cols = (
                    list(active_pipe.feature_names_in_)
                    if hasattr(active_pipe, "feature_names_in_")
                    else feature_names
                )
                input_row = pd.DataFrame(
                    [[float(st.session_state[f"feat_{col}"]) for col in expected_cols]],
                    columns=expected_cols,
                )

                supports_proba = hasattr(active_pipe, "predict_proba")
                if supports_proba:
                    probs = active_pipe.predict_proba(input_row)[0]
                    prob_benign = float(probs[0])
                    prob_malignant = float(probs[1])
                    pred_class = 1 if prob_malignant >= pred_threshold else 0
                else:
                    pred_class = int(active_pipe.predict(input_row)[0])
                    prob_benign = None
                    prob_malignant = None

                # Cross-model comparison for all available pre-trained models
                consensus_rows = []
                for mname in available_model_names:
                    mpipe = models.get(mname)
                    if mpipe is None:
                        consensus_rows.append({
                            "Model": mname,
                            "Prediction": "Unavailable",
                            "Malignant Prob (%)": "N/A",
                            "Benign Prob (%)": "N/A",
                        })
                        continue
                    m_cols = list(mpipe.feature_names_in_) if hasattr(mpipe, "feature_names_in_") else feature_names
                    m_input = input_row[m_cols]
                    if hasattr(mpipe, "predict_proba"):
                        mp = mpipe.predict_proba(m_input)[0]
                        p_mal = float(mp[1])
                        p_ben = float(mp[0])
                        label_out = "Malignant" if p_mal >= pred_threshold else "Benign"
                        consensus_rows.append({
                            "Model": mname,
                            "Prediction": label_out,
                            "Malignant Prob (%)": f"{p_mal * 100:.2f}%",
                            "Benign Prob (%)": f"{p_ben * 100:.2f}%",
                        })
                    else:
                        cls_out = int(mpipe.predict(m_input)[0])
                        consensus_rows.append({
                            "Model": mname,
                            "Prediction": "Malignant" if cls_out == 1 else "Benign",
                            "Malignant Prob (%)": "N/A",
                            "Benign Prob (%)": "N/A",
                        })

                st.session_state["prediction_output"] = {
                    "error": None,
                    "model_name": pred_model_name,
                    "threshold": float(pred_threshold),
                    "pred_class": pred_class,
                    "label": "Malignant" if pred_class == 1 else "Benign",
                    "supports_proba": supports_proba,
                    "prob_benign": prob_benign,
                    "prob_malignant": prob_malignant,
                    "consensus_rows": consensus_rows,
                }
            except Exception as exc:
                st.session_state["prediction_output"] = {
                    "error": f"Prediction failed due to an unexpected error: {exc}"
                }

    # Display prediction output if available
    pred_out = st.session_state.get("prediction_output")
    if pred_out is not None:
        st.divider()
        st.subheader("Prediction Result")
        if pred_out.get("error"):
            st.error(pred_out["error"])
        else:
            prob_benign = pred_out["prob_benign"]
            prob_malignant = pred_out["prob_malignant"]
            supports_proba = pred_out["supports_proba"]
            used_model = pred_out["model_name"]
            used_thresh = pred_out["threshold"]

            res_left, res_right = st.columns([1.25, 1], gap="large")
            with res_left:
                prob_line = (
                    f"<b>Malignant Probability:</b> {prob_malignant * 100:.2f}% &nbsp;|&nbsp; "
                    f"<b>Benign Probability:</b> {prob_benign * 100:.2f}%<br>"
                    if supports_proba
                    else "<i>Probability scores are not supported by this model.</i><br>"
                )
                if pred_out["pred_class"] == 1:
                    st.markdown(
                        f"""
                        <div class="pred-card-malignant">
                            <h2 style="margin:0; color:#991b1b;">⚠️ Prediction: Malignant</h2>
                            <p style="margin:0.6rem 0 0 0; font-size:1.08rem;">
                                {prob_line}
                                Model: <b>{used_model}</b> &nbsp;|&nbsp; Threshold: <b>{used_thresh:.2f}</b>
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="pred-card-benign">
                            <h2 style="margin:0; color:#065f46;">✅ Prediction: Benign</h2>
                            <p style="margin:0.6rem 0 0 0; font-size:1.08rem;">
                                {prob_line}
                                Model: <b>{used_model}</b> &nbsp;|&nbsp; Threshold: <b>{used_thresh:.2f}</b>
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                st.markdown("##### Cross-Model Comparison on Current Sample")
                st.dataframe(pd.DataFrame(pred_out["consensus_rows"]), width="stretch", hide_index=True)

            with res_right:
                if supports_proba:
                    fig_prob = go.Figure(
                        go.Bar(
                            x=[prob_benign * 100, prob_malignant * 100],
                            y=["Benign", "Malignant"],
                            orientation="h",
                            text=[f"{prob_benign * 100:.2f}%", f"{prob_malignant * 100:.2f}%"],
                            textposition="auto",
                            marker_color=["#10b981", "#ef4444"],
                        )
                    )
                    fig_prob.add_vline(
                        x=used_thresh * 100,
                        line_dash="dash",
                        line_color="#1e293b",
                        annotation_text=f"Cutoff {used_thresh*100:.0f}%",
                    )
                    fig_prob.update_layout(
                        title=f"Class Probabilities ({used_model})",
                        xaxis=dict(title="Probability (%)", range=[0, 105]),
                        margin=dict(t=45, b=20, l=20, r=20),
                        height=270,
                    )
                    st.plotly_chart(fig_prob, width="stretch")
    else:
        st.caption("Adjust the 30 measurements (or load a sample biopsy above) and click **Predict Tumor** to view the diagnosis.")


# -----------------------------------------------------------------------------
# Page 5: Figures Gallery
# -----------------------------------------------------------------------------
elif page == "Figures Gallery":
    st.markdown(
        """
        <div class="main-header">
            <h1>Project Visualizations Gallery</h1>
            <p>All existing graphs saved in <code>A1_Breast_Cancer/figures/</code> from the executed notebook</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gallery_items = [
        ("class_distribution.png", "1. Class Distribution (n = 569)", "357 Benign (62.7%) and 212 Malignant (37.3%) samples."),
        ("correlation_heatmap.png", "2. Feature Correlation Heatmap", "30x30 Pearson correlation matrix highlighting 21 pairs with |r| >= 0.90."),
        ("confusion_matrices.png", "3. Test Set Confusion Matrices", "Side-by-side confusion matrices at default threshold 0.50 (Positive = Malignant)."),
        ("roc_curves.png", "4. ROC Curves Comparison", "Logistic Regression (AUC=0.9960), SVM RBF (AUC=0.9957), Random Forest (AUC=0.9929)."),
        ("threshold_analysis.png", "5. Threshold Analysis (Recall >= 0.95)", "Precision, Recall, F1, FP, and FN trade-off across decision thresholds."),
        ("feature_importance.png", "6. Feature Importance & Coefficients", "Top 15 features from Random Forest Gini importance and Logistic Regression coefficients."),
    ]

    for i in range(0, len(gallery_items), 2):
        c_left, c_right = st.columns(2, gap="large")
        for col, item in zip((c_left, c_right), gallery_items[i : i + 2]):
            fname, title, caption = item
            with col:
                st.subheader(title)
                st.image(load_figure_image(fname), width="stretch")
                st.caption(caption)
