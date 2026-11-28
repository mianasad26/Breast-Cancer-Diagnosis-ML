# Breast Cancer Diagnosis ML Project (Topic A1)

An end-to-end machine learning classification pipeline and interactive Streamlit dashboard for **Breast Cancer Diagnosis** using the **Wisconsin Diagnostic** dataset (`sklearn.datasets.load_breast_cancer`).

## Repository Contents

- [`A1_Breast_Cancer/A1_Breast_Cancer.ipynb`](A1_Breast_Cancer/A1_Breast_Cancer.ipynb) — Executed Jupyter Notebook covering EDA, leak-free preprocessing, 5-fold Stratified `GridSearchCV` tuning, evaluation, threshold analysis (`Malignant Recall >= 0.95`), and feature importance.
- [`A1_Breast_Cancer/app.py`](A1_Breast_Cancer/app.py) — Multi-page interactive Streamlit dashboard using the pre-trained `.joblib` pipelines for live tumor prediction, model comparison, threshold exploration, and visualization gallery.
- [`A1_Breast_Cancer/report/A1_Breast_Cancer_Report.md`](A1_Breast_Cancer/report/A1_Breast_Cancer_Report.md) — Detailed technical report summarizing methodology and verified findings.
- [`A1_Breast_Cancer/figures/`](A1_Breast_Cancer/figures/) — High-resolution diagnostic plots (`class_distribution.png`, `correlation_heatmap.png`, `confusion_matrices.png`, `roc_curves.png`, `threshold_analysis.png`, `feature_importance.png`).
- [`A1_Breast_Cancer/models/`](A1_Breast_Cancer/models/) — Serialized `.joblib` pipelines (`Logistic Regression`, `SVM (RBF)`, `Random Forest`) and `project_artifacts.json`.
- [`A1_Breast_Cancer/README.md`](A1_Breast_Cancer/README.md) — Project-level documentation.

## Dataset Summary

- **Dataset:** `sklearn.datasets.load_breast_cancer` (`569` samples, `30` numerical features, `0` missing values)
- **Classes:** `357` Benign (`62.74%`), `212` Malignant (`37.26%`)
- **Target Mapping:** `1 = Malignant` (Positive), `0 = Benign` (Negative)
- **Split:** Stratified 80/20 (`455` train / `114` test, `random_state=42`) with `StandardScaler` fitted inside `Pipeline`.

## Quick Start

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r A1_Breast_Cancer/requirements.txt
pip install -r A1_Breast_Cancer/requirements_app.txt
```

### 2. Run the Jupyter Notebook
```bash
cd A1_Breast_Cancer
jupyter nbconvert --to notebook --execute --inplace A1_Breast_Cancer.ipynb
```

### 3. Launch the Streamlit Dashboard
From the repository root:
```bash
streamlit run A1_Breast_Cancer/app.py
```

## Verified Model Results (Test Set, n = 114)

| Model | CV ROC-AUC (Mean ± Std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.9959 ± 0.0046` | `0.9737` | `0.9756` | `0.9524` | `0.9639` | **`0.9960`** |
| **SVM (RBF)** | `0.9960 ± 0.0043` | `0.9737` | `1.0000` | `0.9286` | `0.9630` | `0.9957` |
| **Random Forest** | `0.9890 ± 0.0068` | `0.9737` | `1.0000` | `0.9286` | `0.9630` | `0.9929` |

- **Threshold Tuning (Logistic Regression):** Adjusting the classification cutoff from `0.50` to `0.32` increases Malignant Recall from `0.9524` to `0.9762` (Precision `0.9762`, F1 `0.9762`, Accuracy `0.9825`), cutting False Negatives from `2` to `1` while keeping False Positives at `1`.
