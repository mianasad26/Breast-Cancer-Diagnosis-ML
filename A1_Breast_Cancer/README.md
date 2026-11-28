# Topic A1: Breast Cancer Diagnosis (Wisconsin Diagnostic Dataset)

An end-to-end, leak-free machine learning project and interactive Streamlit dashboard for classifying breast tumor biopsies as **Malignant** or **Benign** using the Breast Cancer Wisconsin (Diagnostic) dataset (`sklearn.datasets.load_breast_cancer`).

## Project Structure

```text
A1_Breast_Cancer/
├── A1_Breast_Cancer.ipynb           # Fully executed Jupyter notebook with explanations & outputs
├── app.py                           # Interactive Streamlit web dashboard
├── export_artifacts.py              # Script that exports trained pipelines & verified metrics
├── figures/                         # Generated visualizations (300 DPI PNGs)
│   ├── class_distribution.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrices.png
│   ├── roc_curves.png
│   ├── threshold_analysis.png
│   └── feature_importance.png
├── models/                          # Pre-trained .joblib pipelines & project_artifacts.json
│   ├── logistic_regression.joblib
│   ├── svm_rbf.joblib
│   ├── random_forest.joblib
│   └── project_artifacts.json
├── report/
│   └── A1_Breast_Cancer_Report.md   # Complete report based on verified experimental results
├── README.md
├── requirements.txt                 # Dependencies for notebook & modeling
└── requirements_app.txt             # Dependencies for Streamlit dashboard
```

## Dataset Information

- **Source:** `sklearn.datasets.load_breast_cancer()`
- **Samples & Features:** `569` samples, `30` numerical cell-nucleus features (`10` mean, `10` standard error, `10` worst), `0` missing values.
- **Class Distribution:** `357` Benign (`62.74%`) and `212` Malignant (`37.26%`).
- **Target Mapping:** Converted scikit-learn's default encoding (`0 = malignant`, `1 = benign`) so **`1 = Malignant` (Positive class)** and **`0 = Benign` (Negative class)**.
- **Train/Test Split:** Stratified 80/20 split (`random_state=42`) yielding `455` training samples (`170` malignant) and `114` test samples (`42` malignant, `72` benign).
- **Leakage Prevention:** `StandardScaler` is applied inside `sklearn.pipeline.Pipeline` so scaling parameters are learned strictly from training folds.

## Installation

```bash
# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install core ML and notebook dependencies
pip install -r A1_Breast_Cancer/requirements.txt

# Install Streamlit dashboard dependencies
pip install -r A1_Breast_Cancer/requirements_app.txt
```

## How to Run

### 1. Run the Jupyter Notebook
```bash
cd A1_Breast_Cancer
jupyter nbconvert --to notebook --execute --inplace A1_Breast_Cancer.ipynb
```
Or open `A1_Breast_Cancer/A1_Breast_Cancer.ipynb` interactively with `jupyter notebook` or `jupyter lab`.

### 2. Run the Interactive Streamlit Dashboard
From the repository root:
```bash
streamlit run A1_Breast_Cancer/app.py
```
Then open `http://localhost:8501` in your browser. The dashboard loads the pre-trained `.joblib` pipelines and verified metrics directly without retraining and includes:
- **Overview & EDA** (class balance, feature statistics, correlation heatmap)
- **Model Performance** (model comparison table, interactive bar & ROC charts, confusion matrices, feature importance)
- **Threshold Analysis** (interactive decision-threshold slider & FP/FN trade-off)
- **Interactive Prediction** (30-feature input form, sample biopsy presets, **Predict Tumor** & **Reset Inputs** buttons, Benign/Malignant prediction + probabilities)
- **Figures Gallery** (all 6 saved PNG figures)

## Actual Model Results (Held-Out Test Set, n = 114)

All three models were tuned using 5-fold Stratified `GridSearchCV` exclusively on the 455 training samples:

| Model | Best Hyperparameters | CV ROC-AUC (Mean ± Std) | CV Accuracy (Mean ± Std) | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `C=1.0`, `solver='liblinear'` | `0.9959 ± 0.0046` | `0.9736 ± 0.0149` | `0.9737` | `0.9756` | `0.9524` | `0.9639` | **`0.9960`** |
| **SVM (RBF)** | `C=100.0`, `gamma=0.001` | `0.9960 ± 0.0043` | `0.9736 ± 0.0112` | `0.9737` | `1.0000` | `0.9286` | `0.9630` | `0.9957` |
| **Random Forest** | `n_estimators=100`, `max_depth=10`, `min_samples_split=2` | `0.9890 ± 0.0068` | `0.9648 ± 0.0146` | `0.9737` | `1.0000` | `0.9286` | `0.9630` | `0.9929` |

- **Threshold Analysis (Best Model: Logistic Regression):**
  - Default (`0.50`): Recall = `0.9524`, Precision = `0.9756`, F1 = `0.9639`, FP = `1`, FN = `2`.
  - Optimal (`0.32`): Recall = `0.9762`, Precision = `0.9762`, F1 = `0.9762`, Accuracy = `0.9825`, FP = `1`, FN = `1`.
  - Max Sensitivity (`0.06`): Recall = `1.0000`, Precision = `0.8077`, F1 = `0.8936`, FP = `10`, FN = `0`.
