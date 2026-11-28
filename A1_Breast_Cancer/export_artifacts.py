"""Export the exact tuned models and verified project metrics from A1_Breast_Cancer.ipynb.

Run once to serialize the pre-trained pipelines (.joblib) and evaluation artifacts (.json)
into A1_Breast_Cancer/models/ so app.py loads them directly without retraining.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    # 1. Load dataset with exact target mapping from A1_Breast_Cancer.ipynb
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = (pd.Series(data.target, name="target") == 0).astype(int)  # 1 = Malignant, 0 = Benign

    # 2. Exact Stratified 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 3. Exact tuned pipelines matching GridSearchCV best_params_ in A1_Breast_Cancer.ipynb
    model_specs = {
        "Logistic Regression": {
            "filename": "logistic_regression.joblib",
            "best_params": {"clf__C": 1.0, "clf__solver": "liblinear"},
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, solver="liblinear", max_iter=5000, random_state=RANDOM_STATE)),
            ]),
        },
        "SVM (RBF)": {
            "filename": "svm_rbf.joblib",
            "best_params": {"clf__C": 100.0, "clf__gamma": 0.001},
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=100.0, gamma=0.001, probability=True, random_state=RANDOM_STATE)),
            ]),
        },
        "Random Forest": {
            "filename": "random_forest.joblib",
            "best_params": {"clf__n_estimators": 100, "clf__max_depth": 10, "clf__min_samples_split": 2},
            "pipeline": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", RandomForestClassifier(n_estimators=100, max_depth=10, min_samples_split=2, random_state=RANDOM_STATE)),
            ]),
        },
    }

    scoring_metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    model_metrics = {}
    threshold_sweeps = {}
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)

    for name, spec in model_specs.items():
        pipe = spec["pipeline"]
        cv_out = cross_validate(pipe, X_train, y_train, cv=cv_strategy, scoring=scoring_metrics, n_jobs=-1)
        pipe.fit(X_train, y_train)

        # Save trained pipeline
        joblib.dump(pipe, MODELS_DIR / spec["filename"])

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = [int(v) for v in cm.ravel()]
        fpr, tpr, _ = roc_curve(y_test, y_proba)

        model_metrics[name] = {
            "model_file": spec["filename"],
            "best_params": spec["best_params"],
            "cv": {
                "accuracy_mean": float(cv_out["test_accuracy"].mean()),
                "accuracy_std": float(cv_out["test_accuracy"].std()),
                "precision_mean": float(cv_out["test_precision"].mean()),
                "precision_std": float(cv_out["test_precision"].std()),
                "recall_mean": float(cv_out["test_recall"].mean()),
                "recall_std": float(cv_out["test_recall"].std()),
                "f1_mean": float(cv_out["test_f1"].mean()),
                "f1_std": float(cv_out["test_f1"].std()),
                "roc_auc_mean": float(cv_out["test_roc_auc"].mean()),
                "roc_auc_std": float(cv_out["test_roc_auc"].std()),
            },
            "test": {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred)),
                "recall": float(recall_score(y_test, y_pred)),
                "f1": float(f1_score(y_test, y_pred)),
                "roc_auc": float(roc_auc_score(y_test, y_proba)),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "roc_curve": {
                    "fpr": [float(v) for v in fpr],
                    "tpr": [float(v) for v in tpr],
                },
            },
        }

        sweep_rows = []
        for t in thresholds:
            preds_t = (y_proba >= t).astype(int)
            tn_t, fp_t, fn_t, tp_t = [int(v) for v in confusion_matrix(y_test, preds_t).ravel()]
            sweep_rows.append({
                "threshold": float(t),
                "accuracy": float(accuracy_score(y_test, preds_t)),
                "precision": float(precision_score(y_test, preds_t, zero_division=0)),
                "recall": float(recall_score(y_test, preds_t, zero_division=0)),
                "f1": float(f1_score(y_test, preds_t, zero_division=0)),
                "tp": tp_t,
                "fp": fp_t,
                "tn": tn_t,
                "fn": fn_t,
            })
        threshold_sweeps[name] = sweep_rows

    # Verify exact consistency with executed notebook metrics
    assert round(model_metrics["Logistic Regression"]["test"]["roc_auc"], 4) == 0.9960
    assert round(model_metrics["SVM (RBF)"]["test"]["roc_auc"], 4) == 0.9957
    assert round(model_metrics["Random Forest"]["test"]["roc_auc"], 4) == 0.9929
    assert round(model_metrics["Logistic Regression"]["test"]["accuracy"], 4) == 0.9737

    # 4. Feature metadata (ranges & class means for interactive sliders/inputs)
    feature_metadata = []
    for col in X.columns:
        feature_metadata.append({
            "name": col,
            "min": float(X[col].min()),
            "max": float(X[col].max()),
            "mean": float(X[col].mean()),
            "median": float(X[col].median()),
            "std": float(X[col].std()),
            "benign_mean": float(X.loc[y == 0, col].mean()),
            "malignant_mean": float(X.loc[y == 1, col].mean()),
        })

    # 5. Real test set sample cases for quick demonstration in the prediction UI
    lr_pipe = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    test_df = X_test.copy()
    test_df["_y_true"] = y_test.values
    test_df["_lr_prob"] = lr_probs

    benign_clear = test_df[test_df["_y_true"] == 0].sort_values("_lr_prob").iloc[0]
    malignant_clear = test_df[test_df["_y_true"] == 1].sort_values("_lr_prob", ascending=False).iloc[0]
    borderline = test_df.iloc[(test_df["_lr_prob"] - 0.45).abs().argsort().iloc[0]]

    def pack_sample(label: str, row: pd.Series) -> dict:
        return {
            "label": label,
            "true_diagnosis": "Malignant" if int(row["_y_true"]) == 1 else "Benign",
            "features": {col: float(row[col]) for col in X.columns},
        }

    sample_cases = [
        pack_sample("Typical Benign Biopsy (Test Sample)", benign_clear),
        pack_sample("Typical Malignant Biopsy (Test Sample)", malignant_clear),
        pack_sample("Borderline Biopsy (Test Sample)", borderline),
    ]

    artifacts = {
        "best_model": "Logistic Regression",
        "dataset_summary": {
            "total_samples": int(len(X)),
            "num_features": int(X.shape[1]),
            "missing_values": int(X.isnull().sum().sum()),
            "benign_count": int((y == 0).sum()),
            "malignant_count": int((y == 1).sum()),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "train_malignant": int(y_train.sum()),
            "test_malignant": int(y_test.sum()),
            "high_corr_pairs_count": 21,
        },
        "model_metrics": model_metrics,
        "threshold_sweeps": threshold_sweeps,
        "feature_metadata": feature_metadata,
        "sample_cases": sample_cases,
    }

    with open(MODELS_DIR / "project_artifacts.json", "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    print("Exported models and verified project_artifacts.json to:", MODELS_DIR)


if __name__ == "__main__":
    main()
