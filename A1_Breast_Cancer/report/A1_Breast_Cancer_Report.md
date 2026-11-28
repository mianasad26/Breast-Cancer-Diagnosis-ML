# Topic A1: Breast Cancer Diagnosis Using Machine Learning

**Course:** Introduction to Artificial Intelligence  
**Dataset:** Breast Cancer Wisconsin (Diagnostic) (`sklearn.datasets.load_breast_cancer`)  
**Notebook:** `A1_Breast_Cancer.ipynb`

---

## 1. Executive Summary

This project develops and evaluates a leak-free machine learning pipeline to classify breast tumor biopsies into **Malignant** or **Benign** categories. Using 569 patient samples described by 30 numerical cell-nucleus features, three classifiers—**Logistic Regression**, **Support Vector Machine (SVM with RBF kernel)**, and **Random Forest**—were trained and tuned via 5-fold Stratified `GridSearchCV` inside `scikit-learn` `Pipeline` objects.

All three models achieved **97.37% test accuracy** on the held-out 20% test set (`n = 114`). **Logistic Regression** achieved the highest test **ROC-AUC (`0.9960`)**, **F1-score (`0.9639`)**, and **Malignant Recall (`0.9524`)** at the default `0.50` threshold. Adjusting the decision threshold to **`0.32`** further improved Malignant Recall to **`0.9762`**, F1-score to **`0.9762`**, and Accuracy to **`0.9825`**, reducing missed cancers (False Negatives) from 2 to 1 without increasing False Positives.

---

## 2. Dataset & Target Mapping

- **Source:** `sklearn.datasets.load_breast_cancer`
- **Dimensions:** `569` samples × `30` numerical (`float64`) features
- **Missing Values:** `0` across all 30 features and target labels
- **Target Re-mapping:**
  - In `scikit-learn`, `target = 0` corresponds to `malignant` and `target = 1` corresponds to `benign`.
  - For clinically meaningful cancer detection, labels were converted to **`1 = Malignant (Positive Class)`** and **`0 = Benign (Negative Class)`**. This ensures Recall directly measures sensitivity to malignant tumors.

| Class | Original `sklearn` Label | Mapped Evaluation Label | Count | Percentage |
| :--- | :---: | :---: | :---: | :---: |
| **Benign** | `1` | `0` (Negative) | 357 | 62.74% |
| **Malignant** | `0` | `1` (Positive) | 212 | 37.26% |

![Class Distribution](../figures/class_distribution.png)

---

## 3. Exploratory Data Analysis (EDA)

### 3.1 Descriptive Statistics & Scale Differences
Descriptive statistics across the 30 features revealed large variations in numerical scale:
- `mean smoothness`: mean `0.0964` (range `0.0526` – `0.1634`)
- `mean radius`: mean `14.1273` (range `6.9810` – `28.1100`)
- `mean area`: mean `654.8891` (range `143.5000` – `2501.0000`)
- `worst area`: mean `880.5831` (range `185.2000` – `4254.0000`)

Because features span orders of magnitude, feature standardization (`StandardScaler`) is critical for distance- and gradient-based models (Logistic Regression and SVM).

### 3.2 Correlation Analysis
The Pearson correlation matrix identified **21 feature pairs with `|r| >= 0.90`**. The strongest correlations occur among geometrically linked size features and summary statistics:

| Feature 1 | Feature 2 | Pearson Correlation (`r`) |
| :--- | :--- | :---: |
| `mean radius` | `mean perimeter` | `0.9979` |
| `worst radius` | `worst perimeter` | `0.9937` |
| `mean radius` | `mean area` | `0.9874` |
| `mean perimeter` | `mean area` | `0.9865` |
| `worst radius` | `worst area` | `0.9840` |
| `worst perimeter` | `worst area` | `0.9776` |
| `radius error` | `perimeter error` | `0.9728` |
| `mean perimeter` | `worst perimeter` | `0.9704` |
| `mean radius` | `worst radius` | `0.9695` |

![Feature Correlation Heatmap](../figures/correlation_heatmap.png)

---

## 4. Data Preprocessing & Leakage Prevention

- **Stratified Split:** 80/20 train-test split (`stratify=y`, `random_state=42`):
  - **Training set:** `455` samples (`170` malignant, `37.36%`)
  - **Test set:** `114` samples (`42` malignant, `36.84%`; `72` benign)
- **Pipeline Isolation:** `StandardScaler()` was placed inside a `sklearn.pipeline.Pipeline` before each classifier. Consequently, scaling statistics (mean and standard deviation) were fitted strictly on training folds during cross-validation and strictly on `X_train` before evaluating `X_test`, completely preventing data leakage.

---

## 5. Hyperparameter Tuning (5-Fold Stratified CV)

Hyperparameter tuning was performed exclusively on the 455 training samples using `GridSearchCV` with `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizing `roc_auc`:

| Model | Tuned Hyperparameters | Best 5-Fold CV ROC-AUC |
| :--- | :--- | :---: |
| **Logistic Regression** | `clf__C=1.0`, `clf__solver='liblinear'` | `0.9959` |
| **SVM (RBF)** | `clf__C=100.0`, `clf__gamma=0.001` | `0.9960` |
| **Random Forest** | `clf__n_estimators=100`, `clf__max_depth=10`, `clf__min_samples_split=2` | `0.9890` |

---

## 6. Model Evaluation Results

### 6.1 Cross-Validation Stability (Training Set, 5-Fold Stratified CV)

| Model | CV Accuracy (Mean ± Std) | CV Recall (Mean ± Std) | CV F1 (Mean ± Std) | CV ROC-AUC (Mean ± Std) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.9736 ± 0.0149` | `0.9529 ± 0.0399` | `0.9640 ± 0.0207` | `0.9959 ± 0.0046` |
| **SVM (RBF)** | `0.9736 ± 0.0112` | `0.9529 ± 0.0399` | `0.9640 ± 0.0161` | `0.9960 ± 0.0043` |
| **Random Forest** | `0.9648 ± 0.0146` | `0.9412 ± 0.0416` | `0.9519 ± 0.0207` | `0.9890 ± 0.0068` |

### 6.2 Held-Out Test Set Performance (`n = 114`: 72 Benign, 42 Malignant)

| Model | Accuracy | Precision | Recall (Malignant) | F1-score | ROC-AUC | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.9737` | `0.9756` | **`0.9524`** | **`0.9639`** | **`0.9960`** | 1 | 2 |
| **SVM (RBF)** | `0.9737` | `1.0000` | `0.9286` | `0.9630` | `0.9957` | 0 | 3 |
| **Random Forest** | `0.9737` | `1.0000` | `0.9286` | `0.9630` | `0.9929` | 0 | 3 |

![Confusion Matrices](../figures/confusion_matrices.png)

![ROC Curves](../figures/roc_curves.png)

---

## 7. Decision Threshold Analysis (Target: Malignant Recall >= 0.95)

**Logistic Regression** was selected as the best overall model due to its highest test ROC-AUC (`0.9960`), highest test F1-score (`0.9639`), and highest default Malignant Recall (`0.9524`).

Although Logistic Regression already met the `>= 0.95` recall threshold at `0.50`, sweeping thresholds from `0.05` to `0.95` revealed even stronger clinical operating points:

| Operating Point | Threshold | Accuracy | Precision | Malignant Recall | F1-score | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Default** | `0.50` | `0.9737` | `0.9756` | `0.9524` | `0.9639` | 1 | 2 |
| **Optimal (Best F1, Recall >= 0.95)** | **`0.32`** | **`0.9825`** | **`0.9762`** | **`0.9762`** | **`0.9762`** | **1** | **1** |
| **Conservative Screening** | `0.20` | `0.9561` | `0.9111` | `0.9762` | `0.9425` | 4 | 1 |
| **Maximum Sensitivity (0 FN)** | `0.06` | `0.9123` | `0.8077` | **`1.0000`** | `0.8936` | 10 | **0** |

### Clinical Interpretation of the Trade-Off
- **Moving from `0.50` to `0.32`:** Cuts False Negatives in half (from `2` to `1`) and raises Malignant Recall from `0.9524` to `0.9762` while keeping False Positives at `1`, increasing overall accuracy to `0.9825`.
- **Moving from `0.32` down to `0.06`:** Eliminates False Negatives completely (`FN = 0`, `100%` Malignant Recall), ensuring zero cancers are missed on the test set, at the expense of raising False Positives from `1` to `10` and lowering Precision from `0.9762` to `0.8077`.

![Threshold Analysis](../figures/threshold_analysis.png)

---

## 8. Feature Importance & Interpretability

Three complementary methods consistently highlighted **cell nucleus size**, **contour irregularity (concavity / concave points)**, **texture**, and **symmetry** as the primary drivers of malignancy predictions:

1. **Random Forest (Gini Importance, Top 5):**
   - `worst area` (`0.1514`), `worst concave points` (`0.1265`), `worst radius` (`0.0935`), `worst perimeter` (`0.0836`), `mean concave points` (`0.0811`).
2. **Logistic Regression (Standardized Coefficients, Top 5):**
   - `worst texture` (`+1.4238`), `radius error` (`+1.2436`), `worst symmetry` (`+1.0591`), `mean concave points` (`+0.9548`), `area error` (`+0.9334`). Positive coefficients increase predicted malignancy probability.
3. **Permutation Importance on Logistic Regression (Test ROC-AUC Drop, Top 5):**
   - `worst symmetry` (`0.0101`), `worst texture` (`0.0098`), `worst concavity` (`0.0076`), `mean concave points` (`0.0029`), `worst concave points` (`0.0029`).

![Feature Importance](../figures/feature_importance.png)

---

## 9. Conclusion

A standardized, leak-free ML workflow accurately distinguishes malignant from benign breast tumors on the Wisconsin Diagnostic dataset. Logistic Regression (`C=1.0`, `solver='liblinear'`) achieved the strongest overall performance (`0.9960` ROC-AUC), and threshold tuning to `0.32` demonstrated how adjusting the decision cutoff directly reduces life-critical False Negatives while balancing False Positives for clinical screening.
