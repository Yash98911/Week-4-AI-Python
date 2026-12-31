# Week 4 — Machine Learning Algorithms & Model Evaluation

**Domain:** Artificial Intelligence  
**Topics:** Machine learning algorithms, classification, regression, model evaluation and a mini project

This folder contains the complete Week 4 assignment. All code is written in simple, beginner-friendly Python using `pandas`, `scikit-learn`, `matplotlib` and `seaborn`. Every chart, table and number in the reports can be reproduced by running the notebook or the Python script.

---

## Project Files

```text
Week-4-AI/
├── Project_Report.pdf               Full report: Tasks 1–5 + appendix (17 pages)
├── Task1_ML_Algorithms_Report.pdf   Standalone Task 1 report (3 pages)
├── Mini_Project_Report.pdf          Standalone Task 5 report (1 page, 354 words)
├── Week4_ML_Project.ipynb           Executed notebook with code, outputs and charts
├── Week4_ML_Project.py              Plain Python version of the same workflow
├── Week4_ML_Project.html            Browser view of the executed notebook
├── Dataset.csv                      Breast Cancer Wisconsin (Diagnostic) dataset
├── Regression_Dataset.csv           California Housing dataset
├── README.md                        This file
├── requirements.txt                 Python packages needed to run the project
├── Screenshots/                     7 charts and 3 notebook output screenshots
├── Results/                         Saved predictions, metrics and coefficients
└── scripts/                         Data preparation, notebook and PDF builders
```

### Results folder

| File | Contents |
|---|---|
| `Results/metrics.json` | All classification and regression metrics used in the reports |
| `Results/model_comparison.csv` | Logistic Regression vs Decision Tree comparison table |
| `Results/classification_predictions.csv` | Predictions and probabilities for all 114 test patients |
| `Results/regression_metrics.csv` | MAE, MSE, RMSE and R² for Linear Regression |
| `Results/regression_predictions.csv` | Actual, predicted and residual values for 4,128 test rows |
| `Results/regression_coefficients.csv` | Linear Regression coefficients sorted by size |

---

## Datasets and Sources

| Dataset | Rows | Features | Target | Source |
|---|---:|---:|---|---|
| Breast Cancer Wisconsin (Diagnostic) | 569 | 30 | `diagnosis` (0 = Malignant, 1 = Benign) | UCI Machine Learning Repository — <https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic> (via `sklearn.datasets.load_breast_cancer`) |
| California Housing | 20,640 | 8 | `MedHouseVal` (median house value in $100,000s) | 1990 California census; Pace & Barry (1997), StatLib (via `sklearn.datasets.fetch_california_housing`) |

Both CSV files are included, so the project runs offline. To regenerate them from scikit-learn, run:

```bash
python scripts/prepare_data.py
```

---

## Task Summary

### Task 1 — Machine Learning Algorithms (20 marks)

`Task1_ML_Algorithms_Report.pdf` (3 pages) explains four core algorithms in plain language:

1. **Logistic Regression** — predicts a class using a probability and a decision boundary.
2. **Decision Tree** — asks a series of if/else questions to split the data.
3. **K-Nearest Neighbors (KNN)** — classifies a point by the majority vote of its nearest neighbours.
4. **Linear Regression** — predicts a number by fitting a straight line.

For each algorithm the report covers the idea, how it works, where it is used, a real-world example, advantages, limitations and a short selection guide. Page 3 adds a comparison table and advice on how to choose the right algorithm.

### Task 2 — Build Classification Models (20 marks)

- **Dataset:** Breast Cancer Wisconsin (Diagnostic), 569 patients, 30 numeric features.
- **Cleaning:** 0 missing values, 0 duplicate rows, all 569 rows kept.
- **Split:** 80/20 stratified (`random_state=42`) → 455 training rows, 114 test rows.
- **Model 1:** `StandardScaler` + `LogisticRegression(max_iter=1000)` in a pipeline.
- **Model 2:** `DecisionTreeClassifier(max_depth=4)`.
- **Output:** predictions for all 114 test patients in `Results/classification_predictions.csv`.

### Task 3 — Build a Regression Model (20 marks)

- **Dataset:** California Housing, 20,640 block groups, 8 numeric features.
- **Cleaning:** 0 missing values, 0 duplicate rows, all 20,640 rows kept.
- **Split:** 80/20 (`random_state=42`) → 16,512 training rows, 4,128 test rows.
- **Model:** `LinearRegression()` with the raw feature units.
- **Output:** predictions, residuals and coefficients in `Results/`, plus actual-vs-predicted and residual plots.

### Task 4 — Model Evaluation and Comparison (20 marks)

The positive class for classification is **Malignant (label 0)** because missing a cancer case is the most costly error.

| Model | Accuracy | Precision (Malignant) | Recall (Malignant) | F1-score (Malignant) |
|---|---:|---:|---:|---:|
| **Logistic Regression** | **98.25%** | **97.62%** | **97.62%** | **97.62%** |
| Decision Tree | 93.86% | 90.70% | 92.86% | 91.76% |

Confusion matrices (rows = actual, columns = predicted, order Malignant / Benign):

| Model | Matrix |
|---|---|
| Logistic Regression | `[[41, 1], [1, 71]]` — 2 errors |
| Decision Tree | `[[39, 3], [4, 68]]` — 7 errors |

Regression metrics on the 4,128 test rows:

| Metric | Value | Meaning |
|---|---:|---|
| MAE | 0.5332 (≈ $53,320) | Average absolute error |
| MSE | 0.5559 | Average squared error |
| RMSE | 0.7456 (≈ $74,558) | Typical error in $100,000s |
| R² | 0.5758 | 57.58% of the variation in house value is explained |

**Conclusion:** Logistic Regression performed better on every classification metric and is the model I would select, mainly because it has higher recall for malignant cases and far fewer errors (2 vs 7).

### Task 5 — Mini Project: ML Model Comparison (20 marks)

`Mini_Project_Report.pdf` is a 354-word report (within the required 250–400 words) covering the full workflow:

problem definition → dataset → cleaning → data analysis → feature selection → train/test split → two models → predictions → evaluation → comparison → conclusion.

The report and full Task 5 section include five visualisations:

1. Class distribution (`Screenshots/01_class_distribution.png`)
2. Correlation heatmap (`Screenshots/02_correlation_heatmap.png`)
3. Confusion matrices (`Screenshots/03_confusion_matrices.png`)
4. Model comparison chart (`Screenshots/04_model_comparison.png`)
5. Decision Tree feature importance (`Screenshots/05_feature_importance.png`)

Two more charts support the regression task:

6. Actual vs predicted house values (`Screenshots/06_actual_vs_predicted.png`)
7. Residual analysis (`Screenshots/07_residuals.png`)

Three extra screenshots come from the executed notebook and show the code with its output:

8. `Screenshots/08_notebook_classification_predictions.png` — classification models and test predictions
9. `Screenshots/09_notebook_classification_evaluation.png` — classification metrics and confusion matrices
10. `Screenshots/10_notebook_regression_metrics.png` — regression metrics (MAE, MSE, RMSE, R²)

---

## How to Run

### 1. Install the packages

```bash
pip install -r requirements.txt
```

### 2. Run the project

Open `Week4_ML_Project.ipynb` in Jupyter Notebook / JupyterLab and choose **Run → Run All Cells**.

Or run the plain Python version:

```bash
python Week4_ML_Project.py
```

Both versions read `Dataset.csv` and `Regression_Dataset.csv`, print the results, save the charts to `Screenshots/` and save the tables to `Results/`.

### 3. Rebuild the PDF reports (optional)

```bash
python scripts/make_pdfs.py
```

This rebuilds `Task1_ML_Algorithms_Report.pdf`, `Mini_Project_Report.pdf` and `Project_Report.pdf`. The reports read their numbers from `Results/metrics.json`.

To refresh the three notebook output screenshots (optional, Windows + Google Chrome):

```bash
jupyter nbconvert --to html Week4_ML_Project.ipynb --output Week4_ML_Project.html
python scripts/make_notebook_screenshots.py
```

---

## Requirements

- Python 3.10 or newer (developed with Python 3.13)
- See `requirements.txt` for the exact packages and versions
- No internet connection is needed after the packages are installed because both datasets are included as CSV files

---

## Notes and Limitations

- This is an educational project, **not** a medical device or diagnostic tool.
- The classification results come from a single train/test split on a small, single-source dataset (569 patients). k-fold cross-validation and external validation would be needed before any real-world use.
- The regression model is a simple baseline (`R² = 0.5758`). The residual plots show non-random patterns, so a non-linear model or richer features could improve it.
- All datasets are public and cited in the reports and README.
