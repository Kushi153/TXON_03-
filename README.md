# TXON_03 — Basic ML Model

**Intern:** Buddha Ravi Teja  
**Internship:** TXON Data Science Internship (1–30 December 2026)  
**Task 3:** Basic Machine Learning Model with Scikit-Learn

## Objective

Train a basic machine learning model to predict diabetes (Outcome) from patient features, and measure it honestly on test data the model has not seen during training.

## Dataset

**Pima Indians Diabetes dataset (cleaned in Task 1, explored in Task 2)** — 768 patients, 8 features, 1 target. Outcome: 1 = diabetic (268 patients), 0 = not diabetic (500 patients).

## Files in this repository

| File | What it is |
|---|---|
| `diabetes-cleaned.csv` | Cleaned dataset from Task 1 |
| `TXON_03_basic_ml_model.ipynb` | Jupyter notebook with the full model process, step by step |
| `confusion_matrix.png` | Visual 1 — Confusion matrix |
| `actual_vs_predicted.png` | Visual 2 — Actual vs Predicted chart |
| `feature_importance.png` | Visual 3 — Feature coefficients |
| `README.md` | This file |

## Model process

1. **Load** — Read `diabetes-cleaned.csv`. Shape: `(768, 9)`.
2. **Features and target** — X = 8 feature columns, y = Outcome. Outcome is removed from X so the model cannot cheat.
3. **Train/test split** — 80/20 split with `random_state=42` and `stratify=y`. Train: 614 rows. Test: 154 rows.
4. **Scaling** — `StandardScaler`, because Glucose is around 100 while DiabetesPedigreeFunction is around 0.5.
5. **Model** — Logistic Regression, because Outcome is a yes/no classification target.
6. **Measure** — Accuracy, MSE on predicted probability, confusion matrix and classification report on the test set.

## Results

- **Accuracy: about 82.5%** on the test set (154 patients).
- **MSE (predicted probability): about 0.148**
- Confusion matrix: true negatives 95, false positives 5, false negatives 22, true positives 32.
- False negatives are the dangerous mistakes here: a diabetic patient predicted as not diabetic.

## Visuals

### 1. Confusion matrix

![Confusion matrix](confusion_matrix.png)

### 2. Actual vs Predicted

![Actual vs Predicted](actual_vs_predicted.png)

### 3. Feature importance (coefficients)

![Feature importance](feature_importance.png)

## Key insight

Glucose is the strongest feature in the model, followed by BMI. This matches Task 2 EDA, where Glucose had the highest correlation with Outcome (about 0.49). The model learned the same story the data showed.

## Tools used

- Python 3.14.10 (py314)
- Pandas
- NumPy
- Scikit-Learn
- Seaborn
- Matplotlib
- Jupyter Notebook

## How to run

1. Keep the notebook and `diabetes-cleaned.csv` in the same folder.
2. Run the notebook cells in order, from Step 0 to Step 6.
