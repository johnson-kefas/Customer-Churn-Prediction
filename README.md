# Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer will churn, using the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

---

## Overview

Customer churn, when a subscriber cancels their service, is one of the most costly problems in subscription-based businesses. Acquiring a new customer costs 5–25× more than retaining an existing one. This project builds and evaluates three classification models to identify at-risk customers before they leave.

---

## Project Structure

```
.
├── churn_prediction_project.ipynb   # Main notebook (full pipeline)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset (IBM Telco sample)
└── README.md
```

---

## What the Notebook Covers

| Section | Topic |
|---------|-------|
| 1. Data Loading | Load dataset with a synthetic fallback if file is absent |
| 2. EDA | Class imbalance, numeric and categorical distributions |
| 3. Data Cleaning | Fix mixed types, impute missing values |
| 4. Feature Engineering | `AvgMonthlySpend`, `NumAddons` |
| 5. Encoding | Label encoding, ordinal mapping, one-hot encoding |
| 6. Train / Test Split | Stratified 80/20 split + StandardScaler |
| 7. Model Training | Logistic Regression, Random Forest, XGBoost |
| 8. Evaluation | Confusion matrix, ROC curves, Precision / Recall / F1 / AUC |
| 9. Feature Importance | LR coefficients + XGBoost gain scores |
| 10. Cross-Validation | Stratified 5-fold for robust estimates |
| 11. Threshold Tuning | Align decision boundary to business costs |

---

## Models Trained

| Model | Notes |
|-------|-------|
| Logistic Regression | Interpretable baseline; uses `class_weight="balanced"` |
| Random Forest | Ensemble method; robust to outliers |
| XGBoost | Gradient boosting; `scale_pos_weight` for imbalance |

All models address the ~26% / 74% class imbalance explicitly.

---

## Key Results

> Results below are from the synthetic fallback. Run with the real Kaggle dataset for production-quality figures.

| Model | AUC-ROC |
|-------|---------|
| Logistic Regression | ~0.75 |
| Random Forest | ~0.77 |
| XGBoost | ~0.80+ |

---

## Dataset

**Source:** [IBM Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Size:** 7,043 rows × 21 columns

**Target:** `Churn` — Yes / No (binary classification)

**Key features:** tenure, MonthlyCharges, Contract type, InternetService, PaymentMethod, and 15 others.

> The notebook ships with a synthetic 1,000-row replica that mirrors the real dataset's schema and correlations, so it runs fully self-contained without the CSV.

---

## How to Run

### Local

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost notebook
jupyter notebook churn_prediction_project.ipynb
```
## Business Takeaways

- Month-to-month contract customers are the highest churn risk — loyalty incentives can reduce this
- New customers (tenure < 6 months) need proactive onboarding and check-ins
- High monthly charges combined with fiber optic internet signal dissatisfaction
- Electronic check payers churn significantly more — nudging toward auto-pay helps

---

## Possible Extensions

- **SHAP values** for per-customer explanations (`pip install shap`)
- **Hyperparameter tuning** with Optuna or GridSearchCV
- **sklearn Pipeline** to prevent data leakage in cross-validation
- **REST API deployment** with FastAPI + Docker
- **Drift monitoring** with Evidently AI

---

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
```

---
