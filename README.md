<h1 align="center">Team Analytics Avengers</h1>

# Employee Attrition Prediction Using Voting Classifiers

A supervised binary classification project that predicts employee attrition (`Attrition`: `Yes` → `1`, `No` → `0`) using an ensemble **Voting Classifier** built on **Random Forest**, **Gradient Boosting**, and **XGBoost**.

## Problem Definition

Employee turnover incurs significant recruitment, onboarding, and institutional knowledge costs. By aggregating predictions across multiple distinct tree-based learning algorithms, this project compares **Hard Voting**, **Soft Voting (Simple Average)**, and **Soft Voting (Weighted Average)** to identify employees at risk of leaving so management can take proactive retention measures.

## Concepts Used

- **Supervised Binary Classification**: Predicting positive (`1`) vs. negative (`0`) attrition outcomes.
- **Ensemble Learning (`VotingClassifier`)**:
  - **Hard Voting (Majority Rule)**: Each base model casts a discrete class vote; the majority label wins.
  - **Soft Voting (Simple Average)**: Averages predicted class probabilities equally across all base models.
  - **Soft Voting (Weighted Average)**: Averages predicted class probabilities using normalized 5-fold stratified cross-validation ROC-AUC weights computed on the training set.
- **Exploratory Data Analysis & Preprocessing**: Dropping static/identifier columns (`EmployeeCount`, `EmployeeNumber`, `StandardHours`, `Over18`), one-hot encoding categorical features, stratified train/test splitting (`80/20`), and feature scaling with `StandardScaler`.

## Tech Stack

- **Language**: Python 3.11
- **Data Manipulation**: `pandas`, `numpy`
- **Visualization**: `matplotlib`, `seaborn`
- **Machine Learning**: `scikit-learn` (`VotingClassifier`, `RandomForestClassifier`, `GradientBoostingClassifier`, `StandardScaler`, `train_test_split`), `xgboost` (`XGBClassifier`)
- **Environment**: Jupyter Notebook / Google Colab

## Project Structure

```text
.
├── data/
│   └── employee_attrition.csv          # 1,470 employee records x 35 features
├── outputs/
│   ├── eda_overview.png                # Target balance, OverTime, Department, MonthlyIncome
│   ├── eda_roles_correlation.png       # Attrition by JobRole & correlation heatmap
│   ├── model_comparison.csv            # Test-set metrics for base & voting models
│   ├── roc_curves.png                  # ROC curves for base & soft-voting models
│   ├── summary.json                    # Structured EDA & training summary
│   ├── voting_comparison.png           # Bar chart comparing the 3 voting architectures
│   └── voting_confusion_matrices.png   # Confusion matrices for the 3 voting models
├── src/
│   ├── attrition_pipeline.py           # End-to-end EDA, training & evaluation script
│   └── build_notebook.py               # Script to generate the Jupyter notebook
├── employee_attrition_prediction.ipynb # Executed notebook with embedded plots
└── requirements.txt
```

## Setup & Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run the end-to-end pipeline
python src/attrition_pipeline.py
```

Or open `employee_attrition_prediction.ipynb` in Jupyter / Google Colab.

## Results Summary

- **Dataset**: `1,470` rows, `35` columns (`1,233` `No` / `83.88%`, `237` `Yes` / `16.12%`), `0` missing values, `44` encoded features after preprocessing.
- **5-Fold Stratified CV ROC-AUC (Training Set)** & derived weights:
  - Random Forest: `0.8067` (weight `0.3298`)
  - Gradient Boosting: `0.8251` (weight `0.3373`)
  - XGBoost: `0.8143` (weight `0.3329`)

### Test Set Performance (`294` samples)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.8265 | 0.4474 | 0.3617 | 0.4000 | 0.7754 |
| Gradient Boosting | 0.8537 | 0.6250 | 0.2128 | 0.3175 | 0.8015 |
| XGBoost | 0.8673 | 0.7857 | 0.2340 | 0.3607 | 0.7871 |
| **Voting (Hard)** | 0.8537 | 0.6111 | 0.2340 | 0.3385 | 0.6029* |
| **Voting (Soft - Simple Avg)** | 0.8503 | 0.5789 | 0.2340 | 0.3333 | 0.7990 |
| **Voting (Soft - Weighted Avg)** | 0.8503 | 0.5789 | 0.2340 | 0.3333 | 0.7991 |

*\*Hard voting does not expose `predict_proba`; its ROC-AUC is computed from discrete class predictions rather than probability scores.*
