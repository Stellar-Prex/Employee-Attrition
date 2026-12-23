"""Generate the Employee Attrition Prediction Jupyter Notebook."""

from pathlib import Path
import nbformat as nbf


def create_notebook(output_path: Path) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(
        nbf.v4.new_markdown_cell(
            """# Employee Attrition Prediction Using Voting Classifier Ensembles

## 1. Problem Definition
Employee attrition prediction is a supervised binary classification task aimed at identifying employees likely to resign (`Attrition = "Yes"` -> `1`, `Attrition = "No"` -> `0`). By aggregating predictions across three diverse tree-based learners (**Random Forest**, **Gradient Boosting**, and **XGBoost**) using **Hard**, **Soft (Simple Average)**, and **Soft (Weighted Average)** Voting Classifiers, management can proactively identify retention risks.

## 2. Implementation Workflow
1. Import Necessary Libraries
2. Import the Dataset
3. Exploratory Data Analysis (EDA) across Demographics, Role & Tenure, Satisfaction, Compensation, and Static Metadata
4. Feature Engineering & Preprocessing (drop static fields, encode categoricals, scale features, stratified split)
5. Train Base Models & Voting Classifiers (Hard, Soft - Simple Average, Soft - Weighted Average)
6. Model Evaluation & Comparison (Accuracy, Precision, Recall, F1-Score, ROC-AUC)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 1. Import Necessary Libraries
import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)
from xgboost import XGBClassifier

sns.set_theme(style="whitegrid", palette="muted")
RANDOM_STATE = 42"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 2. Import the Dataset
df = pd.read_csv("data/employee_attrition.csv")
print(f"Dataset shape: {df.shape}")
df.head()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 3. Exploratory Data Analysis (EDA)
print("Missing values:", df.isna().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("\\nAttrition distribution:")
print(df["Attrition"].value_counts())
print(f"Attrition rate: {(df['Attrition'] == 'Yes').mean():.2%}")

static_cols = ["EmployeeCount", "EmployeeNumber", "StandardHours", "Over18"]
print("\\nStatic / Identifier columns unique counts:")
print(df[static_cols].nunique())"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# EDA Visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.countplot(data=df, x="Attrition", hue="Attrition", legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Target Distribution (Attrition)")

sns.countplot(data=df, x="OverTime", hue="Attrition", ax=axes[0, 1])
axes[0, 1].set_title("Attrition by OverTime")

sns.countplot(data=df, x="Department", hue="Attrition", ax=axes[1, 0])
axes[1, 0].set_title("Attrition by Department")
axes[1, 0].tick_params(axis="x", rotation=15)

sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="Attrition", legend=False, ax=axes[1, 1])
axes[1, 1].set_title("Monthly Income vs Attrition")

plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Attrition Rate by JobRole & Numerical Correlation Heatmap
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

role_rate = (
    df.assign(AttritionFlag=(df["Attrition"] == "Yes").astype(int))
    .groupby("JobRole")["AttritionFlag"]
    .mean()
    .sort_values(ascending=True)
)
role_rate.plot(kind="barh", color="steelblue", ax=axes[0])
axes[0].set_title("Attrition Rate by Job Role")
axes[0].set_xlabel("Attrition Rate")

numeric_cols = df.drop(columns=["EmployeeCount", "EmployeeNumber", "StandardHours"]).select_dtypes(include=[np.number])
sns.heatmap(numeric_cols.corr(), cmap="coolwarm", center=0, linewidths=0.3, ax=axes[1])
axes[1].set_title("Numerical Feature Correlation Heatmap")

plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 4. Feature Engineering & Preprocessing
categorical_cols = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

cleaned = df.drop(columns=static_cols).copy()
cleaned["Attrition"] = cleaned["Attrition"].map({"Yes": 1, "No": 0})

X = cleaned.drop(columns=["Attrition"])
y = cleaned["Attrition"]

X_encoded = pd.get_dummies(X, columns=categorical_cols, drop_first=True, dtype=int)

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_encoded.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_encoded.columns, index=X_test.index)

print(f"Encoded features: {X_encoded.shape[1]}")
print(f"Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 5. Base Models & Performance-Based Weights (5-Fold Stratified CV on Training Set)
def build_base_models(random_state=RANDOM_STATE):
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=random_state,
    )
    xgb = XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    return [("rf", rf), ("gb", gb), ("xgb", xgb)]

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = {}
for short_name, est in build_base_models():
    scores = cross_val_score(est, X_train_scaled, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_scores[short_name] = float(np.mean(scores))

total_cv = sum(cv_scores.values())
weights = [round(cv_scores[name] / total_cv, 4) for name in ["rf", "gb", "xgb"]]
print("5-Fold CV ROC-AUC (Train):", cv_scores)
print("Normalized Weights (RF, GB, XGB):", weights)"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 6. Train Base Models & Three Voting Classifier Architectures
voting_hard = VotingClassifier(estimators=build_base_models(), voting="hard", n_jobs=-1)
voting_soft_simple = VotingClassifier(estimators=build_base_models(), voting="soft", n_jobs=-1)
voting_soft_weighted = VotingClassifier(estimators=build_base_models(), voting="soft", weights=weights, n_jobs=-1)

models = {
    "Random Forest": build_base_models()[0][1],
    "Gradient Boosting": build_base_models()[1][1],
    "XGBoost": build_base_models()[2][1],
    "Voting (Hard)": voting_hard,
    "Voting (Soft - Simple Avg)": voting_soft_simple,
    "Voting (Soft - Weighted Avg)": voting_soft_weighted,
}

results = []
predictions = {}
probabilities = {}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    predictions[name] = y_pred
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        probabilities[name] = y_prob
        auc = roc_auc_score(y_test, y_prob)
        auc_type = "probability"
    else:
        auc = roc_auc_score(y_test, y_pred)
        auc_type = "hard_label"

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": auc,
        "ROC-AUC Type": auc_type,
    })

metrics_df = pd.DataFrame(results)
metrics_df"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# 7. Model Evaluation & Comparison Visualizations
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax_i, name in enumerate(["Voting (Hard)", "Voting (Soft - Simple Avg)", "Voting (Soft - Weighted Avg)"]):
    cm = confusion_matrix(y_test, predictions[name])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[ax_i])
    axes[ax_i].set_title(name)
    axes[ax_i].set_xlabel("Predicted")
    axes[ax_i].set_ylabel("Actual")
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(8, 6))
for name, y_prob in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, y_prob):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Random Baseline")
ax.set_title("ROC Curves — Base Models & Soft Voting Ensembles")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """# Classification Reports for Voting Classifiers
for name in ["Voting (Hard)", "Voting (Soft - Simple Avg)", "Voting (Soft - Weighted Avg)"]:
    print(f"=== {name} ===")
    print(classification_report(y_test, predictions[name]))"""
        )
    )

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11",
        },
    }
    nbf.write(nb, output_path)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    create_notebook(root / "employee_attrition_prediction.ipynb")
    print("Notebook created.")
