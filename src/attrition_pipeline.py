"""End-to-end Employee Attrition Prediction pipeline using Voting Classifiers."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier,
)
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


STATIC_COLUMNS = ["EmployeeCount", "EmployeeNumber", "StandardHours", "Over18"]
CATEGORICAL_COLUMNS = [
    "BusinessTravel",
    "Department",
    "EducationField",
    "Gender",
    "JobRole",
    "MaritalStatus",
    "OverTime",
]

FEATURE_GROUPS = {
    "Demographics & Profile": [
        "Age",
        "Gender",
        "MaritalStatus",
        "Education",
        "EducationField",
        "DistanceFromHome",
    ],
    "Role & Tenure": [
        "Department",
        "JobRole",
        "JobLevel",
        "JobInvolvement",
        "OverTime",
        "BusinessTravel",
        "TotalWorkingYears",
        "YearsAtCompany",
        "YearsInCurrentRole",
        "YearsSinceLastPromotion",
        "YearsWithCurrManager",
        "NumCompaniesWorked",
    ],
    "Satisfaction Indicators": [
        "EnvironmentSatisfaction",
        "JobSatisfaction",
        "RelationshipSatisfaction",
        "WorkLifeBalance",
    ],
    "Compensation & Performance": [
        "MonthlyIncome",
        "DailyRate",
        "HourlyRate",
        "MonthlyRate",
        "PercentSalaryHike",
        "PerformanceRating",
        "StockOptionLevel",
    ],
    "Static Metadata": STATIC_COLUMNS,
}


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the employee attrition dataset from CSV."""
    return pd.read_csv(csv_path)


def run_eda(df: pd.DataFrame, output_dir: Path) -> dict:
    """Compute EDA summary statistics and save key visualizations."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="muted")

    attrition_counts = df["Attrition"].value_counts()
    attrition_rate = (df["Attrition"] == "Yes").mean()

    static_summary = {
        col: {"nunique": int(df[col].nunique()), "sample": str(df[col].iloc[0])}
        for col in STATIC_COLUMNS
    }

    # 1. Target balance & key categorical drivers
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.countplot(data=df, x="Attrition", hue="Attrition", legend=False, ax=axes[0, 0])
    axes[0, 0].set_title(f"Attrition Distribution (Yes: {attrition_rate:.1%})")

    sns.countplot(data=df, x="OverTime", hue="Attrition", ax=axes[0, 1])
    axes[0, 1].set_title("Attrition by OverTime")

    sns.countplot(data=df, x="Department", hue="Attrition", ax=axes[1, 0])
    axes[1, 0].set_title("Attrition by Department")
    axes[1, 0].tick_params(axis="x", rotation=15)

    sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", hue="Attrition", legend=False, ax=axes[1, 1])
    axes[1, 1].set_title("Monthly Income vs Attrition")

    plt.tight_layout()
    plt.savefig(output_dir / "eda_overview.png", dpi=150)
    plt.close(fig)

    # 2. JobRole attrition rate & numerical correlation heatmap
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

    numeric_cols = df.drop(columns=["EmployeeCount", "EmployeeNumber", "StandardHours"]).select_dtypes(
        include=[np.number]
    )
    corr = numeric_cols.corr()
    sns.heatmap(corr, cmap="coolwarm", center=0, linewidths=0.3, ax=axes[1])
    axes[1].set_title("Numerical Feature Correlation Heatmap")

    plt.tight_layout()
    plt.savefig(output_dir / "eda_roles_correlation.png", dpi=150)
    plt.close(fig)

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "attrition_counts": {str(k): int(v) for k, v in attrition_counts.items()},
        "attrition_rate": float(attrition_rate),
        "static_summary": static_summary,
    }


def preprocess_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """Drop static columns, encode categoricals, split, and scale features."""
    cleaned = df.drop(columns=STATIC_COLUMNS).copy()
    cleaned["Attrition"] = cleaned["Attrition"].map({"Yes": 1, "No": 0})

    X = cleaned.drop(columns=["Attrition"])
    y = cleaned["Attrition"]

    X_encoded = pd.get_dummies(X, columns=CATEGORICAL_COLUMNS, drop_first=True, dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_encoded.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_encoded.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, list(X_encoded.columns)


def build_base_models(random_state: int = 42) -> list[tuple[str, object]]:
    """Construct the three optimized base classifiers."""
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


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
        roc_auc_type = "probability"
    else:
        y_prob = None
        roc_auc = roc_auc_score(y_test, y_pred)
        roc_auc_type = "hard_label"

    return {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc,
        "ROC-AUC Type": roc_auc_type,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Train base models and all three Voting Classifiers, evaluate, and plot results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    base_estimators = build_base_models(random_state=random_state)

    # Compute CV ROC-AUC weights on training data only (avoids test leakage)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    cv_scores = {}
    for short_name, est in base_estimators:
        scores = cross_val_score(est, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[short_name] = float(np.mean(scores))

    total_cv = sum(cv_scores.values())
    weights = [round(cv_scores[name] / total_cv, 4) for name, _ in base_estimators]

    # Fit individual base models for benchmarking
    fitted_models = {}
    results = []
    display_names = {
        "rf": "Random Forest",
        "gb": "Gradient Boosting",
        "xgb": "XGBoost",
    }
    for short_name, est in base_estimators:
        est.fit(X_train, y_train)
        fitted_models[display_names[short_name]] = est
        results.append(evaluate_model(display_names[short_name], est, X_test, y_test))

    # Build and fit the three Voting Classifiers
    voting_hard = VotingClassifier(
        estimators=build_base_models(random_state=random_state),
        voting="hard",
        n_jobs=-1,
    )
    voting_soft_simple = VotingClassifier(
        estimators=build_base_models(random_state=random_state),
        voting="soft",
        n_jobs=-1,
    )
    voting_soft_weighted = VotingClassifier(
        estimators=build_base_models(random_state=random_state),
        voting="soft",
        weights=weights,
        n_jobs=-1,
    )

    ensembles = [
        ("Voting (Hard)", voting_hard),
        ("Voting (Soft - Simple Avg)", voting_soft_simple),
        ("Voting (Soft - Weighted Avg)", voting_soft_weighted),
    ]

    for name, ens in ensembles:
        ens.fit(X_train, y_train)
        fitted_models[name] = ens
        results.append(evaluate_model(name, ens, X_test, y_test))

    metrics_df = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k not in ("y_pred", "y_prob")}
            for r in results
        ]
    )
    metrics_df.to_csv(output_dir / "model_comparison.csv", index=False)

    # Plot 1: Metric comparison across voting architectures
    voting_df = metrics_df[metrics_df["Model"].str.startswith("Voting")].set_index("Model")
    ax = voting_df[["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]].plot(
        kind="bar", figsize=(11, 6), ylim=(0, 1.05)
    )
    ax.set_title("Voting Classifier Architectures — Test Set Performance")
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=10)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "voting_comparison.png", dpi=150)
    plt.close()

    # Plot 2: Confusion matrices for the three Voting Classifiers
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    voting_results = [r for r in results if r["Model"].startswith("Voting")]
    for ax_i, res in zip(axes, voting_results):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax_i)
        ax_i.set_title(res["Model"])
        ax_i.set_xlabel("Predicted")
        ax_i.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "voting_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Plot 3: ROC curves for soft-voting ensembles and base models
    fig, ax = plt.subplots(figsize=(8, 6))
    for res in results:
        if res["y_prob"] is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            ax.plot(fpr, tpr, label=f"{res['Model']} (AUC = {res['ROC-AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random Baseline")
    ax.set_title("ROC Curves — Base Models & Soft Voting Ensembles")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curves.png", dpi=150)
    plt.close(fig)

    best_voting = (
        metrics_df[metrics_df["Model"].str.startswith("Voting")]
        .sort_values(by=["ROC-AUC", "F1-Score"], ascending=False)
        .iloc[0]
        .to_dict()
    )

    reports = {
        res["Model"]: classification_report(y_test, res["y_pred"], output_dict=False)
        for res in voting_results
    }

    summary = {
        "cv_roc_auc": cv_scores,
        "soft_weighted_weights": dict(zip(["rf", "gb", "xgb"], weights)),
        "best_voting_model": best_voting,
        "classification_reports": reports,
    }
    return metrics_df, summary


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    df = load_dataset(root / "data" / "employee_attrition.csv")
    output_dir = root / "outputs"

    eda_summary = run_eda(df, output_dir)
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(df)
    metrics_df, train_summary = train_and_evaluate(
        X_train, X_test, y_train, y_test, output_dir
    )

    full_summary = {
        "eda": eda_summary,
        "num_encoded_features": len(feature_names),
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "cv_roc_auc": train_summary["cv_roc_auc"],
        "soft_weighted_weights": train_summary["soft_weighted_weights"],
        "best_voting_model": train_summary["best_voting_model"],
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(full_summary, f, indent=2)

    print("=== EDA Summary ===")
    print(f"Dataset shape: {eda_summary['rows']} rows x {eda_summary['columns']} cols")
    print(f"Missing values: {eda_summary['missing_values']} | Duplicates: {eda_summary['duplicate_rows']}")
    print(f"Attrition counts: {eda_summary['attrition_counts']} ({eda_summary['attrition_rate']:.2%} Yes)")
    print(f"\nEncoded feature count: {len(feature_names)}")
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"\n5-Fold CV ROC-AUC (Train): {train_summary['cv_roc_auc']}")
    print(f"Normalized Weights (RF, GB, XGB): {train_summary['soft_weighted_weights']}")
    print("\n=== Test Set Model Comparison ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Classification Reports (Voting Models) ===")
    for name, report in train_summary["classification_reports"].items():
        print(f"\n--- {name} ---\n{report}")


if __name__ == "__main__":
    main()
