"""
Customer Churn Prediction - Supervised Machine Learning (Binary Classification)

Pipeline:
  1. Load and clean the Telco Customer Churn data
  2. Preprocess (scale numeric, one-hot encode categorical) inside a sklearn Pipeline
  3. Compare Logistic Regression, Random Forest, XGBoost with cross-validation
  4. Tune the best candidate with GridSearchCV
  5. Evaluate on a held-out test set and save plots + the trained model

Run:  python churn_model.py
"""

import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent  # works no matter where you run it from
CSV_NAME = "Telco-Customer-Churn.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)


def find_data() -> Path:
    """Use the CSV from data/ or next to this script; download it if missing."""
    for candidate in (BASE_DIR / "data" / CSV_NAME, BASE_DIR / CSV_NAME):
        if candidate.exists():
            return candidate
    target = BASE_DIR / "data" / CSV_NAME
    target.parent.mkdir(exist_ok=True)
    print(f"Dataset not found locally. Downloading to {target} ...")
    urllib.request.urlretrieve(DATA_URL, target)
    return target


# ---------------------------------------------------------------- 1. Load + clean
def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=["customerID"])

    # TotalCharges has blank strings for brand-new customers (tenure == 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Simple engineered features."""
    df = df.copy()
    df["AvgMonthlySpend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    service_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    df["NumServices"] = (df[service_cols] == "Yes").sum(axis=1)
    return df


# ---------------------------------------------------------------- 2. Preprocessing
def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def main() -> None:
    df = add_features(load_data(find_data()))
    print(f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Churn rate: {df['Churn'].mean():.1%}\n")

    X, y = df.drop(columns="Churn"), df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    pre = build_preprocessor(X_train)
    neg, pos = np.bincount(y_train)

    # ------------------------------------------------------------ 3. Compare models
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4,
            scale_pos_weight=neg / pos, eval_metric="logloss",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}
    print("5-fold cross-validation (ROC-AUC) on the training set:")
    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        cv_results[name] = scores.mean()
        print(f"  {name:<20} {scores.mean():.4f} (+/- {scores.std():.4f})")

    # ------------------------------------------------------------ 4. Tune the best
    best_name = max(cv_results, key=cv_results.get)
    print(f"\nBest baseline: {best_name} -> tuning with GridSearchCV")

    grids = {
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
        "Random Forest": {
            "model__max_depth": [6, 10, None],
            "model__min_samples_leaf": [1, 5, 10],
        },
        "XGBoost": {
            "model__max_depth": [3, 4, 5],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__n_estimators": [200, 300],
        },
    }
    search = GridSearchCV(
        Pipeline([("pre", pre), ("model", models[best_name])]),
        grids[best_name], cv=cv, scoring="roc_auc", n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    print(f"Best params: {search.best_params_}")
    print(f"Best CV ROC-AUC: {search.best_score_:.4f}")

    # ------------------------------------------------------------ 5. Final evaluation
    proba = best_model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print("\n=== Held-out test set results ===")
    print(f"Accuracy : {accuracy_score(y_test, pred):.4f}")
    print(f"Precision: {precision_score(y_test, pred):.4f}")
    print(f"Recall   : {recall_score(y_test, pred):.4f}")
    print(f"F1-score : {f1_score(y_test, pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, proba):.4f}\n")
    print(classification_report(y_test, pred, target_names=["Stayed", "Churned"]))

    # Plots
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Stayed", "Churned"], cmap="Blues"
    )
    plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    RocCurveDisplay.from_predictions(y_test, proba, name=best_name)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "roc_curve.png", dpi=150)
    plt.close()

    # Feature importance / coefficients
    names = best_model.named_steps["pre"].get_feature_names_out()
    clf = best_model.named_steps["model"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=names)
    else:
        imp = pd.Series(np.abs(clf.coef_[0]), index=names)
    imp.index = [n.split("__", 1)[1] for n in imp.index]
    top = imp.sort_values(ascending=False).head(12)
    print("Top drivers of churn:")
    print(top.round(4).to_string())

    top[::-1].plot(kind="barh", figsize=(8, 5), color="#2a6fdb")
    plt.title("Top 12 Features Driving Churn")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(best_model, OUT_DIR / "churn_model.joblib")
    print(f"\nSaved model and plots to {OUT_DIR}")


if __name__ == "__main__":
    main()