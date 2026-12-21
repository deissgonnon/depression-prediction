"""Student depression prediction: cleaned pipeline and model comparison.

Run from the repository root:
    python src/train.py

Writes metrics to results/metrics.json and figures to results/.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SEED = 42

SLEEP = {"Less than 5 hours": 4, "5-6 hours": 5.5, "7-8 hours": 7.5, "More than 8 hours": 9}
DIET = {"Unhealthy": 0, "Moderate": 1, "Healthy": 2}
YES_NO = {"No": 0, "Yes": 1}


def load_clean(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    # 99.9 % of rows are students, so job-related columns carry almost no information.
    df = df[df["Profession"] == "Student"].drop(columns=["id", "Profession", "Work Pressure", "Job Satisfaction"])
    df = df.rename(columns={"Have you ever had suicidal thoughts ?": "Suicidal Thoughts"})
    df["Sleep Duration"] = df["Sleep Duration"].map(SLEEP)          # "Others" -> NaN -> imputed
    df["Dietary Habits"] = df["Dietary Habits"].map(DIET)
    df["Gender"] = (df["Gender"] == "Male").astype(int)
    for col in ["Suicidal Thoughts", "Family History of Mental Illness"]:
        df[col] = df[col].map(YES_NO)
    df["Financial Stress"] = pd.to_numeric(df["Financial Stress"], errors="coerce")
    y = df.pop("Depression")
    return df, y


def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical = ["City", "Degree"]
    numeric = [c for c in X.columns if c not in categorical]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), categorical),
    ])


def models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, C=0.5),
        "k-NN (k=15)": KNeighborsClassifier(n_neighbors=15),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED),
    }


def original_notebook_bug(X_train, X_test, y_train, y_test) -> dict:
    """Reproduce the original notebook: the scaler was fitted but never applied to the test set."""
    num = X_train.select_dtypes("number").fillna(0)
    num_test = X_test[num.columns].fillna(0)
    scaler = StandardScaler().fit(num)
    knn = KNeighborsClassifier(n_neighbors=14).fit(scaler.transform(num), y_train)
    return {
        "test_accuracy_without_scaling_test_set": round(accuracy_score(y_test, knn.predict(num_test.values)), 3),
        "test_accuracy_with_fix": round(accuracy_score(y_test, knn.predict(scaler.transform(num_test))), 3),
    }


def main() -> None:
    OUT.mkdir(exist_ok=True)
    X, y = load_clean(ROOT / "students.csv")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = {"rows": int(len(X)), "positive_rate": round(float(y.mean()), 3), "models": {}}
    fitted = {}
    for name, clf in models().items():
        pipe = Pipeline([("prep", preprocessor(X)), ("clf", clf)])
        cvres = cross_validate(pipe, X_train, y_train, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=1)
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results["models"][name] = {
            "cv_accuracy": round(cvres["test_accuracy"].mean(), 3),
            "cv_f1": round(cvres["test_f1"].mean(), 3),
            "cv_roc_auc": round(cvres["test_roc_auc"].mean(), 3),
            "test_accuracy": round(accuracy_score(y_test, pred), 3),
            "test_f1": round(f1_score(y_test, pred), 3),
            "test_recall": round(recall_score(y_test, pred), 3),
            "test_roc_auc": round(roc_auc_score(y_test, proba), 3),
        }
        fitted[name] = pipe
        print(f"{name:20s} {results['models'][name]}")

    results["original_notebook"] = original_notebook_bug(X_train, X_test, y_train, y_test)
    print("original notebook:", results["original_notebook"])

    best = max(results["models"], key=lambda n: results["models"][n]["cv_roc_auc"])
    results["best_model_by_cv_auc"] = best

    # Confusion matrix of the best model
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test, display_labels=["No", "Yes"],
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(f"{best} - test set")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # Permutation importance (on original columns, so it reads in plain terms)
    imp = permutation_importance(fitted[best], X_test, y_test, n_repeats=5, random_state=SEED,
                                 scoring="roc_auc", n_jobs=1)
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(X_test.columns[order], imp.importances_mean[order], xerr=imp.importances_std[order], color="#3B6EA5")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("Which features the model relies on")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=130)
    plt.close(fig)
    results["feature_importance"] = {c: round(float(v), 4) for c, v in
                                     sorted(zip(X_test.columns, imp.importances_mean), key=lambda t: -t[1])}

    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print("best:", best)


if __name__ == "__main__":
    main()
