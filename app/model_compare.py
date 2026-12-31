"""
Compare several models for the Analyst Team (no Streamlit code).

The data is split FIRST. Filling missing values, scaling and one-hot encoding
live inside each model's pipeline, so they are fitted on training rows only.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.leakage import find_id_like_columns, single_feature_scan
from app.ml_pipeline import detect_problem_type
from app.model_trainer import _roc_auc, get_models

MAX_ROWS = 20000

NAMES = {
    "Classification": ["Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees", "AdaBoost"],
    "Regression": ["Linear Regression", "Decision Tree", "Random Forest", "Extra Trees", "AdaBoost"],
}


def _preprocessor(X):
    numeric = [c for c in X.columns
               if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    other = [c for c in X.columns if c not in numeric]
    return ColumnTransformer([
        ("numbers", Pipeline([("fill", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), numeric),
        ("text", Pipeline([("fill", SimpleImputer(strategy="constant", fill_value="Missing")),
                           ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
         other),
    ])


def _score(problem_type, model, X_test, y_test):
    prediction = model.predict(X_test)
    if problem_type == "Regression":
        return {"R2 Score": round(float(r2_score(y_test, prediction)), 4),
                "MAE": round(float(mean_absolute_error(y_test, prediction)), 4),
                "RMSE": round(float(mean_squared_error(y_test, prediction) ** 0.5), 4)}
    options = {"average": "weighted", "zero_division": 0}
    auc = _roc_auc(model, X_test, y_test)
    return {"Accuracy": round(float(accuracy_score(y_test, prediction)), 4),
            "Precision": round(float(precision_score(y_test, prediction, **options)), 4),
            "Recall": round(float(recall_score(y_test, prediction, **options)), 4),
            "F1 Score": round(float(f1_score(y_test, prediction, **options)), 4),
            "ROC-AUC": None if np.isnan(auc) else auc}


def compare_models(df, target):
    """Returns a plain dict (rows, best, failed, excluded, warnings). Raises ValueError."""
    work = df.dropna(subset=[target])
    if len(work) > MAX_ROWS:
        work = work.sample(MAX_ROWS, random_state=42)
    if len(work) < 20:
        raise ValueError("Not enough valid rows to train (need at least 20).")

    problem_type = detect_problem_type(work[target])
    excluded = [(name, "identifier") for name, _ in find_id_like_columns(work, target)]
    skip = {name for name, _ in excluded} | {target}
    features = [c for c in work.columns if c not in skip]
    for leak in single_feature_scan(work, features, target, problem_type):
        excluded.append((leak["feature"], "predicts the target on its own: possible leakage"))
        features.remove(leak["feature"])
    dates = [c for c in features if pd.api.types.is_datetime64_any_dtype(work[c])]
    excluded += [(c, "date column") for c in dates]
    features = [c for c in features if c not in dates]
    if not features:
        raise ValueError("No usable feature columns are left to train on.")

    X = work[features].copy()
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]) or pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan).map(
                lambda v: v if pd.isna(v) else str(v))

    stratify = None
    if problem_type == "Classification":
        y = work[target].astype(str)
        if y.nunique() < 2:
            raise ValueError("The target has only one class, so there is nothing to predict.")
        if y.value_counts().min() >= 2:
            stratify = y
        baseline_name, baseline = "Baseline (majority class)", DummyClassifier(strategy="most_frequent")
    else:
        y = work[target].astype(float)
        baseline_name, baseline = "Baseline (mean)", DummyRegressor()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify)

    available = get_models(problem_type, "Full AutoML")
    models = [(baseline_name, baseline)] + [(n, available.get(n)) for n in NAMES[problem_type]]

    rows, failed = [], []
    for name, estimator in models:
        try:
            if estimator is None:
                raise ValueError("this model is not available")
            model = Pipeline([("prepare", _preprocessor(X_train)), ("model", estimator)])
            model.fit(X_train, y_train)
            rows.append({"Model": name, **_score(problem_type, model, X_test, y_test)})
        except Exception as error:
            failed.append((name, f"{type(error).__name__}: {error}"[:200]))

    main = "F1 Score" if problem_type == "Classification" else "R2 Score"
    trained = [r for r in rows if r["Model"] != baseline_name]
    trained.sort(key=lambda r: (r[main], r.get("ROC-AUC") or 0), reverse=True)
    base = [r for r in rows if r["Model"] == baseline_name]

    warnings = []
    check = "Accuracy" if problem_type == "Classification" else "R2 Score"
    if trained and base and trained[0][check] <= base[0][check] + 0.02:
        warnings.append(f"The best model barely beats the baseline on {check}; do not rely on it.")
    if trained and trained[0][main] >= 0.999:
        warnings.append("A perfect score is suspicious; check for data leakage.")

    return {
        "target": target, "problem_type": problem_type,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "rows": trained + base, "best": trained[0]["Model"] if trained else "",
        "rule": "weighted F1 score" if problem_type == "Classification" else "R2 score",
        "failed": failed, "excluded": excluded, "warnings": warnings,
    }


def comparison_text(comparison):
    lines = [
        f"Target: {comparison['target']} ({comparison['problem_type']}), "
        f"trained on {comparison['train_rows']} rows, tested on {comparison['test_rows']} rows.",
        pd.DataFrame(comparison["rows"]).to_string(index=False),
        f"Best model by {comparison['rule']}: {comparison['best'] or 'none trained'}.",
    ]
    lines += [f"Failed: {name}: {reason}" for name, reason in comparison["failed"]]
    lines += [f"Excluded: {name} ({reason})" for name, reason in comparison["excluded"]]
    lines += [f"Warning: {note}" for note in comparison["warnings"]]
    return "\n".join(lines)
