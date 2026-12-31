"""
Prediction helpers (no Streamlit code in this file, so it is easy to test).

Why this file exists
--------------------
The Machine Learning page trains models on ONE-HOT ENCODED data
(pd.get_dummies). A user typing values on the Prediction page enters the
ORIGINAL columns (e.g. City = "Chennai"). Before the model can predict, the
input has to be converted into exactly the same columns the model was trained
on. If this conversion is even slightly different, predictions are silently
wrong. So the conversion logic lives here and is covered by tests.
"""

import math

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


# ----------------------------------------------------------------------
# 1. Metadata saved at training time
# ----------------------------------------------------------------------

def build_prediction_meta(
    feature_df,
    categorical_cols,
    x_columns,
    target,
    problem_type,
):
    """
    Collect everything the Prediction page needs to build an input form and
    to encode the user's values like the training data.

    feature_df       : original feature columns used for training
                       (after dropping datetime columns and filling NaN)
    categorical_cols : columns that were one-hot encoded
    x_columns        : final training columns (X.columns) after get_dummies
    """

    categorical_cols = [c for c in categorical_cols if c in feature_df.columns]

    numeric = {}
    categorical = {}

    for col in feature_df.columns:

        series = feature_df[col]

        if col in categorical_cols:

            as_text = series.astype(str)

            options = sorted(as_text.unique().tolist())

            mode = as_text.mode()

            categorical[col] = {
                "options": options,
                "default": str(mode.iloc[0]) if len(mode) > 0 else options[0],
            }

        elif pd.api.types.is_numeric_dtype(series):

            clean = pd.to_numeric(series, errors="coerce").dropna()

            if clean.empty:

                continue

            is_int = bool(
                pd.api.types.is_integer_dtype(series)
                or (clean % 1 == 0).all()
            )

            numeric[col] = {
                "min": float(clean.min()),
                "max": float(clean.max()),
                "median": float(clean.median()),
                "is_int": is_int,
            }

    features = [c for c in feature_df.columns if c in numeric or c in categorical]

    return {
        "features": features,
        "numeric": numeric,
        "categorical": categorical,
        "x_columns": list(x_columns),
        "target": target,
        "problem_type": problem_type,
    }


# ----------------------------------------------------------------------
# 2. Turn the user's form values into one model-ready row
# ----------------------------------------------------------------------

def build_input_row(meta, user_values):
    """
    Build a 1-row DataFrame with exactly the columns the model was trained on.

    Numeric column      -> value copied into the same column.
    Categorical column  -> the matching dummy column (e.g. City_Chennai) = 1.
                           If the chosen category was the dropped baseline
                           (drop_first=True), all its dummy columns stay 0,
                           which is exactly how it looked during training.
    """

    row = dict.fromkeys(meta["x_columns"], 0.0)

    for col, spec in meta["numeric"].items():

        value = user_values.get(col, spec["median"])

        row[col] = float(value)

    for col, spec in meta["categorical"].items():

        value = str(user_values.get(col, spec["default"]))

        dummy_name = f"{col}_{value}"

        if dummy_name in row:

            row[dummy_name] = 1.0

        elif col in row:

            # True/False columns are NOT one-hot encoded by pd.get_dummies;
            # they stay as one column that becomes 1.0 / 0.0.
            row[col] = 1.0 if value.lower() in ("true", "1", "1.0") else 0.0

    frame = pd.DataFrame([row], columns=meta["x_columns"])

    scaling = meta.get("scaler")

    if scaling:

        columns = scaling["columns"]
        frame[columns] = scaling["scaler"].transform(frame[columns])

    return frame


def validate_values(meta, values):
    """
    Check the values a client sent and return (clean_values, warnings).
    Raises ValueError with a clear message when something is wrong.
    """

    known = set(meta["features"])

    unknown = [k for k in values if k not in known]

    if unknown:

        raise ValueError(
            f"Unknown feature(s): {unknown}. Valid features: {meta['features']}"
        )

    clean = {}
    warnings_list = []

    for name, value in values.items():

        if name in meta["numeric"]:

            try:

                number = float(value)

            except (TypeError, ValueError):

                raise ValueError(f"'{name}' must be a number, got {value!r}.")

            spec = meta["numeric"][name]

            if number < spec["min"] or number > spec["max"]:

                warnings_list.append(
                    f"'{name}'={number:g} is outside the training range "
                    f"[{spec['min']:g}, {spec['max']:g}]; the prediction may be unreliable."
                )

            clean[name] = number

        else:

            options = meta["categorical"][name]["options"]

            if str(value) not in options:

                raise ValueError(f"'{name}' must be one of {options}, got {value!r}.")

            clean[name] = str(value)

    missing = [f for f in meta["features"] if f not in clean]

    if missing:

        warnings_list.append(f"Not provided, typical values used for: {missing}")

    return clean, warnings_list


# ----------------------------------------------------------------------
# 3. Predict
# ----------------------------------------------------------------------

def predict_single(model, meta, user_values):
    """
    Returns {"prediction": value, "probabilities": {class: prob} or None}
    """

    row = build_input_row(meta, user_values)

    raw_prediction = model.predict(row)[0]

    probabilities = None

    if meta["problem_type"] == "Classification":

        prediction = str(raw_prediction)

        if hasattr(model, "predict_proba"):

            try:

                proba = model.predict_proba(row)[0]

                probabilities = {
                    str(cls): float(p)
                    for cls, p in zip(model.classes_, proba)
                }

            except Exception:

                probabilities = None

    else:

        prediction = float(raw_prediction)

    return {"prediction": prediction, "probabilities": probabilities}


# ----------------------------------------------------------------------
# 4. Scores shown on the Prediction page
# ----------------------------------------------------------------------

def compute_metrics(problem_type, y_true, y_pred):
    """Test-set scores for the best model."""

    if problem_type == "Classification":

        return {
            "Accuracy": float(accuracy_score(y_true, y_pred)),
            "Precision": float(
                precision_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "Recall": float(
                recall_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
            "F1 Score": float(
                f1_score(y_true, y_pred, average="weighted", zero_division=0)
            ),
        }

    mse = mean_squared_error(y_true, y_pred)

    return {
        "R2 Score": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
    }


def weak_model_warning(problem_type, score, baseline_value):
    """
    A warning when the model is no better than a know-nothing guess.
      Classification: less than 5 points above the baseline accuracy
      Regression:     R2 below 0.1 (the features explain almost none of the variation)
    """

    if problem_type == "Classification":

        if score - baseline_value < 0.05:

            return (
                "This model is barely better than always guessing the most "
                "common class, so treat its predictions with caution."
            )

        return None

    if score < 0.1:

        return (
            f"R2 is {score:.2f}: the features explain almost none of the variation "
            "in the target (0 means no better than predicting the average). "
            "These predictions are not reliable; try a different target or more features."
        )

    return None


def compute_baseline(problem_type, y_train, y_test):
    """
    What a "know-nothing" model scores on the same test data:
      Classification -> always predict the most common class
      Regression     -> always predict the training average
    A real model is only useful if it clearly beats this.
    """

    if problem_type == "Classification":

        majority = pd.Series(np.asarray(y_train)).astype(str).value_counts().index[0]

        accuracy = float(np.mean(np.asarray(y_test).astype(str) == majority))

        return {"label": "Baseline accuracy", "value": accuracy, "majority": majority}

    mean_prediction = float(np.mean(np.asarray(y_train, dtype=float)))

    r2 = float(r2_score(y_test, np.full(len(y_test), mean_prediction)))

    return {"label": "Baseline R2", "value": r2, "majority": None}


# ----------------------------------------------------------------------
# 5. Small UI helper
# ----------------------------------------------------------------------

def numeric_step(min_value, max_value):
    """A sensible step size for a float input box."""

    spread = max_value - min_value

    if not np.isfinite(spread) or spread <= 0:

        return 0.01

    return float(10 ** math.floor(math.log10(spread / 100)))
