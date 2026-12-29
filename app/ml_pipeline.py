"""
Data preparation for model training (no Streamlit code in this file).

This is the logic that used to live inside app/ml.py. It is now shared by:
  * the Streamlit "Machine Learning" page, and
  * the FastAPI backend (backend/routers/ml.py),
so both always prepare data in exactly the same way.
"""

import pandas as pd


def detect_problem_type(y):
    """Guess Classification or Regression from the target column."""

    if y.dtype == "object" or str(y.dtype) == "category" or y.dtype == "bool":

        return "Classification"

    if pd.api.types.is_numeric_dtype(y):

        is_whole_numbers = (y.dropna() % 1 == 0).all()

        if is_whole_numbers and y.nunique() <= 10:

            return "Classification"

        return "Regression"

    return "Classification"


def prepare_features(df, features):
    """
    Turn the chosen feature columns into a model-ready numeric table.

    Steps: drop datetime columns -> fill missing values (median / mode)
           -> one-hot encode categories -> clean infinite values.

    Returns a dict:
        feature_df            original feature columns (after the steps above,
                              before one-hot encoding)
        X                     final numeric training table
        numeric_cols          numeric feature columns
        categorical_cols      columns that were one-hot encoded
        dropped_datetime_cols datetime columns that were removed
        missing_filled        how many missing values were filled
    """

    feature_df = df[features].copy()

    datetime_cols = feature_df.select_dtypes(
        include=["datetime", "datetimetz", "datetime64", "datetime64[ns]"]
    ).columns.tolist()

    if datetime_cols:

        feature_df = feature_df.drop(columns=datetime_cols)

    numeric_cols = feature_df.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()

    categorical_cols = feature_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing_filled = int(feature_df.isnull().sum().sum())

    if missing_filled > 0:

        for col in numeric_cols:

            if feature_df[col].isnull().sum() > 0:

                feature_df[col] = feature_df[col].fillna(feature_df[col].median())

        for col in categorical_cols:

            if feature_df[col].isnull().sum() > 0:

                mode_series = feature_df[col].mode()

                fill_value = mode_series[0] if len(mode_series) > 0 else "Unknown"

                feature_df[col] = feature_df[col].fillna(fill_value)

    X = pd.get_dummies(feature_df, drop_first=True).astype(float)

    X = X.replace([float("inf"), float("-inf")], pd.NA)

    if X.isnull().sum().sum() > 0:

        X = X.fillna(X.median(numeric_only=True))

    return {
        "feature_df": feature_df,
        "X": X,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "dropped_datetime_cols": datetime_cols,
        "missing_filled": missing_filled,
    }


def prepare_target(X, y, problem_type):
    """
    Make the target match the problem type.

    Regression     -> numbers (rows whose target is not a number are dropped)
    Classification -> text labels

    Returns (X, y, dropped_rows)
    """

    if problem_type == "Regression":

        y = pd.to_numeric(y, errors="coerce")

        dropped_rows = int(y.isnull().sum())

        if dropped_rows > 0:

            valid_index = y.dropna().index

            X = X.loc[valid_index]
            y = y.loc[valid_index]

        return X, y, dropped_rows

    return X, y.astype(str), 0
