"""Tests for app/ml_pipeline.py (the data preparation shared by app and API)."""

import numpy as np
import pandas as pd

from app.ml_pipeline import detect_problem_type, prepare_features, prepare_target


def test_detect_problem_type():

    assert detect_problem_type(pd.Series(["a", "b", "a"])) == "Classification"
    assert detect_problem_type(pd.Series([0, 1, 1, 0, 1])) == "Classification"
    assert detect_problem_type(pd.Series(np.linspace(0, 100, 50))) == "Regression"
    assert detect_problem_type(pd.Series([True, False, True])) == "Classification"


def test_prepare_features_fills_missing_encodes_and_drops_datetime():

    df = pd.DataFrame({
        "num": [1.0, None, 3.0, 4.0],
        "cat": ["a", "b", None, "a"],
        "when": pd.to_datetime(["2024-01-01"] * 4),
    })

    out = prepare_features(df, ["num", "cat", "when"])

    assert out["dropped_datetime_cols"] == ["when"]
    assert out["missing_filled"] == 2
    assert out["X"].isnull().sum().sum() == 0
    assert "cat_b" in out["X"].columns          # drop_first removed cat_a
    assert out["categorical_cols"] == ["cat"]
    assert (out["X"].dtypes == float).all()


def test_prepare_target_regression_drops_non_numeric_rows():

    X = pd.DataFrame({"f": [1, 2, 3]})
    y = pd.Series(["1.5", "oops", "3"])

    X2, y2, dropped = prepare_target(X, y, "Regression")

    assert dropped == 1
    assert list(y2) == [1.5, 3.0]
    assert len(X2) == 2


def test_prepare_target_classification_makes_text_labels():

    X = pd.DataFrame({"f": [1, 2]})

    _, y, dropped = prepare_target(X, pd.Series([0, 1]), "Classification")

    assert list(y) == ["0", "1"] and dropped == 0
