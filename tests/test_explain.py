"""Tests for app/explain.py and compute_baseline"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from app.explain import feature_importance
from app.prediction_utils import build_prediction_meta, compute_baseline


def _data(n=400):

    rng = np.random.default_rng(0)

    df = pd.DataFrame({
        "signal": rng.normal(size=n),
        "noise": rng.normal(size=n),
        "city": rng.choice(["A", "B", "C"], n),
    })

    return df


def test_importance_ranks_real_signal_first_for_regression():

    df = _data()
    y = pd.Series(df["signal"] * 5 + np.where(df["city"] == "A", 3, 0))

    X = pd.get_dummies(df, drop_first=True).astype(float)
    meta = build_prediction_meta(df, ["city"], list(X.columns), "y", "Regression")

    model = RandomForestRegressor(n_estimators=40, random_state=0).fit(X, y)

    table = feature_importance(model, X, y, meta)

    assert table.iloc[0]["Feature"] == "signal"
    assert set(table["Feature"]) == {"signal", "noise", "city"}
    assert table["Share"].sum() == pytest.approx(100.0)
    assert table.set_index("Feature").loc["noise", "Importance"] < 0.05


def test_importance_groups_one_hot_columns_under_the_original_feature():

    df = _data()
    y = pd.Series(np.where(df["city"] == "B", "yes", "no"))

    X = pd.get_dummies(df, drop_first=True).astype(float)
    meta = build_prediction_meta(df, ["city"], list(X.columns), "y", "Classification")

    model = RandomForestClassifier(n_estimators=40, random_state=0).fit(X, y)

    table = feature_importance(model, X, y, meta)

    assert table.iloc[0]["Feature"] == "city"      # not "city_B" / "city_C"
    assert "city_B" not in set(table["Feature"])


def test_baseline_classification_is_majority_class_accuracy():

    base = compute_baseline(
        "Classification", ["a"] * 7 + ["b"] * 3, ["a", "a", "b", "a"]
    )

    assert base["majority"] == "a"
    assert base["value"] == pytest.approx(0.75)


def test_baseline_regression_mean_predictor_has_r2_near_zero_or_below():

    base = compute_baseline("Regression", [1.0, 2.0, 3.0], [1.0, 3.0, 5.0])

    assert base["value"] <= 0.0


def test_weak_model_warning_for_classification_and_regression():

    from app.prediction_utils import weak_model_warning

    assert "barely better" in weak_model_warning("Classification", 0.74, 0.708)
    assert weak_model_warning("Classification", 0.90, 0.70) is None
    assert "explain almost none" in weak_model_warning("Regression", 0.0019, 0.0)
    assert weak_model_warning("Regression", 0.62, 0.0) is None
