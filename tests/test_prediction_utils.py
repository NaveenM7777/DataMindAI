"""
Tests for app/prediction_utils.py

Most important test: the row built from the user's form values must be
IDENTICAL to the row the model saw during training. If not, predictions
would be silently wrong.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from app.prediction_utils import (
    build_input_row,
    build_prediction_meta,
    compute_metrics,
    numeric_step,
    predict_single,
)


@pytest.fixture
def feature_df():

    return pd.DataFrame({
        "Area": [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200],
        "Rating": [3.5, 4.0, 4.5, 3.0, 5.0, 4.2, 3.8, 4.9],
        "City": ["Chennai", "Mumbai", "Delhi", "Chennai",
                 "Mumbai", "Delhi", "Chennai", "Mumbai"],
        "Parking": [True, False, True, True, False, False, True, False],
    })


@pytest.fixture
def encoded_X(feature_df):

    # Same encoding as app/ml.py
    return pd.get_dummies(feature_df, drop_first=True).astype(float)


@pytest.fixture
def meta(feature_df, encoded_X):

    return build_prediction_meta(
        feature_df=feature_df,
        categorical_cols=["City", "Parking"],
        x_columns=list(encoded_X.columns),
        target="Price",
        problem_type="Regression",
    )


def test_meta_numeric_and_categorical_split(meta):

    assert set(meta["numeric"]) == {"Area", "Rating"}
    assert set(meta["categorical"]) == {"City", "Parking"}
    assert meta["features"] == ["Area", "Rating", "City", "Parking"]


def test_meta_integer_detection(meta):

    assert meta["numeric"]["Area"]["is_int"] is True
    assert meta["numeric"]["Rating"]["is_int"] is False


def test_meta_ranges_and_options(meta):

    assert meta["numeric"]["Area"]["min"] == 800
    assert meta["numeric"]["Area"]["max"] == 2200
    assert meta["categorical"]["City"]["options"] == ["Chennai", "Delhi", "Mumbai"]
    assert meta["categorical"]["Parking"]["options"] == ["False", "True"]


def test_input_row_matches_training_row_for_every_sample(
    feature_df, encoded_X, meta
):
    """The key correctness test."""

    for i in range(len(feature_df)):

        user_values = feature_df.iloc[i].to_dict()

        row = build_input_row(meta, user_values)

        expected = encoded_X.iloc[[i]].reset_index(drop=True)

        pd.testing.assert_frame_equal(row, expected, check_dtype=False)


def test_baseline_category_sets_all_dummies_to_zero(meta):

    # "Chennai" is the first category, so drop_first removed its column.
    row = build_input_row(meta, {"City": "Chennai"})

    assert row["City_Delhi"].iloc[0] == 0.0
    assert row["City_Mumbai"].iloc[0] == 0.0


def test_missing_values_fall_back_to_defaults(meta):

    row = build_input_row(meta, {})

    assert row["Area"].iloc[0] == meta["numeric"]["Area"]["median"]


def test_row_columns_order_is_training_order(meta, encoded_X):

    row = build_input_row(meta, {})

    assert list(row.columns) == list(encoded_X.columns)


def test_predict_single_regression(feature_df, encoded_X, meta):

    y = pd.Series([40, 50, 60, 70, 80, 90, 100, 110], dtype=float)

    model = RandomForestRegressor(n_estimators=20, random_state=0)
    model.fit(encoded_X, y)

    result = predict_single(model, meta, feature_df.iloc[0].to_dict())

    assert isinstance(result["prediction"], float)
    assert result["probabilities"] is None


def test_predict_single_classification_returns_probabilities(
    feature_df, encoded_X
):

    meta = build_prediction_meta(
        feature_df, ["City", "Parking"], list(encoded_X.columns),
        "Segment", "Classification",
    )

    y = pd.Series(["low", "low", "mid", "mid", "high", "high", "low", "high"])

    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(encoded_X, y)

    result = predict_single(model, meta, feature_df.iloc[2].to_dict())

    assert result["prediction"] in {"low", "mid", "high"}
    assert set(result["probabilities"]) == {"low", "mid", "high"}
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_compute_metrics_classification():

    metrics = compute_metrics(
        "Classification", ["a", "b", "a", "b"], ["a", "b", "b", "b"]
    )

    assert metrics["Accuracy"] == pytest.approx(0.75)
    assert set(metrics) == {"Accuracy", "Precision", "Recall", "F1 Score"}


def test_compute_metrics_regression_perfect_score():

    metrics = compute_metrics("Regression", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    assert metrics["R2 Score"] == pytest.approx(1.0)
    assert metrics["RMSE"] == pytest.approx(0.0)
    assert metrics["MAE"] == pytest.approx(0.0)


def test_numeric_step_is_positive_and_sensible():

    assert numeric_step(0, 1000) == 10
    assert numeric_step(5, 5) == 0.01
    assert numeric_step(0.0, 1.0) == 0.01
