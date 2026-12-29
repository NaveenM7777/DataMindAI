"""
Tests for app/model_trainer.py using small synthetic data
(no Streamlit, no files, no API key needed).
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from app.model_trainer import get_models, train_all_models


def _classification_data():

    rng = np.random.default_rng(0)

    X = pd.DataFrame(rng.normal(size=(160, 4)), columns=list("abcd"))
    y = pd.Series(np.where(X["a"] + X["b"] > 0, "yes", "no"))

    return train_test_split(X, y, test_size=0.25, random_state=0)


def _regression_data():

    rng = np.random.default_rng(1)

    X = pd.DataFrame(rng.normal(size=(160, 4)), columns=list("abcd"))
    y = pd.Series(3 * X["a"] - 2 * X["b"] + rng.normal(scale=0.1, size=160))

    return train_test_split(X, y, test_size=0.25, random_state=1)


def test_get_models_returns_models_for_both_problem_types():

    assert len(get_models("Classification", "Quick Train")) > 0
    assert len(get_models("Regression", "Quick Train")) > 0


def test_classification_training_returns_best_model():

    X_train, X_test, y_train, y_test = _classification_data()

    result_df, best_name, best_model, prediction = train_all_models(
        X_train, X_test, y_train, y_test, "Classification", "Quick Train"
    )

    assert "Accuracy" in result_df.columns
    assert best_name in result_df["Model"].values
    assert len(prediction) == len(y_test)
    assert result_df["Accuracy"].max() > 0.8


def test_regression_training_returns_best_model():

    X_train, X_test, y_train, y_test = _regression_data()

    result_df, best_name, best_model, prediction = train_all_models(
        X_train, X_test, y_train, y_test, "Regression", "Quick Train"
    )

    assert {"R2 Score", "MAE", "RMSE"} <= set(result_df.columns)
    assert len(prediction) == len(y_test)
    assert result_df["R2 Score"].max() > 0.8
