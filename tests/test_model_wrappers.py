"""Tests for the XGBoost text-label fix."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

from app.model_trainer import get_models, train_all_models
from app.model_wrappers import LabelEncodedClassifier


def _data():

    rng = np.random.default_rng(0)

    X = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    y = pd.Series(np.where(X["a"] + X["b"] > 0, "Male", "Female"))

    return X, y


def test_plain_xgboost_fails_on_text_labels_which_is_why_the_wrapper_exists():

    X, y = _data()

    with pytest.raises(ValueError):
        XGBClassifier(verbosity=0).fit(X, y)


def test_wrapper_trains_on_text_labels_and_returns_text_labels():

    X, y = _data()

    model = LabelEncodedClassifier(XGBClassifier(verbosity=0, n_estimators=20)).fit(X, y)

    predictions = model.predict(X)

    assert set(predictions) <= {"Male", "Female"}
    assert (predictions == y.to_numpy()).mean() > 0.9
    assert list(model.classes_) == ["Female", "Male"]
    assert model.predict_proba(X).shape == (200, 2)
    assert len(model.feature_importances_) == 3


def test_wrapper_can_be_cloned_and_tuned_with_prefixed_params():

    X, y = _data()

    search = GridSearchCV(
        LabelEncodedClassifier(XGBClassifier(verbosity=0)),
        {"estimator__n_estimators": [5, 10]},
        cv=2,
    ).fit(X, y)

    assert search.best_params_["estimator__n_estimators"] in (5, 10)
    assert isinstance(clone(search.best_estimator_), LabelEncodedClassifier)


def test_full_automl_includes_xgboost_for_classification():

    assert isinstance(
        get_models("Classification", "Full AutoML")["XGBoost"], LabelEncodedClassifier
    )


def test_failed_models_are_reported_not_hidden():

    X, y = _data()

    class Broken:
        def fit(self, *a, **k):
            raise RuntimeError("boom")

    import app.model_trainer as trainer

    original = trainer.get_models

    trainer.get_models = lambda *a, **k: {
        "Broken": Broken(),
        "Logistic Regression": original("Classification", "Quick Train")["Logistic Regression"],
    }

    try:

        result_df, *_ = train_all_models(X[:150], X[150:], y[:150], y[150:], "Classification", "Quick Train")

    finally:

        trainer.get_models = original

    assert result_df.attrs["failed_models"] == [("Broken", "boom")]
