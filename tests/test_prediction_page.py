"""
Runs the real Prediction page headlessly with Streamlit's AppTest.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from streamlit.testing.v1 import AppTest

from app.prediction_utils import build_prediction_meta


def _page():

    from app.prediction import show_prediction

    show_prediction()


def _seed(at, problem_type):

    feature_df = pd.DataFrame({
        "Area": [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200],
        "Rating": [3.5, 4.0, 4.5, 3.0, 5.0, 4.2, 3.8, 4.9],
        "City": ["Chennai", "Mumbai", "Delhi", "Chennai",
                 "Mumbai", "Delhi", "Chennai", "Mumbai"],
    })

    X = pd.get_dummies(feature_df, drop_first=True).astype(float)

    if problem_type == "Regression":

        y = pd.Series([40, 50, 60, 70, 80, 90, 100, 110], dtype=float)
        model = RandomForestRegressor(n_estimators=10, random_state=0)

    else:

        y = pd.Series(["low", "low", "mid", "mid", "high", "high", "low", "high"])
        model = RandomForestClassifier(n_estimators=10, random_state=0)

    model.fit(X, y)

    at.session_state["ml_trained_model"] = model
    at.session_state["ml_best_model_name"] = "Random Forest"
    at.session_state["ml_y_test"] = y
    at.session_state["ml_prediction"] = model.predict(X)
    at.session_state["ml_X_test"] = X
    at.session_state["ml_y_train"] = y
    at.session_state["ml_meta"] = build_prediction_meta(
        feature_df, ["City"], list(X.columns), "Price", problem_type
    )


def test_page_shows_hint_when_no_model_trained():

    at = AppTest.from_function(_page, default_timeout=30).run()

    assert not at.exception
    assert any("Train a model first" in i.value for i in at.info)


def test_regression_page_renders_and_predicts():

    at = AppTest.from_function(_page, default_timeout=30)

    _seed(at, "Regression")

    at.run()

    assert not at.exception

    at.button[0].click().run()

    assert not at.exception
    assert "pred_result" in at.session_state
    assert isinstance(at.session_state["pred_result"]["result"]["prediction"], float)


def test_classification_page_renders_and_predicts():

    at = AppTest.from_function(_page, default_timeout=30)

    _seed(at, "Classification")

    at.run()

    assert not at.exception

    at.button[0].click().run()

    assert not at.exception

    result = at.session_state["pred_result"]["result"]

    assert result["prediction"] in {"low", "mid", "high"}
    assert result["probabilities"] is not None


def test_page_shows_baseline_and_can_compute_feature_importance():

    at = AppTest.from_function(_page, default_timeout=60)

    _seed(at, "Classification")

    at.run()

    assert not at.exception
    assert any("Baseline" in c.value for c in at.caption)

    [b for b in at.button if b.label == "Calculate feature importance"][0].click().run()

    assert not at.exception

    table = at.session_state["ml_importance"]["table"]

    assert set(table["Feature"]) == {"Area", "Rating", "City"}
