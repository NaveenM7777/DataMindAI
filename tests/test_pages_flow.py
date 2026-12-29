"""
Runs the real Streamlit pages headlessly (AppTest) to prove the data flow:

    Preprocessing keeps its changes  ->  Feature Engineering starts from them
    ->  Machine Learning trains on the latest data.
"""

import pandas as pd
from streamlit.testing.v1 import AppTest


def _preprocessing_page():

    import numpy as np
    import pandas as pd
    import streamlit as st

    from app.preprocessing import show_preprocessing

    rng = np.random.default_rng(0)

    df = pd.DataFrame({
        "age": rng.integers(18, 70, 60).astype(float),
        "income": rng.normal(50000, 9000, 60),
        "city": rng.choice(["A", "B", "C"], 60),
    })
    df.loc[[1, 5, 9], "income"] = None

    show_preprocessing(df)


def _ml_page():

    import numpy as np
    import pandas as pd

    from app.ml import show_ml

    rng = np.random.default_rng(0)

    df = pd.DataFrame({
        "age": rng.integers(18, 70, 120),
        "income": rng.normal(50000, 9000, 120).round(0),
        "city": rng.choice(["A", "B", "C"], 120),
    })
    df["approved"] = np.where(df["income"] + df["age"] * 300 > 62000, "yes", "no")

    show_ml(df)


def _fill_missing_with_median(at):

    strategy = [s for s in at.selectbox if s.label == "Missing Value Strategy"][0]
    strategy.select("Fill Numeric with Median").run()

    [b for b in at.button if b.label == "Apply Missing Value Handling"][0].click().run()


def test_preprocessing_changes_persist_across_reruns():

    at = AppTest.from_function(_preprocessing_page, default_timeout=60).run()

    assert not at.exception

    _fill_missing_with_median(at)

    assert not at.exception
    assert at.session_state["pp_df"].isnull().sum().sum() == 0

    # any later interaction re-runs the page: the cleaning must NOT be lost
    at.run()

    assert not at.exception
    assert at.session_state["pp_df"].isnull().sum().sum() == 0
    assert at.session_state["pp_version"] == 1


def test_reset_preprocessing_restores_original_data():

    at = AppTest.from_function(_preprocessing_page, default_timeout=60).run()

    _fill_missing_with_median(at)

    [b for b in at.button if b.label == "Reset all preprocessing"][0].click().run()

    assert not at.exception
    assert at.session_state["pp_df"].isnull().sum().sum() == 3


def test_ml_page_trains_and_saves_everything_the_prediction_page_needs():

    at = AppTest.from_function(_ml_page, default_timeout=120).run()

    assert not at.exception

    # pick the target column
    at.selectbox[0].select("approved").run()

    assert not at.exception

    [b for b in at.button if b.label == "Train Models"][0].click().run()

    assert not at.exception

    state = at.session_state

    assert state["ml_problem_type"] == "Classification"
    assert state["ml_meta"]["target"] == "approved"
    assert set(state["ml_meta"]["features"]) == {"age", "income", "city"}
    assert state["ml_result_df"]["Accuracy"].max() > 0.7


def _ml_page_with_id_column():

    import numpy as np
    import pandas as pd

    from app.ml import show_ml

    rng = np.random.default_rng(0)

    n = 240

    df = pd.DataFrame({
        "Customer ID": np.arange(1, n + 1),
        "age": rng.integers(18, 70, n),
        "city": rng.choice(["A", "B", "C"], n),
        "Gender": ["Female"] * 90 + ["Male"] * 150,   # sorted -> the ID leaks the answer
    })

    show_ml(df)


def test_ml_page_leaves_id_column_out_by_default():

    at = AppTest.from_function(_ml_page_with_id_column, default_timeout=120).run()

    assert not at.exception

    at.selectbox[0].select("Gender").run()

    features = at.multiselect[0].value

    assert "Customer ID" not in features
    assert set(features) == {"age", "city"}
    assert any("row identifiers" in i.value for i in at.info)


def test_ml_page_flags_a_leaking_column_when_the_user_adds_it_back():

    at = AppTest.from_function(_ml_page_with_id_column, default_timeout=120).run()

    at.selectbox[0].select("Gender").run()

    at.multiselect[0].set_value(["Customer ID", "age", "city"]).run()

    [b for b in at.button if b.label == "Train Models"][0].click().run()

    assert not at.exception

    leaks = at.session_state["ml_leakage"]

    assert [leak["feature"] for leak in leaks] == ["Customer ID"]
    assert any("Customer ID" in e.value for e in at.error)
