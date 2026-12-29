"""Tests for app/data_flow.py (works on a plain dict, no Streamlit needed)."""

import pandas as pd

from app.data_flow import (
    commit_preprocessing,
    df_fingerprint,
    final_df,
    fe_input_df,
    preprocessed_df,
    reset_preprocessing,
    start_preprocessing,
    sync_dataset,
)


def _raw():

    return pd.DataFrame({"a": [1, 2, None, 4], "b": ["x", "y", "x", "y"]})


def test_fingerprint_same_data_same_fingerprint_and_changes_with_values():

    assert df_fingerprint(_raw()) == df_fingerprint(_raw())

    changed = _raw()
    changed.loc[0, "a"] = 99

    assert df_fingerprint(changed) != df_fingerprint(_raw())


def test_new_dataset_clears_everything_derived():

    state = {}

    sync_dataset(state, _raw())

    state["pp_df"] = _raw()
    state["fe_df"] = _raw()
    state["ml_meta"] = {"x": 1}

    other = pd.DataFrame({"z": [1, 2, 3]})

    assert sync_dataset(state, other) is True
    assert "pp_df" not in state and "fe_df" not in state and "ml_meta" not in state


def test_same_dataset_keeps_derived_data():

    state = {}

    sync_dataset(state, _raw())

    state["pp_df"] = _raw()

    assert sync_dataset(state, _raw()) is False
    assert "pp_df" in state


def test_preprocessing_working_copy_persists_between_runs():

    state = {}
    raw = _raw()

    working = start_preprocessing(state, raw)
    working = working.dropna()
    commit_preprocessing(state, working)

    # next Streamlit rerun: the cleaned data must still be there
    again = start_preprocessing(state, raw)

    assert len(again) == 3
    assert len(raw) == 4  # the original is never modified


def test_final_df_is_raw_when_nothing_was_done():

    raw = _raw()

    assert final_df({}, raw) is raw


def test_ml_gets_preprocessed_data_then_engineered_data():

    state = {}
    raw = _raw()

    # Preprocessing: fill missing values
    working = start_preprocessing(state, raw)
    working["a"] = working["a"].fillna(0)
    commit_preprocessing(state, working)

    assert final_df(state, raw)["a"].isnull().sum() == 0

    # Feature engineering starts from the preprocessed data and adds a column
    start = fe_input_df(state, raw)
    engineered = start.copy()
    engineered["a_double"] = engineered["a"] * 2
    state["fe_df"] = engineered

    assert "a_double" in final_df(state, raw).columns


def test_changing_preprocessing_after_fe_restarts_fe():

    state = {}
    raw = _raw()

    start_preprocessing(state, raw)
    fe_input_df(state, raw)
    state["fe_df"] = raw.assign(extra=1)

    assert "extra" in final_df(state, raw).columns

    working = state["pp_df"].dropna()
    commit_preprocessing(state, working)   # preprocessing changed

    fe_input_df(state, raw)                # Feature Engineering page opens again

    assert "fe_df" not in state            # old engineered copy was dropped
    assert "extra" not in final_df(state, raw).columns


def test_reset_preprocessing_returns_to_raw():

    state = {}
    raw = _raw()

    start_preprocessing(state, raw)
    commit_preprocessing(state, state["pp_df"].dropna())
    reset_preprocessing(state)

    assert preprocessed_df(state, raw) is raw
