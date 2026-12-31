"""
Data flow between the pages (no Streamlit code here, so it is easy to test).

    Upload  ->  Preprocessing  ->  Feature Engineering  ->  Machine Learning
    (raw)         (pp_df)             (fe_df)                (uses the latest)

Why this file exists
--------------------
Before, every page received the ORIGINAL upload, so cleaning done on the
Preprocessing page and columns made on the Feature Engineering page were
thrown away before training. Now each page keeps a working copy in
session_state and the next page starts from it.

`state` is st.session_state (or a plain dict in tests).
"""

import pandas as pd

# Everything that depends on the uploaded dataset.
# When a different dataset is uploaded, all of this is cleared.
DERIVED_KEYS = (
    "pp_df", "pp_fp", "pp_version", "pp_undo", "pp_message",
    "fe_df", "fe_source_shape", "fe_history", "fe_pp_version",
    "ml_result_df", "ml_best_model_name", "ml_trained_model", "ml_prediction",
    "ml_X_test", "ml_X_train", "ml_y_test", "ml_y_train", "ml_problem_type",
    "ml_meta", "pred_result", "tuning_results", "ml_leakage", "ml_importance",
    "agent_history", "agent_thread_id", "agent_checkpointer",
    "agent_pending", "agent_rate_limiter",
    "team_checkpointer", "team_thread_id", "team_result", "team_rate_limiter", "model_download",
)


def df_fingerprint(df):
    """A cheap identity for a DataFrame: shape + columns + a hash of its values."""

    values_hash = int(pd.util.hash_pandas_object(df, index=True).sum())

    return (df.shape, tuple(map(str, df.columns)), values_hash)


def sync_dataset(state, raw_df):
    """
    Call on every run. If a new dataset was uploaded, clear everything that
    was derived from the old one. Returns True if the dataset changed.
    """

    fp = df_fingerprint(raw_df)

    if state.get("raw_fp") == fp:

        return False

    for key in DERIVED_KEYS:

        state.pop(key, None)

    state["raw_fp"] = fp

    return True


def start_preprocessing(state, raw_df):
    """
    Returns the Preprocessing working copy. It is created once and then kept,
    so every button click on the page builds on the previous one.
    """

    if state.get("pp_df") is None:

        state["pp_df"] = raw_df.copy()
        state["pp_fp"] = df_fingerprint(state["pp_df"])
        state["pp_version"] = 0

    return state["pp_df"]


def reset_preprocessing(state):

    for key in ("pp_df", "pp_fp", "pp_version"):

        state.pop(key, None)


def commit_preprocessing(state, pp_df):
    """
    Save the Preprocessing result. If the data changed, bump pp_version so
    Feature Engineering knows it must restart from the new data.
    """

    fp = df_fingerprint(pp_df)

    if state.get("pp_fp") != fp:

        state["pp_version"] = state.get("pp_version", 0) + 1
        state["pp_fp"] = fp

    state["pp_df"] = pp_df


def preprocessed_df(state, raw_df):
    """Data after Preprocessing (or the raw data if nothing was done)."""

    pp_df = state.get("pp_df")

    return pp_df if pp_df is not None else raw_df


def fe_input_df(state, raw_df):
    """
    The data Feature Engineering should start from.
    If Preprocessing changed since Feature Engineering last ran, the old
    engineered copy is dropped so it restarts from the new data.
    """

    version = state.get("pp_version", 0)

    if state.get("fe_pp_version") != version:

        for key in ("fe_df", "fe_source_shape", "fe_history"):

            state.pop(key, None)

        state["fe_pp_version"] = version

    return preprocessed_df(state, raw_df)


def final_df(state, raw_df):
    """The data Machine Learning / Prediction / AI Agent should use."""

    fe_df = state.get("fe_df")

    if fe_df is not None and state.get("fe_pp_version") == state.get("pp_version", 0):

        return fe_df

    return preprocessed_df(state, raw_df)
