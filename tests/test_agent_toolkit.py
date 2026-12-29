"""Tests for the agent's tools (app/agent_toolkit.py). No LLM involved."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from app.agent_toolkit import build_tools
from app.prediction_utils import build_prediction_meta


@pytest.fixture
def df():

    rng = np.random.default_rng(0)

    n = 300

    return pd.DataFrame({
        "Customer ID": np.arange(1, n + 1),
        "Age": rng.integers(18, 70, n),
        "Income": rng.normal(50000, 9000, n).round(0),
        "City": rng.choice(["Chennai", "Delhi", "Mumbai"], n),
        "Gender": ["Female"] * 100 + ["Male"] * 200,   # sorted: the ID leaks it
    })


def _tool(tools, name):

    return next(t for t in tools if t.name == name)


def _run(tools, name, **args):

    return _tool(tools, name).invoke(args)


def test_every_tool_has_a_description_the_model_can_read(df):

    for tool in build_tools(df):

        assert len(tool.description) > 30, tool.name


def test_search_pdf_tool_exists_only_when_a_pdf_search_is_given(df):

    assert "search_pdf" not in [t.name for t in build_tools(df)]

    tools = build_tools(df, rag_search=lambda q: f"found: {q}")

    assert _run(tools, "search_pdf", question="refund policy") == "found: refund policy"


def test_dataset_overview(df):

    text = _run(build_tools(df), "dataset_overview")

    assert "Rows: 300, Columns: 5" in text
    assert "Customer ID" in text and "ID-like columns" in text


def test_column_details_numeric_categorical_and_unknown(df):

    tools = build_tools(df)

    assert "mean" in _run(tools, "column_details", column="Age")
    assert "Most common" in _run(tools, "column_details", column="City")

    missing = _run(tools, "column_details", column="Salary")

    assert "not found" in missing and "Available columns" in missing


def test_top_correlations_limits_and_orders(df):

    df["Age2"] = df["Age"] * 2

    text = _run(build_tools(df), "top_correlations", n=1)

    assert text.count("\n") == 0
    assert "Age & Age2" in text


def test_check_target_leakage_finds_the_id(df):

    text = _run(build_tools(df), "check_target_leakage", target="Gender")

    assert "Customer ID" in text


def test_check_target_leakage_unknown_target(df):

    assert "not found" in _run(build_tools(df), "check_target_leakage", target="x")


def test_train_models_excludes_ids_and_reports_baseline(df):

    text = _run(build_tools(df), "train_models", target="Gender")

    assert "Classification" in text
    assert "Excluded ID-like columns: Customer ID" in text
    assert "Baseline" in text
    assert "barely better than always guessing" in text      # no real signal without the ID


def test_train_models_unknown_target(df):

    assert "not found" in _run(build_tools(df), "train_models", target="nope")


def _trained_session(df):

    X = pd.get_dummies(df[["Age", "City"]], drop_first=True).astype(float)

    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, df["Gender"])

    meta = build_prediction_meta(df[["Age", "City"]], ["City"], list(X.columns), "Gender", "Classification")

    return {"ml_trained_model": model, "ml_meta": meta}


def test_predict_without_trained_model_explains_what_to_do(df):

    assert "No trained model" in _run(build_tools(df, {}), "predict_with_trained_model", values={})


def test_predict_with_trained_model(df):

    tools = build_tools(df, _trained_session(df))

    text = _run(tools, "predict_with_trained_model", values={"Age": 40, "City": "Delhi"})

    assert text.startswith("Predicted Gender:")
    assert "Probabilities" in text


def test_predict_reports_bad_values_instead_of_crashing(df):

    tools = build_tools(df, _trained_session(df))

    assert "must be one of" in _run(tools, "predict_with_trained_model", values={"City": "Paris"})
    assert "Unknown feature" in _run(tools, "predict_with_trained_model", values={"height": 1})
