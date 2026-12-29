"""Saving/loading models and the SQLite agent memory."""

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from sklearn.ensemble import RandomForestClassifier
from streamlit.testing.v1 import AppTest

from app.agent_graph import build_agent, run_agent
from app.agent_memory import history_from_state, load_thread_history, make_checkpointer
from app.agent_toolkit import build_tools
from app.model_store import (
    apply_to_session,
    list_models,
    load_model,
    payload_from_session,
    safe_name,
    save_model,
)
from app.prediction_utils import build_prediction_meta
from tests.fake_llm import ScriptedChatModel, tool_call


def _session():

    feature_df = pd.DataFrame({
        "Area": [800, 1000, 1200, 1400, 1600, 1800, 2000, 2200],
        "City": ["A", "B", "C", "A", "B", "C", "A", "B"],
    })

    X = pd.get_dummies(feature_df, drop_first=True).astype(float)
    y = pd.Series(["lo", "lo", "mid", "mid", "hi", "hi", "lo", "hi"])

    model = RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)

    return {
        "ml_trained_model": model,
        "ml_meta": build_prediction_meta(feature_df, ["City"], list(X.columns), "Level", "Classification"),
        "ml_best_model_name": "Random Forest",
        "ml_problem_type": "Classification",
        "ml_X_test": X, "ml_y_test": y, "ml_y_train": y, "ml_prediction": model.predict(X),
    }


# ----------------------------- model store -------------------------------

def test_save_and_load_round_trip(tmp_path):

    session = _session()

    save_model(payload_from_session(session), "level_rf", tmp_path)

    payload, warning = load_model("level_rf", tmp_path)

    assert warning is None
    assert payload["meta"]["target"] == "Level"
    assert list(payload["model"].predict(session["ml_X_test"])) == list(session["ml_prediction"])

    fresh = {"pred_result": "old", "ml_importance": "old"}

    apply_to_session(payload, fresh)

    assert set(session) <= set(fresh) and "pred_result" not in fresh


def test_names_cannot_escape_the_folder(tmp_path):

    for bad in ["../evil", "a/b", "..", "x" * 80, ""]:

        with pytest.raises(ValueError):
            safe_name(bad)

    assert safe_name("my model") == "my_model"

    with pytest.raises(ValueError):
        save_model({}, "../evil", tmp_path)


def test_listing_shows_saved_models_and_ignores_other_files(tmp_path):

    save_model(payload_from_session(_session()), "first", tmp_path)

    (tmp_path / "junk.joblib").write_text("not a model")
    (tmp_path / "notes.txt").write_text("hello")

    listed = list_models(tmp_path)

    assert [m["name"] for m in listed] == ["first"]
    assert listed[0]["target"] == "Level" and listed[0]["best_model"] == "Random Forest"
    assert list_models(tmp_path / "missing") == []


def test_loading_a_missing_model_and_a_version_mismatch(tmp_path):

    with pytest.raises(FileNotFoundError):
        load_model("nothing", tmp_path)

    payload = payload_from_session(_session())
    payload["sklearn_version"] = "0.0.1"

    save_model(payload, "old", tmp_path)

    assert "0.0.1" in load_model("old", tmp_path)[1]


def test_saving_without_a_trained_model_is_an_error():

    with pytest.raises(ValueError, match="Train a model first"):
        payload_from_session({})


def _prediction_page():

    from app.prediction import show_prediction

    show_prediction()


def test_prediction_page_saves_then_a_fresh_session_loads_the_model(tmp_path, monkeypatch):

    import app.prediction as page

    monkeypatch.setattr(page, "MODEL_DIR", str(tmp_path))

    at = AppTest.from_function(_prediction_page, default_timeout=60)

    for key, value in _session().items():

        at.session_state[key] = value

    at.run()

    [b for b in at.button if b.label == "Save model on the server"][0].click().run()

    assert not at.exception
    assert any("Saved as" in s.value for s in at.success)
    assert len(list(tmp_path.glob("*.joblib"))) == 1

    # a brand-new session (like after a restart): nothing trained yet
    fresh = AppTest.from_function(_prediction_page, default_timeout=60).run()

    assert any("Train a model first" in i.value for i in fresh.info)

    [b for b in fresh.button if b.label == "Load selected model"][0].click().run()

    assert not fresh.exception
    assert fresh.session_state["ml_meta"]["target"] == "Level"
    assert any("Model Performance" in str(s.value) for s in fresh.subheader)


# ------------------------------ agent memory ------------------------------

def test_make_checkpointer_chooses_memory_or_sqlite(tmp_path):

    assert isinstance(make_checkpointer(""), InMemorySaver)
    assert not isinstance(make_checkpointer(str(tmp_path / "a.db")), InMemorySaver)


def test_history_skips_tool_calls():

    history = history_from_state([
        HumanMessage("q"),
        AIMessage(content="", tool_calls=[{"name": "t", "args": {}, "id": "1"}]),
        AIMessage(content="answer"),
    ])

    assert [(h["role"], h["content"]) for h in history] == [("user", "q"), ("assistant", "answer")]


def test_a_conversation_survives_a_restart_with_sqlite(tmp_path):

    db = str(tmp_path / "memory.db")
    df = pd.DataFrame({"a": range(30)})

    first_model = ScriptedChatModel(responses=[tool_call("dataset_overview"), AIMessage(content="30 rows.")], seen=[])
    first = build_agent(first_model, build_tools(df), make_checkpointer(db))

    run_agent(first, "How big is my data?", "thread-1")

    # "restart": new checkpointer object, new graph, same file
    second_model = ScriptedChatModel(responses=[AIMessage(content="Still 30 rows.")], seen=[])
    second = build_agent(second_model, build_tools(df), make_checkpointer(db))

    history = load_thread_history(second, "thread-1")

    assert [h["content"] for h in history] == ["How big is my data?", "30 rows."]

    run_agent(second, "And the columns?", "thread-1")

    assert any("How big is my data?" in str(m.content) for m in second_model.seen[0])    # remembers
    assert load_thread_history(second, "never-used") == []
