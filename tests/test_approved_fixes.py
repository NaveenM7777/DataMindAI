import json

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

from app import model_compare
from app import preprocessing_ops as ops
from app.agent_graph import build_agent, run_agent
from app.agent_team import build_team, resume_team, run_team
from app.agent_toolkit import build_tools
from app.llm_gateway import UsageCallback, UsageTracker
from tests.fake_llm import ScriptedChatModel, tool_call

FIVE = {"Logistic Regression", "Decision Tree", "Random Forest", "Extra Trees", "AdaBoost"}


@pytest.fixture
def churn():
    rng = np.random.default_rng(0)
    n = 160
    age = rng.integers(18, 70, n).astype(float)
    age[:5] = np.nan
    return pd.DataFrame({
        "CustomerID": [f"C{i:04d}" for i in range(n)], "Age": age,
        "Region": rng.choice(["N", "S", None], n),
        "Churn": np.where(rng.random(n) + np.nan_to_num(age, nan=40) / 100 > 0.95, "Yes", "No"),
    })


@pytest.mark.parametrize("method", ["One-Hot Encoding", "Label Encoding"])
def test_every_selected_column_with_missing_values_is_encoded(method):
    df = pd.DataFrame({"a": ["x", None, "y"], "b": ["p", "q", None], "n": [1, 2, 3]})
    out, done, skipped = ops.encode(df, ["a", "b"], method)
    assert done == ["a", "b"] and not skipped and not ops.categorical_columns(out)
    assert list(out["n"]) == [1, 2, 3] and not out.isnull().any().any()


def test_constant_column_is_not_lost_by_one_hot():
    out, _, _ = ops.encode(pd.DataFrame({"a": ["x", "x"]}), ["a"], "One-Hot Encoding")
    assert list(out.columns) == ["a_x"]


def test_page_shows_binary_warning_under_the_button_and_encodes_the_rest():
    def page():
        import pandas as pd
        from app.preprocessing import show_preprocessing
        show_preprocessing(pd.DataFrame({"two": ["Yes", "No", "Yes"], "three": ["a", "b", "c"]}))

    at = AppTest.from_function(page, default_timeout=60).run()
    at.multiselect(key="pp_encode_cols").select("two").select("three").run()
    at.radio(key="pp_encode_method").set_value("Binary Encoding (0/1)").run()
    [b for b in at.button if b.label == "Apply Encoding"][0].click().run()
    assert not at.exception
    assert at.session_state["pp_df"]["two"].tolist() == [1, 0, 1]
    assert any("three" in w.value and "exactly 2" in w.value for w in at.warning)


def test_five_models_and_baseline_are_compared_without_the_id(churn):
    result = model_compare.compare_models(churn, "Churn")
    names = {row["Model"] for row in result["rows"]}
    assert names == FIVE | {"Baseline (majority class)"} and not result["failed"]
    assert all({"Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"} <= set(r) for r in result["rows"])
    assert ("CustomerID", "identifier") in result["excluded"] and result["best"] in FIVE


def test_one_failing_model_does_not_stop_the_others(churn, monkeypatch):
    class Broken:
        def fit(self, X, y):
            raise RuntimeError("boom")

        def get_params(self, deep=True):
            return {}

    real = model_compare.get_models

    def models(*args):
        found = real(*args)
        found["AdaBoost"] = Broken()
        return found

    monkeypatch.setattr(model_compare, "get_models", models)
    result = model_compare.compare_models(churn, "Churn")
    assert [name for name, _ in result["failed"]] == ["AdaBoost"] and len(result["rows"]) == 5


def test_reporter_receives_the_measured_table_only_after_approval(churn):
    model = ScriptedChatModel(seen=[], responses=[
        AIMessage(content=json.dumps([{"agent": "modeler", "task": "predict Churn"}])),
        tool_call("train_models", {"target": "Churn"}),
        AIMessage(content="I trained some models."), AIMessage(content="report")])
    graph = build_team(model, build_tools(churn, compare=True), retries=1)
    tracker = UsageTracker()
    paused = run_team(graph, "q", "t", callbacks=[UsageCallback(tracker, "x")])
    assert paused.awaiting_approval and not paused.findings
    done = resume_team(graph, "t", True, callbacks=[UsageCallback(tracker, "x")])
    reporter_prompt = model.seen[-1][-1].content
    assert all(name in reporter_prompt for name in FIVE) and "Baseline" in reporter_prompt
    assert done.findings[0]["comparisons"][0]["target"] == "Churn"
    assert tracker.summary()["live_calls"] == len(model.seen) == 4


def test_modeler_that_trains_nothing_is_marked_failed(churn):
    model = ScriptedChatModel(seen=[], responses=[
        AIMessage(content=json.dumps([{"agent": "modeler", "task": "train"}])),
        AIMessage(content="Which column?"), AIMessage(content="report")])
    graph = build_team(model, build_tools(churn, compare=True), retries=1)
    run_team(graph, "q", "t")
    assert resume_team(graph, "t", True).findings[0]["status"] == "failed"


def test_tokens_are_counted_once(churn):
    reply = AIMessage(content="ok", usage_metadata={"input_tokens": 10, "output_tokens": 3, "total_tokens": 13})
    model = ScriptedChatModel(seen=[], responses=[reply])
    tracker = UsageTracker()
    run_agent(build_agent(model, [], InMemorySaver()), "hi", "t", callbacks=[UsageCallback(tracker, "x")])
    assert (tracker.summary()["prompt_tokens"], tracker.summary()["completion_tokens"]) == (10, 3)


def test_agent_finishes_after_many_tool_calls_but_still_stops_a_loop(churn):
    calls = [tool_call("dataset_overview") for _ in range(8)]
    model = ScriptedChatModel(seen=[], responses=calls + [AIMessage(content="done")])
    result = run_agent(build_agent(model, build_tools(churn), InMemorySaver()), "q", "a")
    assert result.answer == "done"
    loop = ScriptedChatModel(seen=[], responses=[tool_call("dataset_overview")], repeat_last=True)
    assert "too many steps" in run_agent(build_agent(loop, build_tools(churn), InMemorySaver()), "q", "b").error


def test_one_hot_keeps_a_visible_missing_column():
    out, _, _ = ops.encode(pd.DataFrame({"r": ["North", None, "South"]}), ["r"], "One-Hot Encoding")
    assert out["r_Missing"].tolist() == [0, 1, 0]
