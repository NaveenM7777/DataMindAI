"""The multi-agent analyst team."""

import json

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from app.agent_team import build_team, default_plan, parse_plan, resume_team, run_team
from app.agent_toolkit import build_tools
from tests.fake_llm import ScriptedChatModel, tool_call


@pytest.fixture
def df():

    rng = np.random.default_rng(0)

    n = 120

    return pd.DataFrame({
        "age": rng.integers(18, 70, n),
        "income": rng.normal(50000, 9000, n).round(0),
        "approved": np.where(rng.random(n) < 0.5, "yes", "no"),
    })


def _plan(*steps):

    return AIMessage(content=json.dumps([{"agent": a, "task": t} for a, t in steps]))


def _team(df, responses, **model_args):

    model = ScriptedChatModel(responses=responses, seen=[], **model_args)

    return model, build_team(model, build_tools(df), retries=1)


# --------------------------------- plan parsing ----------------------------

def test_parse_plan_accepts_clean_and_fenced_json():

    text = '```json\n[{"agent": "explorer", "task": "overview"}, {"agent": "modeler", "task": "train"}]\n```'

    assert parse_plan(text) == [
        {"agent": "explorer", "task": "overview"}, {"agent": "modeler", "task": "train"},
    ]


def test_parse_plan_drops_unknown_agents_empty_tasks_and_caps_length():

    steps = [{"agent": "hacker", "task": "x"}, {"agent": "explorer", "task": " "}] + [
        {"agent": "explorer", "task": f"t{i}"} for i in range(9)
    ]

    plan = parse_plan(json.dumps(steps))

    assert len(plan) == 4 and all(s["agent"] == "explorer" for s in plan)


@pytest.mark.parametrize("garbage", ["no json here", "[1, 2, 3]", '{"agent": "explorer"}', "", "[broken"])
def test_parse_plan_falls_back_to_a_safe_default(garbage):

    assert parse_plan(garbage) == default_plan()


# ---------------------------------- the team --------------------------------

def test_explorer_only_plan_produces_a_report_without_asking_anything(df):

    model, graph = _team(df, [
        _plan(("explorer", "overview")),
        tool_call("dataset_overview"),
        AIMessage(content="The data has 120 rows."),
        AIMessage(content="REPORT: 120 rows."),
    ])

    result = run_team(graph, "Describe my data", "t1")

    assert not result.awaiting_approval and result.error == ""
    assert result.report == "REPORT: 120 rows."
    assert [f["status"] for f in result.findings] == ["done"]
    assert result.findings[0]["steps"][0]["tool"] == "dataset_overview"

    reporter_input = " ".join(str(m.content) for m in model.seen[-1])

    assert "The data has 120 rows." in reporter_input        # the reporter sees the findings


def test_modeling_step_waits_for_approval_and_nothing_is_trained_yet(df):

    model, graph = _team(df, [
        _plan(("explorer", "overview"), ("modeler", "train for approved")),
        AIMessage(content="Explorer done."),
    ])

    result = run_team(graph, "Can approved be predicted?", "t1")

    assert result.awaiting_approval
    assert result.pending == [{"name": "modeler", "args": {"task": "train for approved"}}]
    assert [f["agent"] for f in result.findings] == ["explorer"]
    assert result.report == ""


def test_approving_runs_the_modeler_and_finishes_with_a_report(df):

    model, graph = _team(df, [
        _plan(("explorer", "overview"), ("modeler", "train for approved")),
        AIMessage(content="Explorer done."),
        tool_call("train_models", {"target": "approved"}),
        AIMessage(content="Model trained."),
        AIMessage(content="FINAL REPORT"),
    ])

    run_team(graph, "Can approved be predicted?", "t1")

    result = resume_team(graph, "t1", approved=True)

    assert not result.awaiting_approval and result.report == "FINAL REPORT"
    assert [f["agent"] for f in result.findings] == ["explorer", "modeler"]
    assert "Best model" in result.findings[1]["steps"][0]["result"]


def test_rejecting_skips_modeling_but_the_team_still_reports(df):

    model, graph = _team(df, [
        _plan(("modeler", "train for approved")),
        AIMessage(content="Report without a model."),
    ])

    run_team(graph, "train something", "t1")

    result = resume_team(graph, "t1", approved=False)

    assert result.report == "Report without a model."
    assert result.findings[0]["status"] == "skipped"
    assert all("Best model" not in str(f["steps"]) for f in result.findings)

    assert "did not approve" in " ".join(str(m.content) for m in model.seen[-1])    # reporter is told


def test_explorer_cannot_use_the_training_tool(df):

    model, graph = _team(df, [
        _plan(("explorer", "overview")),
        tool_call("train_models", {"target": "approved"}),      # not one of its tools
        AIMessage(content="I could not train."),
        AIMessage(content="REPORT"),
    ])

    result = run_team(graph, "q", "t1")

    step = result.findings[0]["steps"][0]

    assert step["tool"] == "train_models"
    assert "Best model" not in step["result"] and "not a valid tool" in step["result"].lower()


def test_a_failing_specialist_does_not_stop_the_team(df):

    model, graph = _team(df, [_plan(("explorer", "overview"))], error=RuntimeError("Rate limit hit"))

    result = run_team(graph, "q", "t1")

    assert result.error                      # the planner itself failed: reported, not raised


def test_garbage_plan_falls_back_to_the_default_explorer_step(df):

    model, graph = _team(df, [
        AIMessage(content="I think we should just look around."),
        AIMessage(content="Overview done."),
        AIMessage(content="REPORT"),
    ])

    result = run_team(graph, "anything", "t1")

    assert result.report == "REPORT"
    assert result.plan == default_plan()


# ----------------------------------- page ----------------------------------

def _page():

    import numpy as np
    import pandas as pd

    from app.team_chat import show_team_chat

    rng = np.random.default_rng(0)

    df = pd.DataFrame({
        "age": rng.integers(18, 70, 100),
        "approved": np.where(rng.random(100) < 0.5, "yes", "no"),
    })

    show_team_chat(df)


def _use(monkeypatch, responses):

    import app.team_chat as page

    model = ScriptedChatModel(responses=responses, seen=[])

    monkeypatch.setattr(page, "get_chat_model", lambda: model)

    return model


def test_team_page_runs_and_shows_plan_steps_and_report(monkeypatch):

    _use(monkeypatch, [
        _plan(("explorer", "overview")), AIMessage(content="Explorer text."), AIMessage(content="The final report."),
    ])

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.text_area[0].set_value("Describe the data").run()

    [b for b in at.button if b.label == "Run analyst team"][0].click().run()

    assert not at.exception

    texts = [m.value for m in at.markdown]

    assert any("The final report." in t for t in texts)
    assert any("Plan" in t for t in texts)
    assert any("Step 1" in e.label for e in at.expander)


def test_team_page_asks_for_approval_before_modeling(monkeypatch):

    _use(monkeypatch, [
        _plan(("modeler", "train for approved")),
        tool_call("train_models", {"target": "approved"}),
        AIMessage(content="Trained."),
        AIMessage(content="Report with model."),
    ])

    at = AppTest.from_function(_page, default_timeout=120).run()

    at.text_area[0].set_value("Can approved be predicted?").run()

    [b for b in at.button if b.label == "Run analyst team"][0].click().run()

    assert any("Approval needed" in m.value for m in at.markdown)
    assert [b for b in at.button if b.label == "Run analyst team"][0].disabled is True

    [b for b in at.button if b.label == "Approve"][0].click().run()

    assert not at.exception
    assert any("Report with model." in m.value for m in at.markdown)


def test_team_page_requires_a_goal(monkeypatch):

    _use(monkeypatch, [])

    at = AppTest.from_function(_page, default_timeout=60).run()

    [b for b in at.button if b.label == "Run analyst team"][0].click().run()

    assert any("Describe what you want" in w.value for w in at.warning)
