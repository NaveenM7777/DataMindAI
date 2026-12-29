"""Human-in-the-loop: the graph pauses before heavy tools until a person decides."""

import numpy as np
import pandas as pd
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_graph import build_agent, resume_agent, run_agent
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


def _agent(df, responses, **kwargs):

    model = ScriptedChatModel(responses=responses, seen=[])

    return model, build_agent(model, build_tools(df), InMemorySaver(), **kwargs)


def test_safe_tools_run_without_asking(df):

    _, graph = _agent(df, [tool_call("dataset_overview"), AIMessage(content="done")])

    result = run_agent(graph, "overview", "t")

    assert not result.awaiting_approval
    assert result.answer == "done"


def test_heavy_tool_pauses_and_nothing_runs_yet(df):

    _, graph = _agent(df, [tool_call("train_models", {"target": "approved"}), AIMessage(content="trained")])

    result = run_agent(graph, "train a model", "t")

    assert result.awaiting_approval
    assert result.pending == [{"name": "train_models", "args": {"target": "approved"}}]
    assert result.answer == "" and result.error == ""
    assert all("Best model" not in s["result"] for s in result.steps)   # the tool did not run


def test_approve_runs_the_tool_and_the_agent_finishes(df):

    model, graph = _agent(df, [tool_call("train_models", {"target": "approved"}), AIMessage(content="Model trained.")])

    run_agent(graph, "train a model", "t")

    result = resume_agent(graph, "t", approved=True)

    assert not result.awaiting_approval
    assert result.answer == "Model trained."
    assert result.steps[0]["tool"] == "train_models"
    assert "Best model" in result.steps[0]["result"]
    assert any("Best model" in str(m.content) for m in model.seen[-1])    # the model saw the result


def test_reject_does_not_run_the_tool_and_the_model_is_told(df):

    model, graph = _agent(df, [
        tool_call("train_models", {"target": "approved"}),
        AIMessage(content="Okay, I will not train. I can show correlations instead."),
    ])

    run_agent(graph, "train a model", "t")

    result = resume_agent(graph, "t", approved=False)

    assert result.answer.startswith("Okay, I will not train")
    assert "rejected" in result.steps[0]["result"].lower()
    assert "Best model" not in result.steps[0]["result"]
    assert any("rejected" in str(m.content).lower() for m in model.seen[-1])


def test_rejection_answers_every_tool_call_so_the_conversation_stays_valid(df):

    both = AIMessage(content="", tool_calls=[
        {"name": "dataset_overview", "args": {}, "id": "a"},
        {"name": "train_models", "args": {"target": "approved"}, "id": "b"},
    ])

    _, graph = _agent(df, [both, AIMessage(content="ok")])

    run_agent(graph, "do both", "t")
    resume_agent(graph, "t", approved=False)

    messages = graph.get_state({"configurable": {"thread_id": "t"}}).values["messages"]

    answered = {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}

    assert answered == {"a_1", "b_1"}


def test_approval_can_be_switched_off(df):

    _, graph = _agent(
        df, [tool_call("train_models", {"target": "approved"}), AIMessage(content="trained")],
        approval_tools=frozenset(),
    )

    result = run_agent(graph, "train", "t")

    assert not result.awaiting_approval and result.answer == "trained"


def test_each_thread_pauses_independently(df):

    _, graph = _agent(df, [
        tool_call("train_models", {"target": "approved"}),
        tool_call("train_models", {"target": "approved"}),
        AIMessage(content="final"),
    ])

    assert run_agent(graph, "train", "one").awaiting_approval
    assert run_agent(graph, "train", "two").awaiting_approval

    assert resume_agent(graph, "one", approved=True).answer == "final"
    assert graph.get_state({"configurable": {"thread_id": "two"}}).next      # still waiting
