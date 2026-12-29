"""Tests for the LangGraph ReAct agent (app/agent_graph.py), using a scripted model."""

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_graph import MAX_HISTORY_MESSAGES, _retry_exceptions, build_agent, run_agent
from app.agent_toolkit import build_tools
from tests.fake_llm import ScriptedChatModel, tool_call


@pytest.fixture
def df():

    return pd.DataFrame({"a": range(30), "b": ["x", "y", "z"] * 10})


def _agent(df, responses, **model_args):

    model = ScriptedChatModel(responses=responses, seen=[], **model_args)

    graph = build_agent(model, build_tools(df), InMemorySaver())

    return model, graph


def test_agent_calls_a_tool_then_answers(df):

    model, graph = _agent(df, [
        tool_call("dataset_overview"),
        AIMessage(content="The data has 30 rows."),
    ])

    result = run_agent(graph, "Describe my data", "t1")

    assert result.error == ""
    assert result.answer == "The data has 30 rows."
    assert [s["tool"] for s in result.steps] == ["dataset_overview"]
    assert "Rows: 30" in result.steps[0]["result"]


def test_the_model_sees_the_tool_result_before_answering(df):

    model, graph = _agent(df, [tool_call("dataset_overview"), AIMessage(content="done")])

    run_agent(graph, "Describe my data", "t1")

    second_call = model.seen[1]

    assert any("Rows: 30" in str(m.content) for m in second_call)


def test_agent_can_use_several_tools_in_a_row(df):

    model, graph = _agent(df, [
        tool_call("dataset_overview"),
        tool_call("column_details", {"column": "a"}),
        AIMessage(content="Summary."),
    ])

    result = run_agent(graph, "Tell me about a", "t1")

    assert [s["tool"] for s in result.steps] == ["dataset_overview", "column_details"]
    assert result.steps[1]["args"] == {"column": "a"}


def test_answer_without_tools_has_no_steps(df):

    _, graph = _agent(df, [AIMessage(content="Hello! Ask me about your data.")])

    result = run_agent(graph, "hi", "t1")

    assert result.answer.startswith("Hello") and result.steps == []


def test_memory_follow_up_in_same_thread_sees_earlier_messages(df):

    model, graph = _agent(df, [AIMessage(content="first"), AIMessage(content="second")])

    run_agent(graph, "question one", "same")
    run_agent(graph, "and a follow-up", "same")

    first_call, second_call = model.seen

    assert len(second_call) > len(first_call)
    assert any("question one" in str(m.content) for m in second_call)


def test_different_threads_do_not_share_memory(df):

    model, graph = _agent(df, [AIMessage(content="a"), AIMessage(content="b")])

    run_agent(graph, "secret from thread one", "one")
    run_agent(graph, "hello from thread two", "two")

    assert not any("secret" in str(m.content) for m in model.seen[1])


def test_long_conversations_are_trimmed_before_calling_the_model(df):

    model, graph = _agent(df, [AIMessage(content="ok")] * 40)

    for i in range(40):

        run_agent(graph, f"message {i}", "long")

    last_call = model.seen[-1]

    assert len(last_call) <= MAX_HISTORY_MESSAGES + 1      # + the system prompt
    assert "message 39" in str(last_call[-1].content)


def test_tool_that_raises_does_not_crash_the_agent(df):

    def explode(x: int) -> str:
        """Always fails."""
        raise RuntimeError("tool broke")

    model = ScriptedChatModel(
        responses=[tool_call("explode", {"x": 1}), AIMessage(content="Sorry, that tool failed.")],
        seen=[],
    )

    graph = build_agent(model, [StructuredTool.from_function(explode)], InMemorySaver())

    result = run_agent(graph, "use the tool", "t1")

    assert result.error == ""
    assert result.answer == "Sorry, that tool failed."
    assert "tool broke" in result.steps[0]["result"]


def test_agent_stops_when_the_model_never_finishes(df):

    _, graph = _agent(df, [tool_call("dataset_overview")], repeat_last=True)

    result = run_agent(graph, "loop forever", "t1", recursion_limit=5)

    assert "too many steps" in result.error
    assert result.answer == ""


def test_provider_errors_become_friendly_messages(df):

    _, graph = _agent(df, [AIMessage(content="x")], error=RuntimeError("Rate limit reached for model"))

    assert "rate limit" in run_agent(graph, "hi", "t1").error.lower()

    _, graph = _agent(df, [AIMessage(content="x")], error=RuntimeError("something odd"))

    assert "something odd" in run_agent(graph, "hi", "t2").error


def test_retry_covers_rate_limits_and_network_errors():

    import groq

    names = {e.__name__ for e in _retry_exceptions()}

    assert {"RateLimitError", "APIConnectionError"} <= names
    assert groq.RateLimitError in _retry_exceptions()
