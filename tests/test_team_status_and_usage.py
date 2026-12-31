import json

import numpy as np
import pandas as pd
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_graph import build_agent, run_agent
from app.agent_team import agent_statuses, build_team, run_team
from app.agent_toolkit import build_tools
from app.llm_gateway import UsageCallback, UsageTracker
from app.rag_llm import unsupported_pages
from tests.fake_llm import ScriptedChatModel, tool_call


def test_explorer_can_make_several_tool_calls_and_calls_are_counted_once():
    df = pd.DataFrame({"a": np.arange(50), "b": np.arange(50) % 7})
    model = ScriptedChatModel(seen=[], responses=[
        AIMessage(content=json.dumps([{"agent": "explorer", "task": "explore"}])),
        tool_call("dataset_overview"), tool_call("top_correlations"), tool_call("find_outliers"),
        tool_call("column_details", {"column": "a"}), tool_call("column_details", {"column": "b"}),
        AIMessage(content="findings"), AIMessage(content="report")])
    tracker = UsageTracker()
    graph = build_team(model, build_tools(df), retries=1)
    result = run_team(graph, "q", "t", callbacks=[UsageCallback(tracker, "x")])
    assert result.findings[0]["status"] == "done" and result.report == "report"
    assert tracker.summary()["live_calls"] == len(model.seen)


def test_waiting_modeler_is_not_completed():
    plan = [{"agent": "modeler", "task": "train"}]
    statuses = agent_statuses(plan, [], waiting=True)
    assert statuses["modeler"] == "Waiting for Approval" and statuses["reporter"] == "Pending"


def test_failed_requests_and_retries_are_counted():
    tracker = UsageTracker()
    model = ScriptedChatModel(responses=[], seen=[], error=ConnectionError("down gsk_secret123"))
    graph = build_agent(model, [], InMemorySaver(), retries=1)
    run_agent(graph, "hi", "t", callbacks=[UsageCallback(tracker, "x")])
    summary = tracker.summary()
    assert summary["failed_calls"] == 1 and "secret123" not in summary["errors"][0]["Details"]


def test_citations_outside_the_retrieved_pages_are_detected():
    assert unsupported_pages("A (page 3). B (pages 4 and 9).", [{"page": 3}, {"page": 4}]) == [9]
