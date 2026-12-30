"""Tests for app/llm_gateway.py: retries, fallback, cache and usage tracking."""

from types import SimpleNamespace

import groq
import httpx
import pytest
from langchain_core.messages import AIMessage

from app.agent_graph import build_agent, run_agent
from app.llm_gateway import (
    Gateway,
    GatewayError,
    TTLCache,
    UsageCallback,
    UsageTracker,
)
from tests.fake_llm import ScriptedChatModel, tool_call


def _http_error(cls, status):

    return cls("boom", response=httpx.Response(status, request=httpx.Request("POST", "http://x")), body=None)


def rate_limit():
    return _http_error(groq.RateLimitError, 429)


def server_error():
    return _http_error(groq.InternalServerError, 500)


def not_found():
    return _http_error(groq.NotFoundError, 404)


def bad_request():
    return _http_error(groq.BadRequestError, 400)


def ok(text="hello", prompt=10, completion=5):

    message = SimpleNamespace(content=text)

    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
    )


class FakeClient:
    """Each model name has a list of outcomes: an exception to raise or a response."""

    def __init__(self, plan):

        self.plan = {model: list(outcomes) for model, outcomes in plan.items()}
        self.calls = []

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):

        self.calls.append(kwargs["model"])

        outcome = self.plan[kwargs["model"]].pop(0)

        if isinstance(outcome, Exception):

            raise outcome

        return outcome


def _gateway(plan, models=("main", "backup"), **kwargs):

    client = FakeClient(plan)

    sleeps = []

    gateway = Gateway(
        models=list(models),
        client_factory=lambda: client,
        retries=kwargs.pop("retries", 1),
        backoff=1.0,
        sleep=sleeps.append,
        tracker=UsageTracker(),
        **kwargs,
    )

    return gateway, client, sleeps


MESSAGES = [{"role": "user", "content": "hi"}]


# ------------------------------- happy path ------------------------------

def test_first_model_answers_and_usage_is_recorded():

    gateway, client, _ = _gateway({"main": [ok("hi there", 100, 20)]})

    result = gateway.complete(MESSAGES)

    assert result.response.choices[0].message.content == "hi there"
    assert result.model == "main" and not result.fallback_used and not result.cached
    assert client.calls == ["main"]

    summary = gateway.tracker.summary()

    assert summary["live_calls"] == 1 and summary["prompt_tokens"] == 100 and summary["completion_tokens"] == 20


# ---------------------------- retry and fallback --------------------------

def test_temporary_error_is_retried_with_backoff_on_the_same_model():

    gateway, client, sleeps = _gateway({"main": [rate_limit(), ok()]})

    result = gateway.complete(MESSAGES)

    assert client.calls == ["main", "main"]
    assert sleeps == [1.0]
    assert result.model == "main" and not result.fallback_used


def test_backoff_doubles_between_attempts():

    gateway, _, sleeps = _gateway({"main": [server_error(), server_error(), ok()]}, retries=2)

    gateway.complete(MESSAGES)

    assert sleeps == [1.0, 2.0]


def test_falls_back_to_the_next_model_when_the_first_keeps_failing():

    gateway, client, _ = _gateway({"main": [rate_limit(), rate_limit()], "backup": [ok("from backup")]})

    result = gateway.complete(MESSAGES)

    assert client.calls == ["main", "main", "backup"]
    assert result.model == "backup" and result.fallback_used
    assert result.response.choices[0].message.content == "from backup"
    assert gateway.tracker.summary()["fallback_calls"] == 1


def test_a_missing_model_is_skipped_without_retrying():

    gateway, client, sleeps = _gateway({"main": [not_found()], "backup": [ok()]})

    result = gateway.complete(MESSAGES)

    assert client.calls == ["main", "backup"] and sleeps == []
    assert result.fallback_used


def test_errors_that_retrying_cannot_fix_are_raised_immediately():

    gateway, client, _ = _gateway({"main": [bad_request()], "backup": [ok()]})

    with pytest.raises(groq.BadRequestError):
        gateway.complete(MESSAGES)

    assert client.calls == ["main"]


def test_when_every_model_fails_the_error_says_why():

    gateway, _, _ = _gateway({"main": [rate_limit(), rate_limit()], "backup": [server_error(), server_error()]})

    with pytest.raises(GatewayError) as error:
        gateway.complete(MESSAGES)

    assert "main: RateLimitError" in str(error.value)
    assert "backup: InternalServerError" in str(error.value)


def test_a_pinned_model_list_overrides_the_chain():

    gateway, client, _ = _gateway({"other": [ok()]})

    gateway.complete(MESSAGES, models=["other"])

    assert client.calls == ["other"]


# --------------------------------- cache ----------------------------------

def test_identical_deterministic_requests_are_answered_from_the_cache():

    gateway, client, _ = _gateway({"main": [ok("first"), ok("second")]}, cache=TTLCache(60))

    first = gateway.complete(MESSAGES, temperature=0)
    second = gateway.complete(MESSAGES, temperature=0)

    assert client.calls == ["main"]
    assert second.cached and second.response is first.response

    summary = gateway.tracker.summary()

    assert summary["live_calls"] == 1 and summary["cached_calls"] == 1


def test_creative_or_tool_requests_are_never_cached():

    gateway, client, _ = _gateway({"main": [ok(), ok(), ok(), ok()]}, cache=TTLCache(60))

    gateway.complete(MESSAGES, temperature=0.7)
    gateway.complete(MESSAGES, temperature=0.7)
    gateway.complete(MESSAGES, temperature=0, tools=[{"type": "function"}])
    gateway.complete(MESSAGES, temperature=0, tools=[{"type": "function"}])

    assert client.calls == ["main"] * 4


def test_different_messages_do_not_share_cache_entries():

    gateway, client, _ = _gateway({"main": [ok(), ok()]}, cache=TTLCache(60))

    gateway.complete([{"role": "user", "content": "a"}], temperature=0)
    gateway.complete([{"role": "user", "content": "b"}], temperature=0)

    assert client.calls == ["main", "main"]


def test_cache_entries_expire_and_the_cache_is_size_limited():

    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock = Clock()

    cache = TTLCache(ttl=10, max_items=2, clock=clock)

    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)

    assert cache.get("a") is None and cache.get("c") == 3 and len(cache) == 2

    clock.now = 11

    assert cache.get("c") is None


# ------------------------------- usage / cost ------------------------------

def test_cost_is_estimated_from_token_counts_and_published_prices():

    tracker = UsageTracker()

    tracker.record(model="openai/gpt-oss-120b", prompt_tokens=1_000_000, completion_tokens=1_000_000)
    tracker.record(model="openai/gpt-oss-20b", prompt_tokens=1_000_000, completion_tokens=0)
    tracker.record(model="openai/gpt-oss-120b", cached=True)

    summary = tracker.summary()

    assert summary["estimated_cost_usd"] == pytest.approx(0.15 + 0.60 + 0.075)
    assert summary["by_model"]["openai/gpt-oss-120b"] == {"calls": 1, "tokens": 2_000_000}
    assert summary["cached_calls"] == 1


def test_tracker_keeps_only_the_latest_records():

    tracker = UsageTracker(max_records=3)

    for _ in range(5):

        tracker.record(model="m")

    assert len(tracker.records) == 3


# ----------------------- LangChain / agent integration ---------------------

def _reply(text, model, tokens=(7, 3)):

    return AIMessage(
        content=text,
        usage_metadata={"input_tokens": tokens[0], "output_tokens": tokens[1], "total_tokens": sum(tokens)},
        response_metadata={"model_name": model},
    )


def test_usage_callback_counts_each_agent_model_call():

    import pandas as pd
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent_toolkit import build_tools

    tracker = UsageTracker()

    model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "dataset_overview", "args": {}, "id": "c"}],
                      usage_metadata={"input_tokens": 50, "output_tokens": 5, "total_tokens": 55},
                      response_metadata={"model_name": "openai/gpt-oss-120b"}),
            _reply("done", "openai/gpt-oss-120b", (80, 10)),
        ],
        seen=[],
    )

    df = pd.DataFrame({"a": range(30)})

    graph = build_agent(model, build_tools(df), InMemorySaver())

    run_agent(graph, "overview", "t", callbacks=[UsageCallback(tracker, "openai/gpt-oss-120b")])

    summary = tracker.summary()

    assert summary["live_calls"] == 2
    assert summary["prompt_tokens"] == 130 and summary["completion_tokens"] == 15
    assert summary["fallback_calls"] == 0


def test_agent_switches_to_the_fallback_model_when_the_main_one_is_rate_limited():

    import pandas as pd
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent_toolkit import build_tools

    tracker = UsageTracker()

    main = ScriptedChatModel(responses=[_reply("x", "main")], seen=[], error=rate_limit())
    backup = ScriptedChatModel(responses=[_reply("Answer from the backup.", "backup")], seen=[])

    graph = build_agent(
        main, build_tools(pd.DataFrame({"a": range(30)})), InMemorySaver(),
        retries=1, fallbacks=[backup],
    )

    result = run_agent(graph, "hi", "t", callbacks=[UsageCallback(tracker, "main")])

    assert result.answer == "Answer from the backup."
    assert len(main.seen) == 1 and len(backup.seen) == 1
    assert tracker.summary()["fallback_calls"] == 1


def test_agent_reports_an_error_when_main_and_fallback_both_fail():

    import pandas as pd
    from langgraph.checkpoint.memory import InMemorySaver

    from app.agent_toolkit import build_tools

    main = ScriptedChatModel(responses=[_reply("x", "main")], seen=[], error=rate_limit())
    backup = ScriptedChatModel(responses=[_reply("x", "backup")], seen=[], error=server_error())

    graph = build_agent(
        main, build_tools(pd.DataFrame({"a": range(30)})), InMemorySaver(),
        retries=1, fallbacks=[backup],
    )

    result = run_agent(graph, "hi", "t")

    assert result.answer == "" and result.error
