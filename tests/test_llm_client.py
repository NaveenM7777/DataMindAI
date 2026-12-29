"""
Tests for the shared Groq client. No real API call is made.
"""

import pytest

from app import llm_client


class _FakeCompletions:

    def __init__(self):
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs

        class _Msg:
            content = "hello from fake model"

        class _Choice:
            message = _Msg()

        class _Response:
            choices = [_Choice()]

        return _Response()


class _FakeClient:

    def __init__(self):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _FakeCompletions()


@pytest.fixture
def fake_client(monkeypatch):

    fake = _FakeClient()

    monkeypatch.setattr(llm_client, "get_client", lambda: fake)

    return fake


def test_missing_api_key_raises_clear_error(monkeypatch):

    monkeypatch.setattr(llm_client, "GROQ_API_KEY", None)
    monkeypatch.setattr(llm_client, "_client", None)

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        llm_client.get_client()


def test_chat_text_returns_reply_text(fake_client):

    reply = llm_client.chat_text([{"role": "user", "content": "hi"}])

    assert reply == "hello from fake model"


def test_chat_passes_tools_only_when_given(fake_client):

    llm_client.chat([{"role": "user", "content": "hi"}])

    assert "tools" not in fake_client.chat.completions.last_kwargs

    llm_client.chat(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function"}],
    )

    assert fake_client.chat.completions.last_kwargs["tool_choice"] == "auto"


def test_send_message_builds_full_conversation(fake_client):

    llm_client.send_message(
        "system text",
        [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}],
        "q2",
    )

    sent = fake_client.chat.completions.last_kwargs["messages"]

    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[-1]["content"] == "q2"
