"""Runs the real AI Agent page headlessly with a scripted model."""

from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from tests.fake_llm import ScriptedChatModel, tool_call


def _page():

    import pandas as pd

    from app.agent_chat import show_agent_chat

    df = pd.DataFrame({"age": range(40), "city": ["A", "B"] * 20})

    show_agent_chat(df)


def test_agent_page_answers_and_shows_the_steps(monkeypatch):

    import app.agent_chat as page

    model = ScriptedChatModel(
        responses=[tool_call("dataset_overview"), AIMessage(content="40 rows, 2 columns.")],
        seen=[],
    )

    monkeypatch.setattr(page, "get_chat_model", lambda: model)

    at = AppTest.from_function(_page, default_timeout=60).run()

    assert not at.exception

    at.chat_input[0].set_value("What is in my data?").run()

    assert not at.exception

    texts = [m.markdown[0].value for m in at.chat_message if m.markdown]

    assert "What is in my data?" in texts
    assert "40 rows, 2 columns." in texts
    assert any("How the agent got this answer" in e.label for e in at.expander)

    history = at.session_state["agent_history"]

    assert history[-1]["steps"][0]["tool"] == "dataset_overview"


def test_agent_page_shows_error_message_instead_of_crashing(monkeypatch):

    import app.agent_chat as page

    model = ScriptedChatModel(responses=[AIMessage(content="x")], seen=[], error=RuntimeError("Rate limit hit"))

    monkeypatch.setattr(page, "get_chat_model", lambda: model)

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.chat_input[0].set_value("hello").run()

    assert not at.exception
    assert any("rate limit" in e.value.lower() for e in at.error)


def test_agent_page_without_api_key_shows_clear_error(monkeypatch):

    import app.agent_chat as page

    def no_key():
        raise ValueError("GROQ_API_KEY not found. Please add it to your .env file.")

    monkeypatch.setattr(page, "get_chat_model", no_key)

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.chat_input[0].set_value("hello").run()

    assert not at.exception
    assert any("GROQ_API_KEY" in e.value for e in at.error)


def test_clear_chat_starts_a_new_thread(monkeypatch):

    import app.agent_chat as page

    model = ScriptedChatModel(responses=[AIMessage(content="hi")], seen=[])

    monkeypatch.setattr(page, "get_chat_model", lambda: model)

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.chat_input[0].set_value("hello").run()

    old_thread = at.session_state["agent_thread_id"]

    [b for b in at.button if b.label == "Clear Agent Chat"][0].click().run()

    assert at.session_state["agent_history"] == []
    assert at.session_state["agent_thread_id"] != old_thread
