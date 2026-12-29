"""Runs the real RAG page headlessly, with a fake embedder and fake LLM."""

from streamlit.testing.v1 import AppTest


def _page():

    import streamlit as st

    from tests.rag_fixtures import CHUNKS, build_retriever
    from app.rag_chat import show_rag_chat

    if "rag_retriever" not in st.session_state:

        retriever = build_retriever()

        st.session_state["rag_vectorstore"] = retriever.store
        st.session_state["rag_retriever"] = retriever
        st.session_state["rag_metadata"] = {"page_count": 5, "file_size_kb": 1.0}
        st.session_state["rag_chunk_count"] = len(CHUNKS)
        st.session_state["rag_chat_history"] = []

    show_rag_chat()


def _patch(monkeypatch, answers):

    import app.rag_chat as page

    calls = {"rewrite": 0, "chunks": []}

    def fake_answer(question, retrieved_chunks, chat_history=None):
        calls["chunks"].append(retrieved_chunks)
        return answers.pop(0)

    def fake_rewrite_llm(messages):
        calls["rewrite"] += 1
        return "paid leave days per year"

    monkeypatch.setattr(page, "ask_with_context", fake_answer)
    monkeypatch.setattr(page, "_llm_for_rewrite", fake_rewrite_llm)

    return calls


def test_question_is_answered_with_sources_and_pages(monkeypatch):

    calls = _patch(monkeypatch, ["You get 20 days (page 1)."])

    at = AppTest.from_function(_page, default_timeout=60).run()

    assert not at.exception

    at.chat_input[0].set_value("vacation allowance").run()

    assert not at.exception

    assert calls["chunks"][0][0]["page"] == 1
    assert calls["rewrite"] == 0                      # first question: nothing to rewrite
    assert any("20 days" in m.markdown[0].value for m in at.chat_message if m.markdown)


def test_follow_up_question_is_rewritten_before_searching(monkeypatch):

    calls = _patch(monkeypatch, ["first answer", "second answer"])

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.chat_input[0].set_value("vacation allowance").run()
    at.chat_input[0].set_value("and how many per year?").run()

    assert not at.exception
    assert calls["rewrite"] == 1
    assert at.session_state["rag_chat_history"][-1]["search_query"] == "paid leave days per year"


def test_rewriting_can_be_switched_off(monkeypatch):

    calls = _patch(monkeypatch, ["a", "b"])

    at = AppTest.from_function(_page, default_timeout=60).run()

    [c for c in at.checkbox if "Rewrite follow-up" in c.label][0].uncheck().run()

    at.chat_input[0].set_value("vacation allowance").run()
    at.chat_input[0].set_value("and per year?").run()

    assert calls["rewrite"] == 0


def test_keyword_only_mode_finds_nothing_for_a_meaning_query(monkeypatch):

    calls = _patch(monkeypatch, ["I could not find it."])

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.radio[0].set_value("Keyword only").run()
    at.chat_input[0].set_value("vacation allowance").run()

    assert not at.exception
    assert calls["chunks"][0] == []


def test_retrieval_evaluation_panel_compares_methods(monkeypatch):

    _patch(monkeypatch, [])

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.text_area[0].set_value("vacation allowance | 1\nEMP1024 | 3").run()

    [b for b in at.button if b.label == "Run retrieval evaluation"][0].click().run()

    assert not at.exception

    table = at.dataframe[0].value

    assert list(table["Method"]) == ["Vector only", "Keyword only (BM25)", "Hybrid (vector + keyword)"]


def test_evaluation_needs_at_least_two_cases(monkeypatch):

    _patch(monkeypatch, [])

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.text_area[0].set_value("only one | 1").run()

    [b for b in at.button if b.label == "Run retrieval evaluation"][0].click().run()

    assert any("at least 2" in w.value for w in at.warning)
