"""Tests for answer evaluation (LLM judge), agent evaluation and the CLI parsers."""

import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from streamlit.testing.v1 import AppTest

from app.agent_eval import default_cases, evaluate_agent
from app.agent_graph import build_agent, run_agent
from app.agent_toolkit import build_tools
from app.answer_eval import (
    evaluate_rag_answers,
    judge_correctness,
    judge_faithfulness,
    judge_relevance,
    parse_qa_cases,
)
from tests.fake_llm import ScriptedChatModel, tool_call
from tests.rag_fixtures import build_retriever


# ------------------------------- judges ---------------------------------

def test_faithfulness_verdicts():

    assert judge_faithfulness("a", "ctx", lambda m: "SUPPORTED") == 1.0
    assert judge_faithfulness("a", "ctx", lambda m: "unsupported.") == 0.0     # not fooled by "SUPPORTED" inside
    assert judge_faithfulness("a", "ctx", lambda m: "maybe") is None


def test_correctness_verdicts():

    assert judge_correctness("q", "14 days", "14 days", lambda m: "CORRECT") == 1.0
    assert judge_correctness("q", "30 days", "14 days", lambda m: "INCORRECT") == 0.0
    assert judge_correctness("q", "x", "y", lambda m: "hmm") is None


def test_relevance_is_scaled_to_0_1():

    assert judge_relevance("q", "a", lambda m: "5") == 1.0
    assert judge_relevance("q", "a", lambda m: "Score: 3") == 0.5
    assert judge_relevance("q", "a", lambda m: "1") == 0.0
    assert judge_relevance("q", "a", lambda m: "no idea") is None


def test_the_judge_sees_the_question_answer_and_reference():

    seen = []

    judge_correctness("What is the refund period?", "14 days", "14 days", lambda m: seen.append(m) or "CORRECT")

    text = " ".join(part["content"] for part in seen[0])

    assert "What is the refund period?" in text and "Expected answer: 14 days" in text


# ----------------------------- RAG answer eval ----------------------------

def test_parse_qa_cases():

    cases = parse_qa_cases(
        "Refund period? | 4 | 14 days\nLeave? | 1,5\nbroken line\nno page | x\n | 3 | ref"
    )

    assert cases == [
        {"question": "Refund period?", "pages": {4}, "reference": "14 days"},
        {"question": "Leave?", "pages": {1, 5}, "reference": ""},
    ]


def test_evaluate_rag_answers_end_to_end_with_fakes():

    retriever = build_retriever()

    cases = [
        {"question": "refund return money", "pages": {4}, "reference": "14 days"},
        {"question": "vacation allowance", "pages": {1}, "reference": ""},
    ]

    def judge(messages):

        system = messages[0]["content"]

        if "SUPPORTED" in system:
            return "SUPPORTED"
        if "CORRECT" in system:
            return "INCORRECT"
        return "4"

    table, summary = evaluate_rag_answers(
        cases,
        retrieve_fn=lambda q, k: retriever.search(q, top_k=k),
        answer_fn=lambda q, chunks: "Refunds take 14 days (page 4).",
        judge=judge,
        k=2,
    )

    assert list(table["Question"]) == [c["question"] for c in cases]
    assert summary["Right page found"] == 1.0
    assert summary["Faithfulness"] == 1.0
    assert summary["Relevance"] == 0.75
    assert summary["Correctness"] == 0.0                 # only the first case has a reference
    assert table["Correctness"].isna().tolist() == [False, True]


def test_no_retrieved_chunks_means_faithfulness_is_not_scored():

    class Nothing:
        def search(self, q, top_k=4):
            return []

    table, summary = evaluate_rag_answers(
        [{"question": "q", "pages": {1}, "reference": ""}],
        retrieve_fn=lambda q, k: [], answer_fn=lambda q, c: "I do not know.",
        judge=lambda m: "5",
    )

    assert summary["Faithfulness"] is None and summary["Right page found"] == 0.0


# ------------------------------- agent eval -------------------------------

@pytest.fixture
def df():

    return pd.DataFrame({"a": range(30), "b": [x * 2 for x in range(30)], "c": ["x", "y", "z"] * 10})


def _runner(df, responses_per_question):

    def run(question, thread_id):

        model = ScriptedChatModel(responses=list(responses_per_question[question]), seen=[])

        graph = build_agent(model, build_tools(df), InMemorySaver(), approval_tools=frozenset())

        return run_agent(graph, question, thread_id)

    return run


def test_agent_passes_when_it_uses_the_expected_tools(df):

    run = _runner(df, {
        "overview?": [tool_call("dataset_overview"), AIMessage(content="30 rows")],
        "hi": [AIMessage(content="Hello! I can analyse your data.")],
    })

    table, rate = evaluate_agent(run, [
        {"question": "overview?", "expected_tools": ["dataset_overview"], "must_contain": ["30 rows"]},
        {"question": "hi", "expected_tools": [], "forbidden_tools": ["train_models"]},
    ])

    assert rate == 1.0 and table["Passed"].all()


def test_agent_fails_on_wrong_tool_forbidden_tool_or_missing_text(df):

    run = _runner(df, {
        "q1": [tool_call("column_details", {"column": "a"}), AIMessage(content="done")],
        "q2": [tool_call("train_models", {"target": "c"}), AIMessage(content="trained")],
        "q3": [AIMessage(content="nothing useful")],
    })

    table, rate = evaluate_agent(run, [
        {"question": "q1", "expected_tools": ["dataset_overview"]},
        {"question": "q2", "expected_tools": [], "forbidden_tools": ["train_models"]},
        {"question": "q3", "expected_tools": [], "must_contain": ["rows"]},
    ])

    assert rate == 0.0
    assert list(table[["Tools OK", "Answer OK"]].iloc[0]) == [False, True]
    assert table["Tools OK"].iloc[1] == False                       # noqa: E712
    assert table["Answer OK"].iloc[2] == False                      # noqa: E712


def test_a_tool_waiting_for_approval_still_counts_as_chosen(df):

    def run(question, thread_id):

        model = ScriptedChatModel(responses=[tool_call("train_models", {"target": "c"})], seen=[])

        return run_agent(build_agent(model, build_tools(df), InMemorySaver()), question, thread_id)

    table, rate = evaluate_agent(run, [{"question": "train", "expected_tools": ["train_models"]}])

    assert rate == 1.0


def test_default_cases_add_training_questions_only_with_a_target():

    assert all("train_models" not in c["expected_tools"] for c in default_cases())
    assert any("train_models" in c["expected_tools"] for c in default_cases("Churn"))


def test_each_evaluated_question_gets_its_own_thread(df):

    threads = []

    def run(question, thread_id):

        threads.append(thread_id)

        return run_agent(
            build_agent(ScriptedChatModel(responses=[AIMessage(content="ok")], seen=[]), build_tools(df), InMemorySaver()),
            question, thread_id,
        )

    evaluate_agent(run, [{"question": "a"}, {"question": "b"}])

    assert len(set(threads)) == 2


# ---------------------------------- CLIs ----------------------------------

def test_cli_parsers():

    from evals.run_agent_eval import build_parser as agent_parser
    from evals.run_rag_eval import build_parser as rag_parser

    assert agent_parser().parse_args(["d.csv", "--target", "Churn"]).target == "Churn"
    assert rag_parser().parse_args(["a.pdf", "cases.txt", "-k", "3"]).k == 3


# ------------------------------- the RAG page ----------------------------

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


def test_rag_page_runs_the_answer_evaluation(monkeypatch):

    import app.rag_chat as page

    monkeypatch.setattr(page, "ask_with_context", lambda q, chunks, **kw: "Refunds take 14 days (page 4).")
    monkeypatch.setattr(page, "_judge", lambda m: "SUPPORTED" if "SUPPORTED" in m[0]["content"] else "4")

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.text_area[1].set_value("refund return money | 4").run()

    [b for b in at.button if b.label == "Run answer evaluation"][0].click().run()

    assert not at.exception

    table = next(d.value for d in at.dataframe if "Question" in d.value.columns)

    assert list(table["Question"]) == ["refund return money"]
    assert table["Faithfulness"].iloc[0] == 1.0


def test_rag_page_asks_for_at_least_one_valid_case(monkeypatch):

    at = AppTest.from_function(_page, default_timeout=60).run()

    at.text_area[1].set_value("not a valid line").run()

    [b for b in at.button if b.label == "Run answer evaluation"][0].click().run()

    assert any("at least one line" in w.value for w in at.warning)
