import pytest

from app.rag_eval import compare_modes, evaluate_retrieval, parse_cases, score_case
from app.rag_query import rewrite_query
from tests.rag_fixtures import build_retriever

HISTORY = [
    {"role": "user", "content": "Explain the refund policy."},
    {"role": "assistant", "content": "Refunds take 14 days (page 4)."},
]


# ------------------------------ rewriting -------------------------------

def test_no_history_means_no_llm_call():

    def boom(messages):
        raise AssertionError("must not be called")

    assert rewrite_query("What is the refund period?", [], boom) == "What is the refund period?"


def test_follow_up_is_rewritten_using_the_history():

    seen = {}

    def fake_llm(messages):
        seen["text"] = messages[-1]["content"]
        return '"refund policy for international orders"'

    result = rewrite_query("What about international orders?", HISTORY, fake_llm)

    assert result == "refund policy for international orders"
    assert "Explain the refund policy" in seen["text"]


def test_rewriting_failures_fall_back_to_the_original_question():

    def fails(messages):
        raise RuntimeError("rate limit")

    assert rewrite_query("and abroad?", HISTORY, fails) == "and abroad?"
    assert rewrite_query("and abroad?", HISTORY, lambda m: "") == "and abroad?"
    assert rewrite_query("and abroad?", HISTORY, lambda m: "x" * 1000) == "and abroad?"


# ------------------------------ evaluation ------------------------------

def test_parse_cases_reads_question_and_pages_and_skips_bad_lines():

    cases = parse_cases("Refund period? | 4\nLeave sections | 1, 5\nno pipe here\n | 3\nbad | x")

    assert cases == [
        {"question": "Refund period?", "pages": {4}},
        {"question": "Leave sections", "pages": {1, 5}},
    ]


def test_score_case_metrics():

    chunks = [{"page": 9}, {"page": 4}, {"page": 1}, {"page": 4}]

    scores = score_case(chunks, {4, 5})

    assert scores["hit"] == 1.0
    assert scores["mrr"] == pytest.approx(0.5)            # first relevant at rank 2
    assert scores["precision"] == pytest.approx(0.5)      # 2 of 4 chunks relevant
    assert scores["recall"] == pytest.approx(0.5)         # page 4 found, page 5 not


def test_score_case_with_nothing_retrieved():

    assert score_case([], {1}) == {"hit": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0}


def test_hybrid_beats_keyword_only_on_a_mix_of_meaning_and_exact_questions():

    retriever = build_retriever()

    cases = [
        {"question": "vacation allowance", "pages": {1}},     # meaning, no shared words
        {"question": "EMP1024", "pages": {3}},                # exact code
        {"question": "return money back", "pages": {4}},      # meaning
    ]

    table = compare_modes(retriever, cases, k=2).set_index("Method")

    assert table.loc["Hybrid (vector + keyword)", "Hit@K"] == 1.0
    assert table.loc["Keyword only (BM25)", "Hit@K"] < 1.0
    assert table.loc["Hybrid (vector + keyword)", "MRR"] > table.loc["Keyword only (BM25)", "MRR"]
    assert list(table.index) == ["Vector only", "Keyword only (BM25)", "Hybrid (vector + keyword)"]


def test_reranker_row_appears_only_when_asked_and_available():

    cases = [{"question": "days", "pages": {1}}]

    with_reranker = build_retriever(lambda q, t: [0.0] * len(t))

    assert "Hybrid + reranker" in list(compare_modes(with_reranker, cases, include_reranker=True)["Method"])
    assert "Hybrid + reranker" not in list(compare_modes(with_reranker, cases)["Method"])
    assert "Hybrid + reranker" not in list(compare_modes(build_retriever(), cases, include_reranker=True)["Method"])


def test_evaluate_with_no_cases_is_safe():

    assert evaluate_retrieval(lambda q, k: [], [])["Questions"] == 0
