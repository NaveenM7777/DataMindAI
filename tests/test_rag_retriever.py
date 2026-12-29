import pytest

from app.rag_retriever import reciprocal_rank_fusion
from tests.rag_fixtures import build_retriever


def test_rrf_rewards_items_ranked_high_in_both_lists():

    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "a", "d"]])

    assert [item for item, _ in fused][:2] == ["a", "c"]
    assert fused[0][1] > fused[1][1] > fused[2][1]


def test_rrf_handles_a_single_or_empty_list():

    assert [i for i, _ in reciprocal_rank_fusion([["x", "y"]])] == ["x", "y"]
    assert reciprocal_rank_fusion([]) == []


def test_vector_search_understands_meaning_without_shared_words():

    results = build_retriever().search("vacation allowance", top_k=1, mode="vector")

    assert results[0]["page"] == 1


def test_keyword_search_misses_when_no_word_matches_but_finds_exact_codes():

    retriever = build_retriever()

    assert retriever.search("vacation allowance", mode="keyword") == []
    assert retriever.search("EMP1024", top_k=1, mode="keyword")[0]["page"] == 3


def test_hybrid_gets_both_the_meaning_query_and_the_exact_code_query():

    retriever = build_retriever()

    assert retriever.search("vacation allowance", top_k=2)[0]["page"] == 1
    assert 3 in [c["page"] for c in retriever.search("EMP1024", top_k=2)]


def test_results_say_how_each_chunk_was_found():

    result = build_retriever().search("manager approval leave", top_k=3)[0]

    assert set(result["matched_by"]) <= {"vector", "keyword"}
    assert result["score"] > 0
    assert {"chunk_id", "page", "text"} <= set(result)


def test_page_filter_only_returns_those_pages():

    results = build_retriever().search("days", top_k=5, pages=[2, 4])

    assert {c["page"] for c in results} <= {2, 4}
    assert results


def test_reranker_can_reorder_the_shortlist():

    def prefers_insurance(query, texts):

        return [1.0 if "insurance" in t else 0.0 for t in texts]

    retriever = build_retriever(reranker=prefers_insurance)

    plain = retriever.search("days", top_k=3)
    reranked = retriever.search("days", top_k=3, use_reranker=True)

    assert plain[0]["page"] != 5
    assert reranked[0]["page"] == 5
    assert "rerank_score" in reranked[0]


def test_reranker_is_ignored_when_not_requested_or_missing():

    assert "rerank_score" not in build_retriever(lambda q, t: [0] * len(t)).search("days")[0]
    assert "rerank_score" not in build_retriever().search("days", use_reranker=True)[0]


def test_bad_mode_and_empty_query():

    retriever = build_retriever()

    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")

    assert retriever.search("   ") == []
