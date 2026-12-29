from app.rag_bm25 import BM25Index, tokenize

TEXTS = [
    "The refund period is 14 days.",
    "Employee ID EMP1024 works in finance.",
    "Leave policy: 20 days of paid leave.",
]


def test_tokenize_lowercases_and_drops_common_words():

    assert tokenize("What is the Refund Period?") == ["refund", "period"]


def test_exact_code_is_found_first():

    index = BM25Index(TEXTS)

    assert index.search("EMP1024")[0][0] == 1


def test_documents_without_any_query_word_are_not_returned():

    index = BM25Index(TEXTS)

    assert index.search("vacation") == []


def test_rare_words_count_more_than_common_ones():

    index = BM25Index(TEXTS)

    # "days" is in two documents, "refund" in one: the refund query favours doc 0
    assert index.search("refund days")[0][0] == 0


def test_allowed_restricts_the_search():

    index = BM25Index(TEXTS)

    assert [i for i, _ in index.search("days", allowed={2})] == [2]


def test_empty_inputs_are_safe():

    assert BM25Index([]).search("anything") == []
    assert BM25Index(TEXTS).search("") == []
