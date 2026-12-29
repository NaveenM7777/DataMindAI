"""
Retrieval evaluation (Module 6 metrics, no Streamlit code).

A test case is a question plus the page(s) that contain the answer. A
retrieved chunk counts as relevant if its page is one of those pages.

Metrics (for the top K chunks):
  Hit@K        did we retrieve at least one relevant chunk?
  Precision@K  what share of the retrieved chunks is relevant?
  Recall@K     what share of the relevant PAGES did we find?
  MRR          1 / rank of the first relevant chunk (0 if none)
"""

import pandas as pd


def parse_cases(text):
    """
    Lines like:   What is the refund period? | 3
                  Which sections cover leave? | 2,5
    Returns [{"question": str, "pages": {int, ...}}, ...]; bad lines are skipped.
    """

    cases = []

    for line in str(text).splitlines():

        if "|" not in line:

            continue

        question, _, pages_text = line.rpartition("|")

        pages = set()

        for part in pages_text.split(","):

            part = part.strip()

            if part.isdigit():

                pages.add(int(part))

        if question.strip() and pages:

            cases.append({"question": question.strip(), "pages": pages})

    return cases


def score_case(retrieved, relevant_pages):
    """Metrics for one question. `retrieved` = chunks (dicts with 'page'), best first."""

    pages_in_order = [chunk["page"] for chunk in retrieved]

    relevant_flags = [page in relevant_pages for page in pages_in_order]

    k = len(retrieved)

    first_hit = next((i for i, flag in enumerate(relevant_flags, start=1) if flag), None)

    found_pages = {p for p, flag in zip(pages_in_order, relevant_flags) if flag}

    return {
        "hit": 1.0 if any(relevant_flags) else 0.0,
        "precision": (sum(relevant_flags) / k) if k else 0.0,
        "recall": len(found_pages) / len(relevant_pages) if relevant_pages else 0.0,
        "mrr": (1.0 / first_hit) if first_hit else 0.0,
    }


def evaluate_retrieval(search_fn, cases, k=4):
    """Average metrics over all cases. search_fn(question, k) -> chunks."""

    if not cases:

        return {"Hit@K": 0.0, "Precision@K": 0.0, "Recall@K": 0.0, "MRR": 0.0, "Questions": 0}

    totals = {"hit": 0.0, "precision": 0.0, "recall": 0.0, "mrr": 0.0}

    for case in cases:

        scores = score_case(search_fn(case["question"], k), case["pages"])

        for key in totals:

            totals[key] += scores[key]

    n = len(cases)

    return {
        "Hit@K": totals["hit"] / n,
        "Precision@K": totals["precision"] / n,
        "Recall@K": totals["recall"] / n,
        "MRR": totals["mrr"] / n,
        "Questions": n,
    }


def compare_modes(retriever, cases, k=4, include_reranker=False):
    """One row per retrieval method, so the effect of hybrid search is visible."""

    methods = [
        ("Vector only", dict(mode="vector")),
        ("Keyword only (BM25)", dict(mode="keyword")),
        ("Hybrid (vector + keyword)", dict(mode="hybrid")),
    ]

    if include_reranker and retriever.reranker is not None:

        methods.append(("Hybrid + reranker", dict(mode="hybrid", use_reranker=True)))

    rows = []

    for name, options in methods:

        metrics = evaluate_retrieval(
            lambda question, kk, o=options: retriever.search(question, top_k=kk, **o),
            cases,
            k,
        )

        rows.append({"Method": name, **metrics})

    return pd.DataFrame(rows)
