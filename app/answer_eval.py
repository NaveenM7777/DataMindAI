"""
Answer-quality evaluation with an LLM as the judge (Module 11A idea).

For each test question we:
  1. retrieve passages, 2. generate an answer, 3. let a judge model grade it on
       Faithfulness  is every claim supported by the retrieved passages? (no hallucination)
       Relevance     does the answer address the question? (1-5, shown as 0-1)
       Correctness   does it match the reference answer? (only if you gave one)

`judge(messages) -> str` is any function that calls an LLM, so everything here
can be tested with a fake judge. Judges can be wrong or biased: treat the
scores as a signal, not a guarantee.
"""

import re

import pandas as pd

MAX_CONTEXT_CHARS = 6000


def _ask(judge, system, user):

    return str(judge([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])).strip().upper()


def judge_faithfulness(answer, context, judge):
    """1.0 if every claim is supported by the context, 0.0 if not, None if unclear."""

    verdict = _ask(
        judge,
        "You check answers against source text. Reply with ONE word: SUPPORTED if every "
        "claim in the ANSWER is backed by the CONTEXT, otherwise UNSUPPORTED.",
        f"CONTEXT:\n{context[:MAX_CONTEXT_CHARS]}\n\nANSWER:\n{answer}",
    )

    if "UNSUPPORTED" in verdict:

        return 0.0

    return 1.0 if "SUPPORTED" in verdict else None


def judge_correctness(question, answer, reference, judge):
    """1.0 if the answer means the same as the reference answer, else 0.0 (None if unclear)."""

    verdict = _ask(
        judge,
        "You are an expert evaluator. Compare the predicted answer with the expected "
        "answer. Focus on meaning, not exact wording. Reply with ONE word: CORRECT or INCORRECT.",
        f"Question: {question}\nExpected answer: {reference}\nPredicted answer: {answer}",
    )

    if "INCORRECT" in verdict:

        return 0.0

    return 1.0 if "CORRECT" in verdict else None


def judge_relevance(question, answer, judge):
    """How well the answer addresses the question: 1 (not at all) to 5 (fully), scaled to 0-1."""

    verdict = _ask(
        judge,
        "Rate how well the ANSWER addresses the QUESTION from 1 (not at all) to 5 (fully). "
        "Reply with a single digit.",
        f"QUESTION: {question}\nANSWER: {answer}",
    )

    match = re.search(r"[1-5]", verdict)

    return (int(match.group()) - 1) / 4 if match else None


def parse_qa_cases(text):
    """
    Lines like:  What is the refund period? | 4 | 14 days
    (the reference answer is optional). Returns [{"question", "pages", "reference"}].
    """

    cases = []

    for line in str(text).splitlines():

        parts = [p.strip() for p in line.split("|", 2)]

        if len(parts) < 2 or not parts[0]:

            continue

        pages = {int(p) for p in re.findall(r"\d+", parts[1])}

        if not pages:

            continue

        cases.append({
            "question": parts[0],
            "pages": pages,
            "reference": parts[2] if len(parts) == 3 and parts[2] else "",
        })

    return cases


def evaluate_rag_answers(cases, retrieve_fn, answer_fn, judge, k=4):
    """
    retrieve_fn(question, k) -> chunks      answer_fn(question, chunks) -> str
    Returns (table, summary): one row per question and the average of each metric.
    """

    rows = []

    for case in cases:

        chunks = retrieve_fn(case["question"], k)

        answer = answer_fn(case["question"], chunks)

        context = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in chunks)

        row = {
            "Question": case["question"],
            "Answer": answer,
            "Right page found": float(any(c["page"] in case["pages"] for c in chunks)),
            "Faithfulness": judge_faithfulness(answer, context, judge) if chunks else None,
            "Relevance": judge_relevance(case["question"], answer, judge),
            "Correctness": (
                judge_correctness(case["question"], answer, case["reference"], judge)
                if case.get("reference") else None
            ),
        }

        rows.append(row)

    table = pd.DataFrame(rows)

    metrics = ["Right page found", "Faithfulness", "Relevance", "Correctness"]

    summary = {m: (float(table[m].mean()) if not table.empty and table[m].notna().any() else None) for m in metrics}

    return table, summary
