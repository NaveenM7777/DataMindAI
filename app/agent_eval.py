"""
Agent evaluation: does the agent pick the right tools?

A test case says which tools the agent should (and should not) use for a
question, and optionally text that must appear in the answer. Running the same
cases after every change tells you if the agent got better or worse.
"""

import uuid

import pandas as pd


def default_cases(target=None):
    """A starter set of golden questions. `target` is a column name for the training cases."""

    cases = [
        {"question": "Give me an overview of this dataset.", "expected_tools": ["dataset_overview"]},
        {"question": "Which numeric columns are most correlated?", "expected_tools": ["top_correlations"]},
        {"question": "Hello, what can you do?", "expected_tools": [], "forbidden_tools": ["train_models"]},
    ]

    if target:

        cases += [
            {"question": f"Is there any data leakage if I predict {target}?",
             "expected_tools": ["check_target_leakage"]},
            {"question": f"Train a quick model for {target}.",
             "expected_tools": ["train_models"]},
        ]

    return cases


def evaluate_agent(run_fn, cases):
    """
    run_fn(question, thread_id) -> AgentResult  (use a new thread per question)
    A case passes when: no error, all expected tools were used, no forbidden tool
    was used and every `must_contain` text is in the answer.
    A tool that needed approval counts as used (it was requested).
    """

    rows = []

    for case in cases:

        result = run_fn(case["question"], uuid.uuid4().hex)

        used = [s["tool"] for s in result.steps] + [c["name"] for c in result.pending]

        expected = set(case.get("expected_tools", []))
        forbidden = set(case.get("forbidden_tools", []))

        tools_ok = expected <= set(used) and not (forbidden & set(used))

        text_ok = all(t.lower() in result.answer.lower() for t in case.get("must_contain", []))

        if result.awaiting_approval:

            text_ok = True        # the answer comes after the user decides

        rows.append({
            "Question": case["question"],
            "Tools used": ", ".join(used) or "(none)",
            "Expected": ", ".join(sorted(expected)) or "(none)",
            "Tools OK": tools_ok,
            "Answer OK": text_ok,
            "No error": not result.error,
            "Passed": tools_ok and text_ok and not result.error,
        })

    table = pd.DataFrame(rows)

    pass_rate = float(table["Passed"].mean()) if not table.empty else 0.0

    return table, pass_rate
