"""Guardrails inside the agent's tools: personal data must never reach the model."""

import pandas as pd
import pytest

from app.agent_toolkit import build_tools


@pytest.fixture
def people():

    return pd.DataFrame({
        "Customer Name": ["Anita Rao", "Ravi Kumar", "Meena Iyer"] * 10,
        "Email": [f"user{i}@example.com" for i in range(30)],
        "Notes": ["call me on 9876543210"] * 30,
        "Age": range(20, 50),
        "City": ["Delhi", "Mumbai", "Chennai"] * 10,
    })


def _run(tools, name, **args):

    return next(t for t in tools if t.name == name).invoke(args)


def test_overview_lists_pii_columns_without_showing_values(people):

    text = _run(build_tools(people), "dataset_overview")

    assert "personal data" in text
    assert "Email (EMAIL)" in text and "Customer Name (PERSON_NAME)" in text
    assert "user1@example.com" not in text


def test_column_details_hides_values_of_personal_columns(people):

    text = _run(build_tools(people), "column_details", column="Email")

    assert "personal data" in text
    assert "@example.com" not in text
    assert "unique: 30" in text


def test_column_details_still_works_for_normal_columns(people):

    assert "Delhi" in _run(build_tools(people), "column_details", column="City")


def test_values_hidden_even_inside_a_text_column(people):

    text = _run(build_tools(people), "column_details", column="Notes")

    assert "9876543210" not in text


def test_every_tool_output_is_scanned_for_leftover_pii():

    df = pd.DataFrame({"mystery": ["x"] * 25, "Age": range(25)})

    # A column NAME can carry personal data too (e.g. a header that is an email)
    df = df.rename(columns={"mystery": "contact me at boss@corp.com"})

    text = _run(build_tools(df), "dataset_overview")

    assert "boss@corp.com" not in text
    assert "[EMAIL]" in text


def test_pdf_search_results_are_masked(people):

    tools = build_tools(people, rag_search=lambda q: "[page 2] Contact finance at cfo@corp.com")

    text = _run(tools, "search_pdf", question="who to contact")

    assert "cfo@corp.com" not in text and "[EMAIL]" in text
