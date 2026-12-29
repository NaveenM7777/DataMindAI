"""
AI Agent page (LangGraph ReAct agent with guardrails and human approval).
"""

import json
import uuid

import streamlit as st

from app.agent_memory import load_thread_history, make_checkpointer
from app.agent_graph import build_agent, resume_agent, run_agent
from app.agent_toolkit import build_tools
from app.guardrails import (
    APPROVAL_TOOLS,
    RateLimiter,
    check_user_input,
    sanitize_chunks,
    scan_dataframe_for_pii,
)
from app.llm_client import get_chat_model, get_fallback_chat_models
from app.llm_gateway import UsageCallback, usage_tracker
from app.usage_panel import show_usage_panel
from config.settings import AGENT_DB_PATH, LLM_MODEL

MAX_REQUESTS = 10          # messages ...
WINDOW_SECONDS = 120       # ... per 2 minutes, per session

EXAMPLES = [
    "Give me an overview of this dataset.",
    "Which columns are most correlated?",
    "Can I trust a model that predicts the first categorical column? Check for leakage.",
    "Train a quick model for <column name> and tell me if it beats guessing.",
]


def _rag_search(question):
    """Passages from the PDF uploaded on the RAG page (hybrid search, cleaned)."""

    retriever = st.session_state.get("rag_retriever")

    if retriever is None:

        return "No PDF has been uploaded yet. Upload one on the RAG (PDF) page first."

    chunks = sanitize_chunks(retriever.search(question, top_k=4, mode="hybrid"))

    if not chunks:

        return "Nothing relevant was found in the PDF."

    text = "\n\n".join(f"[page {c['page']}] {c['text']}" for c in chunks)

    removed = sum(c["injection_removed"] for c in chunks)

    if removed:

        text += (
            f"\n\n[Security notice: {removed} sentence(s) that looked like "
            "instructions were removed from the document text.]"
        )

    return text


def _show_steps(steps):

    if not steps:

        return

    with st.expander(f"How the agent got this answer ({len(steps)} tool call(s))"):

        for number, step in enumerate(steps, start=1):

            st.markdown(f"**{number}. `{step['tool']}`**")

            if step["args"]:

                st.code(json.dumps(step["args"], indent=2), language="json")

            st.text(step["result"])


def _privacy_panel(df):

    pii = scan_dataframe_for_pii(df, sample_rows=300)

    if pii:

        st.warning(
            "🔒 Personal data detected in: "
            + ", ".join(f"**{col}** ({'/'.join(types)})" for col, types in pii.items())
            + ". The agent never sees these values: they are hidden or replaced "
            "by tags like [EMAIL] before anything is sent to the AI."
        )

    else:

        st.caption("🔒 Privacy scan: no personal data detected in this dataset.")


def _store_result(result):
    """Save the outcome of a run: a finished answer, an error, or a pending approval."""

    if result.awaiting_approval:

        st.session_state["agent_pending"] = {"tools": result.pending, "steps": result.steps}

        return

    st.session_state["agent_pending"] = None

    content = result.error if result.error else result.answer

    st.session_state["agent_history"].append({
        "role": "assistant",
        "content": content or "(no answer)",
        "steps": result.steps,
        "error": bool(result.error),
    })


def _approval_card(graph):

    pending = st.session_state["agent_pending"]

    with st.container(border=True):

        st.markdown("### ✋ Approval needed")

        st.write("The agent wants to run:")

        for call in pending["tools"]:

            st.markdown(f"**`{call['name']}`**")

            st.code(json.dumps(call["args"], indent=2), language="json")

        st.caption("Training uses a lot of CPU, so you decide whether it runs.")

        approve, reject = st.columns(2)

        decision = None

        if approve.button("Approve", key="agent_approve", type="primary"):

            decision = True

        if reject.button("Reject", key="agent_reject"):

            decision = False

    if decision is not None:

        with st.spinner("Agent is working..."):

            result = resume_agent(
                graph, st.session_state["agent_thread_id"], decision,
                callbacks=[UsageCallback(usage_tracker, LLM_MODEL)],
            )

        _store_result(result)

        st.rerun()


def show_agent_chat(df):

    st.title("AI Agent")

    st.markdown("---")

    st.caption(
        "The agent thinks step by step: it picks a tool, reads the result, and "
        "repeats until it can answer. It remembers this conversation, so you "
        "can ask follow-up questions."
    )

    if "agent_checkpointer" not in st.session_state:

        st.session_state["agent_checkpointer"] = make_checkpointer(AGENT_DB_PATH)
        st.session_state["agent_thread_id"] = uuid.uuid4().hex
        st.session_state["agent_history"] = []
        st.session_state["agent_pending"] = None

    if st.session_state.get("agent_rate_limiter") is None:

        st.session_state["agent_rate_limiter"] = RateLimiter(MAX_REQUESTS, WINDOW_SECONDS)

    _privacy_panel(df)

    require_approval = st.checkbox(
        "Ask for my approval before running heavy tools (model training)",
        value=True,
        key="agent_require_approval",
    )

    tools = build_tools(df, st.session_state, rag_search=_rag_search)

    with st.expander("Tools the agent can use"):

        for tool in tools:

            lock = " 🔒 needs approval" if require_approval and tool.name in APPROVAL_TOOLS else ""

            st.markdown(f"**{tool.name}**{lock}: {tool.description.splitlines()[0]}")

    with st.expander("Example questions"):

        for example in EXAMPLES:

            st.markdown(f"- {example}")

    st.markdown("---")

    for turn in st.session_state["agent_history"]:

        with st.chat_message(turn["role"]):

            if turn.get("error"):

                st.error(turn["content"])

            else:

                st.markdown(turn["content"])

            if turn["role"] == "assistant":

                _show_steps(turn.get("steps"))

    try:

        graph = build_agent(
            get_chat_model(),
            tools,
            st.session_state["agent_checkpointer"],
            approval_tools=APPROVAL_TOOLS if require_approval else frozenset(),
            fallbacks=get_fallback_chat_models(),
        )

    except ValueError as error:

        graph = None
        model_error = str(error)

    else:

        model_error = ""

    st.caption(
        f"Conversation id: `{st.session_state['agent_thread_id']}` "
        + ("(saved to disk, can be resumed later)" if AGENT_DB_PATH else "(kept in memory only)")
    )

    if AGENT_DB_PATH and graph is not None:

        with st.expander("Resume a saved conversation"):

            resume_id = st.text_input("Conversation id", key="agent_resume_id")

            if st.button("Resume"):

                history = load_thread_history(graph, resume_id.strip()) if resume_id.strip() else []

                if history:

                    st.session_state["agent_thread_id"] = resume_id.strip()
                    st.session_state["agent_history"] = history
                    st.session_state["agent_pending"] = None

                    st.rerun()

                else:

                    st.warning("No saved conversation with that id.")

    pending = st.session_state.get("agent_pending")

    if pending and graph is not None:

        _approval_card(graph)

    user_request = st.chat_input("Ask the agent about your data...", disabled=bool(pending))

    if user_request:

        limiter = st.session_state["agent_rate_limiter"]

        if not limiter.allow():

            st.warning(
                f"Too many requests. Please wait {limiter.retry_after():.0f} seconds "
                "(this protects the free Groq quota)."
            )

        elif graph is None:

            st.error(model_error)

        else:

            clean_request, notes = check_user_input(user_request)

            st.session_state["agent_history"].append({"role": "user", "content": clean_request})

            with st.chat_message("user"):

                st.markdown(clean_request)

                for note in notes:

                    st.caption("🔒 " + note)

            with st.spinner("Agent is working..."):

                result = run_agent(
                    graph, clean_request, st.session_state["agent_thread_id"],
                    callbacks=[UsageCallback(usage_tracker, LLM_MODEL)],
                )

            _store_result(result)

            st.rerun()

    st.markdown("---")

    show_usage_panel()

    if st.button("Clear Agent Chat"):

        st.session_state["agent_history"] = []
        st.session_state["agent_pending"] = None
        st.session_state["agent_thread_id"] = uuid.uuid4().hex

        st.rerun()
