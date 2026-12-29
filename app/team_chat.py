"""
Analyst Team page: planner, explorer, modeler and reporter agents working together.
"""

import json
import uuid

import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_chat import _privacy_panel
from app.agent_team import EXPLORER_TOOLS, MODELER_TOOLS, build_team, resume_team, run_team
from app.agent_toolkit import build_tools
from app.guardrails import RateLimiter, check_user_input
from app.llm_client import get_chat_model, get_fallback_chat_models
from app.llm_gateway import UsageCallback, usage_tracker
from app.usage_panel import show_usage_panel
from config.settings import LLM_MODEL

MAX_RUNS = 3
WINDOW_SECONDS = 300

EXAMPLE = "Analyse this dataset and tell me whether <target column> can be predicted reliably."


def _show_result(result):

    if result.plan:

        st.markdown("#### Plan")

        for number, step in enumerate(result.plan, start=1):

            st.markdown(f"{number}. **{step['agent']}**: {step['task']}")

    for number, finding in enumerate(result.findings, start=1):

        icon = {"done": "✅", "skipped": "⏭️", "failed": "❌"}.get(finding["status"], "•")

        with st.expander(f"{icon} Step {number} · {finding['agent']} · {finding['task']}"):

            st.markdown(finding["result"])

            for step in finding["steps"]:

                st.markdown(f"`{step['tool']}` " + json.dumps(step["args"]))

    if result.report:

        st.markdown("#### Final report")

        st.markdown(result.report)


def show_team_chat(df):

    st.title("Analyst Team")

    st.markdown("---")

    st.caption(
        "Several specialised agents work on one request: a **planner** splits it into steps, "
        "an **explorer** studies the data, a **modeler** trains a model (you approve first) "
        "and a **reporter** writes the final report."
    )

    if "team_checkpointer" not in st.session_state:

        st.session_state["team_checkpointer"] = InMemorySaver()
        st.session_state["team_thread_id"] = uuid.uuid4().hex
        st.session_state["team_result"] = None
        st.session_state["team_rate_limiter"] = RateLimiter(MAX_RUNS, WINDOW_SECONDS)

    _privacy_panel(df)

    tools = build_tools(df, st.session_state)

    with st.expander("Who can do what"):

        st.markdown("- **explorer**: " + ", ".join(sorted(EXPLORER_TOOLS)))
        st.markdown("- **modeler**: " + ", ".join(sorted(MODELER_TOOLS)) + " (needs your approval)")
        st.markdown("- **planner** and **reporter**: no tools, they only plan and write")

    try:

        graph = build_team(
            get_chat_model(), tools, st.session_state["team_checkpointer"],
            fallbacks=get_fallback_chat_models(),
            callbacks=[UsageCallback(usage_tracker, LLM_MODEL)],
        )

        model_error = ""

    except ValueError as error:

        graph = None
        model_error = str(error)

    result = st.session_state["team_result"]

    pending = bool(result and result.awaiting_approval)

    goal = st.text_area("What should the team analyse?", key="team_goal", placeholder=EXAMPLE, height=90)

    if st.button("Run analyst team", disabled=pending):

        limiter = st.session_state["team_rate_limiter"]

        if not goal.strip():

            st.warning("Describe what you want analysed.")

        elif not limiter.allow():

            st.warning(f"Too many runs. Please wait {limiter.retry_after():.0f} seconds.")

        elif graph is None:

            st.error(model_error)

        else:

            clean, notes = check_user_input(goal)

            for note in notes:

                st.caption("🔒 " + note)

            st.session_state["team_thread_id"] = uuid.uuid4().hex

            with st.spinner("The team is working..."):

                st.session_state["team_result"] = run_team(
                    graph, clean, st.session_state["team_thread_id"],
                    callbacks=[UsageCallback(usage_tracker, LLM_MODEL)],
                )

            st.rerun()

    if result is not None:

        st.markdown("---")

        if result.error:

            st.error(result.error)

        _show_result(result)

        if pending and graph is not None:

            with st.container(border=True):

                st.markdown("### ✋ Approval needed")

                st.write("The modeler wants to train a model for this step:")

                st.code(result.pending[0]["args"]["task"])

                approve, reject = st.columns(2)

                decision = None

                if approve.button("Approve", key="team_approve", type="primary"):

                    decision = True

                if reject.button("Reject", key="team_reject"):

                    decision = False

            if decision is not None:

                with st.spinner("The team is working..."):

                    st.session_state["team_result"] = resume_team(
                        graph, st.session_state["team_thread_id"], decision,
                        callbacks=[UsageCallback(usage_tracker, LLM_MODEL)],
                    )

                st.rerun()

    st.markdown("---")

    show_usage_panel()
