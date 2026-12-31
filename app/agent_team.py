"""
Analyst team: several specialised agents working together (multi-agent).

    question -> planner -> explorer / modeler (one step at a time) -> reporter -> report

 * planner   turns the question into 1-4 steps and assigns each to an agent
 * explorer  agent with read-only data tools (overview, columns, correlations, leakage)
 * modeler   agent that checks leakage and trains models (a person approves first)
 * reporter  writes the final report from the findings, using only those facts

Each specialist is a small LangGraph agent with ONLY the tools it needs
(least privilege). The team is itself a LangGraph graph with a checkpointer,
so it can pause for approval and resume.
"""

import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from app.agent_graph import build_agent, run_agent
from app.model_compare import comparison_text

EXPLORER_TOOLS = {"dataset_overview", "column_details", "top_correlations", "check_target_leakage",
                  "find_outliers"}
MODELER_TOOLS = {"check_target_leakage", "train_models", "predict_with_trained_model"}
AGENTS = ("explorer", "modeler")
MAX_STEPS = 4

# one tool round is 3 graph steps (agent, approval, tools): 30 allows about 9 rounds
SPECIALIST_RECURSION_LIMIT = 30

PLANNER_PROMPT = """You plan the work of a data-analysis team for the user's request.
Team members:
- explorer: looks at the data (overview, columns, missing values, outliers, correlations, leakage)
- modeler: checks leakage and trains a quick model for a target column

Reply with ONLY a JSON list of at most 4 steps, like:
[{"agent": "explorer", "task": "Give an overview of the dataset"},
 {"agent": "modeler", "task": "Train a quick model for <target column> and compare with the baseline"}]
Use the exact column names from the request. Use "modeler" only if a model is needed."""

REPORTER_PROMPT = """You write the final report for a data-analysis request.
Use ONLY the findings provided. Never invent numbers or columns.
Format: a short Summary, Key findings, Model results (only if a model was trained),
Limitations and cautions (leakage, weak models, failed or skipped steps) and Suggested next steps. Be concise."""


class TeamState(TypedDict, total=False):

    question: str
    plan: list
    step: int
    findings: list
    report: str
    report_error: str


@dataclass
class TeamResult:

    report: str = ""
    plan: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    pending: list = field(default_factory=list)     # modeling step waiting for approval
    error: str = ""
    report_error: str = ""

    @property
    def awaiting_approval(self):

        return bool(self.pending)


def default_plan():

    return [{"agent": "explorer", "task": "Give an overview of the dataset and its strongest correlations"}]


def parse_plan(text):
    """Turn the planner's reply into a clean plan. Falls back to a safe default."""

    match = re.search(r"\[.*\]", str(text), re.S)

    try:

        raw = json.loads(match.group()) if match else []

    except (ValueError, AttributeError):

        raw = []

    plan = []

    for item in raw if isinstance(raw, list) else []:

        if (
            isinstance(item, dict)
            and item.get("agent") in AGENTS
            and str(item.get("task", "")).strip()
        ):

            plan.append({"agent": item["agent"], "task": str(item["task"]).strip()[:300]})

    return plan[:MAX_STEPS] or default_plan()


def _findings_text(findings):

    parts = []

    for number, finding in enumerate(findings, start=1):

        tools = ", ".join(s["tool"] for s in finding["steps"]) or "no tools"

        text = (
            f"Step {number} ({finding['agent']}): {finding['task']}\n"
            f"Status: {finding['status']}. Tools used: {tools}.\n{finding['result']}"
        )

        # the measured results themselves, not only the modeler's summary of them
        for comparison in finding.get("comparisons", []):

            text += "\n\nMEASURED RESULTS:\n" + comparison_text(comparison)

        parts.append(text)

    return "\n\n".join(parts)


def build_team(llm, tools, checkpointer=None, fallbacks=(), callbacks=None, retries=3):
    """Compile the analyst team graph."""

    def pick(names):

        return [t for t in tools if t.name in names]

    def specialist(names):

        return build_agent(
            llm, pick(names), InMemorySaver(),
            approval_tools=frozenset(),          # the team asks once, at the modeler step
            fallbacks=fallbacks, retries=retries,
        )

    comparison_log = next(
        (t.metadata["comparison_log"] for t in tools
         if t.name == "train_models" and t.metadata and "comparison_log" in t.metadata),
        None,
    )

    explorer = specialist(EXPLORER_TOOLS)
    modeler = specialist(MODELER_TOOLS)

    def ask_specialist(graph, task, question):

        prompt = f"Overall request: {question}\nYour task: {task}"

        return run_agent(graph, prompt, uuid.uuid4().hex, recursion_limit=SPECIALIST_RECURSION_LIMIT, callbacks=callbacks)

    def finding_from(agent, task, result):

        return {
            "agent": agent,
            "task": task,
            "status": "failed" if result.error else "done",
            "result": result.error or result.answer,
            "steps": result.steps,
        }

    def planner_node(state: TeamState):

        reply = llm.invoke([SystemMessage(PLANNER_PROMPT), HumanMessage(state["question"])])

        return {"plan": parse_plan(reply.content), "step": 0, "findings": []}

    def dispatch(state: TeamState) -> Literal["explorer", "modeler", "reporter"]:

        if state["step"] >= len(state["plan"]):

            return "reporter"

        return state["plan"][state["step"]]["agent"]

    def explorer_node(state: TeamState):

        task = state["plan"][state["step"]]["task"]

        result = ask_specialist(explorer, task, state["question"])

        return {
            "findings": state["findings"] + [finding_from("explorer", task, result)],
            "step": state["step"] + 1,
        }

    def modeler_node(state: TeamState):

        task = state["plan"][state["step"]]["task"]

        decision = interrupt({"type": "approval", "tools": [{"name": "modeler", "args": {"task": task}}]})

        if not decision.get("approved"):

            finding = {
                "agent": "modeler", "task": task, "status": "skipped",
                "result": "The user did not approve this modeling step, so no model was trained.",
                "steps": [],
            }

        else:

            before = len(comparison_log) if comparison_log is not None else 0

            finding = finding_from("modeler", task, ask_specialist(modeler, task, state["question"]))

            if comparison_log is not None:

                latest = {c["target"]: c for c in comparison_log[before:]}
                finding["comparisons"] = list(latest.values())

                if not latest:

                    finding["status"] = "failed"
                    finding["result"] += "\n\nNo model was trained in this step."

        return {"findings": state["findings"] + [finding], "step": state["step"] + 1}

    def reporter_node(state: TeamState):

        findings = _findings_text(state["findings"])

        try:

            reply = llm.invoke([
                SystemMessage(REPORTER_PROMPT),
                HumanMessage(f"Request: {state['question']}\n\nFindings:\n{findings}"),
            ])

        except Exception as error:

            # keep the other agents' work: show it as it is, clearly labelled
            return {
                "report": "The reporter could not write a summary. Raw findings:\n\n" + findings,
                "report_error": str(error)[:200],
            }

        return {"report": str(reply.content), "report_error": ""}

    builder = StateGraph(TeamState)

    builder.add_node("planner", planner_node)
    builder.add_node("explorer", explorer_node)
    builder.add_node("modeler", modeler_node)
    builder.add_node("reporter", reporter_node)

    builder.add_edge(START, "planner")

    for node in ("planner", "explorer", "modeler"):

        builder.add_conditional_edges(node, dispatch, ["explorer", "modeler", "reporter"])

    builder.add_edge("reporter", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


def _result(graph, config, state):

    snapshot = graph.get_state(config)

    values = snapshot.values

    if snapshot.next and snapshot.interrupts:

        return TeamResult(
            plan=values.get("plan", []),
            findings=values.get("findings", []),
            pending=snapshot.interrupts[0].value["tools"],
        )

    return TeamResult(
        report=values.get("report", ""),
        report_error=values.get("report_error", ""),
        plan=values.get("plan", []),
        findings=values.get("findings", []),
    )


def _partial(graph, config, message):
    """A failed run still returns whatever the agents had already finished."""

    try:

        values = graph.get_state(config).values

    except Exception:

        values = {}

    return TeamResult(plan=values.get("plan", []), findings=values.get("findings", []), error=message)


def _invoke(graph, payload, thread_id, recursion_limit, callbacks, on_progress=None):

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}

    if callbacks:

        config["callbacks"] = callbacks

    try:

        if on_progress:

            for state in graph.stream(payload, config, stream_mode="values"):

                on_progress(state)

        else:

            graph.invoke(payload, config)

        return _result(graph, config, None)

    except GraphRecursionError:

        return _partial(graph, config, "The team took too many steps without finishing.")

    except Exception as error:

        text = str(error)

        if "rate" in text.lower() and "limit" in text.lower():

            return _partial(graph, config, "The Groq rate limit was reached. Wait a minute and try again.")

        return _partial(graph, config, f"The team hit an error: {text[:300]}")


def run_team(graph, question, thread_id, recursion_limit=30, callbacks=None, on_progress=None):
    """Start the team on a question. Never raises."""

    payload = {"question": question, "plan": [], "step": 0, "findings": [], "report": "",
               "report_error": ""}

    return _invoke(graph, payload, thread_id, recursion_limit, callbacks, on_progress)


def resume_team(graph, thread_id, approved, recursion_limit=30, callbacks=None, on_progress=None):
    """Continue after the user approved or rejected the modeling step."""

    return _invoke(graph, Command(resume={"approved": bool(approved)}), thread_id, recursion_limit,
                   callbacks, on_progress)


def agent_statuses(plan, findings, report="", report_error="", waiting=False, error="", running=False):
    """One honest status per agent, worked out from what has actually happened."""

    statuses = {"planner": "Completed" if plan else ("Failed" if error else "Running" if running else "Pending")}

    next_agent = plan[len(findings)]["agent"] if len(findings) < len(plan) else None

    for agent in AGENTS:

        planned = sum(step["agent"] == agent for step in plan)
        mine = [f["status"] for f in findings if f["agent"] == agent]

        if plan and not planned:
            status = "Not needed"
        elif "failed" in mine:
            status = "Failed"
        elif waiting and next_agent == agent:
            status = "Waiting for Approval"
        elif running and next_agent == agent:
            status = "Running"
        elif planned and len(mine) == planned:
            status = "Rejected" if all(m == "skipped" for m in mine) else "Completed"
        elif error and next_agent == agent:
            status = "Failed"
        else:
            status = "Pending"

        statuses[agent] = status

    if report_error or (error and plan and next_agent is None):
        statuses["reporter"] = "Failed"
    elif report:
        statuses["reporter"] = "Completed"
    else:
        statuses["reporter"] = "Running" if running and plan and next_agent is None else "Pending"

    return statuses
