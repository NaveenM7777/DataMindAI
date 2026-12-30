"""
Run the agent's golden questions against the REAL model (needs GROQ_API_KEY).

    python -m evals.run_agent_eval data.csv --target Churn
"""

import argparse

import pandas as pd
from langgraph.checkpoint.memory import InMemorySaver

from app.agent_eval import default_cases, evaluate_agent
from app.agent_graph import build_agent, run_agent
from app.agent_toolkit import build_tools
from app.llm_client import get_chat_model, get_fallback_chat_models


def build_parser():

    parser = argparse.ArgumentParser(description="Evaluate the DataMind AI agent")
    parser.add_argument("csv", help="dataset to give the agent")
    parser.add_argument("--target", help="a target column, to include the training / leakage questions")

    return parser


def main(argv=None):

    args = build_parser().parse_args(argv)

    df = pd.read_csv(args.csv)

    graph = build_agent(
        get_chat_model(), build_tools(df), InMemorySaver(),
        approval_tools=frozenset(),                      # let training run without asking
        fallbacks=get_fallback_chat_models(),
    )

    table, rate = evaluate_agent(lambda q, thread: run_agent(graph, q, thread), default_cases(args.target))

    print(table.to_string(index=False))
    print(f"\nPass rate: {rate:.0%}")

    return rate


if __name__ == "__main__":

    main()
