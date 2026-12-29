"""
DataMind AI as an MCP server (Model Context Protocol).

Any MCP client (Claude Desktop, an IDE, your own agent) can then use the same
data-analysis tools as the in-app agent: load a dataset, get an overview,
inspect columns, check correlations and leakage, and train a quick model.

Run:    python -m mcp_server.server                       (stdio, for Claude Desktop)
        python -m mcp_server.server --transport streamable-http

Security: only .csv / .xlsx files inside DATAMIND_DATA_DIR (default ./data) can
be opened, and personal data is masked in every tool result, exactly as in the app.
"""

import argparse
import os
from pathlib import Path

import pandas as pd
from mcp.server.fastmcp import FastMCP

from app.agent_toolkit import build_tools

ALLOWED_SUFFIXES = {".csv", ".xlsx", ".xls"}

DATA_DIR = Path(os.getenv("DATAMIND_DATA_DIR", "data")).resolve()

mcp = FastMCP("DataMind AI")

_state = {"df": None, "name": None}


def resolve_dataset_path(filename):
    """A dataset path inside DATA_DIR, or ValueError (blocks ../ tricks)."""

    path = (DATA_DIR / str(filename)).resolve()

    if DATA_DIR not in path.parents:

        raise ValueError("Datasets must be inside the data folder.")

    if path.suffix.lower() not in ALLOWED_SUFFIXES:

        raise ValueError("Only .csv and .xlsx files can be loaded.")

    if not path.is_file():

        raise ValueError(f"File '{filename}' not found in the data folder.")

    return path


def _run(tool_name, **arguments):

    if _state["df"] is None:

        return "No dataset loaded yet. Call load_dataset first (list_datasets shows the files)."

    tool = next(t for t in build_tools(_state["df"]) if t.name == tool_name)

    return tool.invoke(arguments)


@mcp.tool()
def list_datasets() -> str:
    """List the dataset files (.csv / .xlsx) that can be loaded."""

    if not DATA_DIR.is_dir():

        return "The data folder does not exist."

    files = sorted(p.name for p in DATA_DIR.iterdir() if p.suffix.lower() in ALLOWED_SUFFIXES)

    return "\n".join(files) if files else "No dataset files found."


@mcp.tool()
def load_dataset(filename: str) -> str:
    """Load a dataset file from the data folder. Must be called before the other tools."""

    try:

        path = resolve_dataset_path(filename)

        df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)

    except Exception as error:

        return f"Could not load the dataset: {error}"

    _state["df"] = df
    _state["name"] = path.name

    return f"Loaded {path.name}: {df.shape[0]} rows, {df.shape[1]} columns."


@mcp.tool()
def dataset_overview() -> str:
    """Rows, columns, types, missing values, ID-like and personal-data columns."""

    return _run("dataset_overview")


@mcp.tool()
def column_details(column: str) -> str:
    """Statistics for one numeric column or the most common values of a text column."""

    return _run("column_details", column=column)


@mcp.tool()
def top_correlations(n: int = 5) -> str:
    """The strongest correlations between numeric columns."""

    return _run("top_correlations", n=n)


@mcp.tool()
def check_target_leakage(target: str) -> str:
    """Check whether any column leaks the target column's answer."""

    return _run("check_target_leakage", target=target)


@mcp.tool()
def train_models(target: str) -> str:
    """Quickly train a model for the target column and compare it with a baseline."""

    return _run("train_models", target=target)


@mcp.prompt()
def analyse_dataset(filename: str, target: str) -> str:
    """A ready-made request: load a dataset and judge whether the target is predictable."""

    return (
        f"Load the dataset '{filename}'. Give an overview, check whether '{target}' has data "
        f"leakage, train a quick model for it and explain whether the model really beats the "
        f"baseline."
    )


def main(argv=None):

    parser = argparse.ArgumentParser(description="DataMind AI MCP server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")

    args = parser.parse_args(argv)

    mcp.run(transport=args.transport)


if __name__ == "__main__":

    main()
