"""
Where the agent's conversation memory lives.

 * No database path  -> memory in RAM (lost when the app restarts)
 * A SQLite file     -> conversations survive restarts; a conversation can be
                        resumed later with its thread id
"""

import sqlite3

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver


def make_checkpointer(db_path=""):

    if not db_path:

        return InMemorySaver()

    from langgraph.checkpoint.sqlite import SqliteSaver

    connection = sqlite3.connect(db_path, check_same_thread=False)

    return SqliteSaver(connection)


def history_from_state(messages):
    """Rebuild the chat transcript (user and assistant text) from saved messages."""

    turns = []

    for message in messages:

        if isinstance(message, HumanMessage):

            turns.append({"role": "user", "content": str(message.content)})

        elif isinstance(message, AIMessage) and not message.tool_calls and message.content:

            turns.append({"role": "assistant", "content": str(message.content), "steps": [], "error": False})

    return turns


def load_thread_history(graph, thread_id):
    """Transcript of a stored conversation ([] if the thread does not exist)."""

    state = graph.get_state({"configurable": {"thread_id": thread_id}})

    return history_from_state(state.values.get("messages", []))
