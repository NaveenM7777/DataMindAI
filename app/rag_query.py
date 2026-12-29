"""
Query rewriting for conversational RAG.

A follow-up like "What about international orders?" is useless as a search
query on its own. We ask the LLM to turn it into a standalone question using
the chat history, and search with that.
"""

MAX_HISTORY_TURNS = 6
MAX_REWRITE_CHARS = 300

REWRITE_PROMPT = (
    "Rewrite the user's last question as ONE standalone search query that makes "
    "sense without the conversation. Keep names, numbers and codes exactly. "
    "Do not answer the question. Reply with the query only."
)


def rewrite_query(question, history, llm_fn):
    """
    question  latest user question
    history   [{"role": "user"/"assistant", "content": str}, ...] before it
    llm_fn    function(messages) -> str

    Returns the rewritten query, or the original question if there is no
    history or the rewrite fails (so rewriting can never break search).
    """

    if not history:

        return question

    recent = history[-MAX_HISTORY_TURNS:]

    transcript = "\n".join(
        f"{'User' if turn['role'] == 'user' else 'Assistant'}: {turn['content']}"
        for turn in recent
    )

    messages = [
        {"role": "system", "content": REWRITE_PROMPT},
        {"role": "user", "content": f"Conversation:\n{transcript}\n\nLast question: {question}"},
    ]

    try:

        rewritten = (llm_fn(messages) or "").strip().strip('"').strip()

    except Exception:

        return question

    if not rewritten or len(rewritten) > MAX_REWRITE_CHARS:

        return question

    return rewritten
