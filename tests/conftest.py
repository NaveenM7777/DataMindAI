"""
Shared test setup.

The RAG page imports sentence-transformers (a large library). If it is not
installed, a tiny stand-in is registered so the page can still be tested with
fake embeddings. On your machine the real library is used.
"""

import sys
import types

try:

    import sentence_transformers  # noqa: F401

except Exception:

    stub = types.ModuleType("sentence_transformers")

    class SentenceTransformer:  # pragma: no cover - only used when the library is missing

        def __init__(self, *args, **kwargs):
            raise RuntimeError("sentence-transformers is not installed")

    stub.SentenceTransformer = SentenceTransformer
    sys.modules["sentence_transformers"] = stub


import pytest


@pytest.fixture(autouse=True)
def no_real_fallback_models(monkeypatch):
    """Tests never create real Groq models (there is no API key in tests)."""

    import app.agent_chat as agent_page

    import app.team_chat as team_page

    monkeypatch.setattr(agent_page, "get_fallback_chat_models", lambda: [])
    monkeypatch.setattr(team_page, "get_fallback_chat_models", lambda: [])
