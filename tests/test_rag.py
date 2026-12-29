"""
Tests for the RAG building blocks that do not need a model download:
chunking and the FAISS vector store.
"""

import numpy as np

from app.rag_chunker import chunk_text, chunk_text_with_metadata
from app.rag_vectorstore import VectorStore


def test_chunk_text_empty_input_returns_empty_list():

    assert chunk_text("") == []
    assert chunk_text("   ") == []


def test_chunk_text_overlap_is_applied():

    text = " ".join(str(i) for i in range(1000))

    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)

    first_words = chunks[0].split()
    second_words = chunks[1].split()

    assert len(first_words) == 100
    assert second_words[:20] == first_words[-20:]


def test_chunk_text_has_no_duplicate_tail_chunk():

    # Exactly one chunk worth of words -> exactly one chunk
    text = " ".join(str(i) for i in range(100))

    assert len(chunk_text(text, chunk_size=100, chunk_overlap=10)) == 1


def test_chunk_text_with_metadata_tracks_pages():

    pages = ["alpha beta gamma", "delta epsilon zeta"]

    chunks = chunk_text_with_metadata(pages, chunk_size=50, chunk_overlap=5)

    assert [c["page"] for c in chunks] == [1, 2]
    assert chunks[0]["chunk_id"] != chunks[1]["chunk_id"]
    assert "text" in chunks[0]


def test_vectorstore_returns_closest_chunk_first():

    store = VectorStore(embedding_dim=4)

    embeddings = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ], dtype="float32")

    metadata = [
        {"chunk_id": 0, "page": 1, "text": "about cats"},
        {"chunk_id": 1, "page": 2, "text": "about dogs"},
        {"chunk_id": 2, "page": 3, "text": "about birds"},
    ]

    store.add(embeddings, metadata)

    results = store.search(np.array([0, 0.9, 0, 0], dtype="float32"), top_k=2)

    assert results[0]["text"] == "about dogs"
    assert len(results) == 2
    assert results[0]["distance"] <= results[1]["distance"]


def test_empty_vectorstore_search_returns_nothing():

    store = VectorStore(embedding_dim=4)

    assert store.is_empty()
    assert store.search(np.zeros(4, dtype="float32")) == []
