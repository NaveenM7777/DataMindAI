"""Real PDF -> real loader -> real chunker -> hybrid search (fake embeddings only)."""

import io

import fitz
import numpy as np

from app.rag_chunker import chunk_text_with_metadata
from app.rag_loader import extract_text_from_pdf, get_pdf_metadata
from app.rag_retriever import HybridRetriever
from app.rag_vectorstore import VectorStore
from tests.rag_fixtures import DIM, fake_embed

PAGES = [
    "Annual leave: employees receive 20 days of paid leave every year.",
    "Remote work: work from home is allowed two days per week.",
    "Directory: employee ID EMP1024 is in the finance department.",
]


def _pdf_file():

    doc = fitz.open()

    for text in PAGES:

        page = doc.new_page()
        page.insert_text((72, 72), text)

    data = doc.tobytes()
    doc.close()

    return io.BytesIO(data)


def test_pdf_pages_survive_the_whole_pipeline():

    pdf = _pdf_file()

    metadata = get_pdf_metadata(pdf)

    pdf.seek(0)

    full_text, page_texts = extract_text_from_pdf(pdf)

    assert metadata["page_count"] == 3
    assert len(page_texts) == 3

    chunks = chunk_text_with_metadata(page_texts, chunk_size=50, chunk_overlap=5)

    assert {c["page"] for c in chunks} == {1, 2, 3}

    store = VectorStore(embedding_dim=DIM)
    store.add(np.array([fake_embed(c["text"]) for c in chunks]), chunks)

    retriever = HybridRetriever(store, fake_embed)

    assert retriever.search("EMP1024", top_k=1)[0]["page"] == 3
    assert retriever.search("vacation allowance", top_k=1)[0]["page"] == 1
