"""A tiny HR document with fake embeddings that 'understand' a few concepts."""

import hashlib

import numpy as np

from app.rag_retriever import HybridRetriever
from app.rag_vectorstore import VectorStore

CHUNKS = [
    {"chunk_id": 0, "page": 1, "text": "Employees receive 20 days of paid leave per year. Annual leave must be approved by the manager."},
    {"chunk_id": 1, "page": 2, "text": "Work from home is allowed two days per week with manager approval."},
    {"chunk_id": 2, "page": 3, "text": "Employee ID EMP1024 belongs to the finance department and reports to the CFO."},
    {"chunk_id": 3, "page": 4, "text": "Refunds are processed within 14 days of the return request. International orders take longer."},
    {"chunk_id": 4, "page": 5, "text": "Health insurance covers dental and vision for all full time employees."},
]

# words that the fake model treats as the same idea (like real embeddings would)
CONCEPTS = [
    {"leave", "vacation", "holiday", "time", "off", "allowance"},
    {"work", "home", "wfh", "remote"},
    {"refund", "refunds", "return", "money", "back"},
    {"insurance", "health", "dental", "vision", "medical"},
]

DIM = 16


def fake_embed(text):

    words = [w.strip(".,?!").lower() for w in str(text).split()]

    vector = np.zeros(DIM, dtype="float32")

    for i, concept in enumerate(CONCEPTS):

        vector[i] = sum(w in concept for w in words)

    seed = int(hashlib.md5(str(text).encode()).hexdigest(), 16) % (2**32)

    noise = np.random.default_rng(seed).normal(size=DIM - 4).astype("float32")

    vector[4:] = noise * 0.05

    return vector / (np.linalg.norm(vector) + 1e-9)


def build_store():

    store = VectorStore(embedding_dim=DIM)

    store.add(np.array([fake_embed(c["text"]) for c in CHUNKS]), [dict(c) for c in CHUNKS])

    return store


def build_retriever(reranker=None):

    return HybridRetriever(build_store(), fake_embed, reranker=reranker)
