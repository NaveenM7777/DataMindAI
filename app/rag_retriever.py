"""
Hybrid retriever: keyword search (BM25) + vector search (FAISS), combined with
Reciprocal Rank Fusion (RRF), optionally followed by a reranker.

    question --> vector search --\
                                  >-- RRF fusion --> (reranker) --> top chunks
    question --> keyword search -/

Why hybrid? Vector search understands meaning ("time off" ~ "leave policy")
but can miss exact terms ("EMP1024", "Section 4.2"). Keyword search does the
opposite. Together they cover both.
"""

from app.rag_bm25 import BM25Index

RRF_K = 60
MODES = ("hybrid", "vector", "keyword")


def reciprocal_rank_fusion(rankings, k=RRF_K):
    """
    Combine several ranked lists of ids into one.
    An item scores 1 / (k + rank) in every list it appears in (rank starts at 1);
    the scores are added. Items ranked high in several lists win.
    Returns [(id, score), ...] best first.
    """

    scores = {}

    for ranking in rankings:

        for position, item in enumerate(ranking, start=1):

            scores[item] = scores.get(item, 0.0) + 1.0 / (k + position)

    return sorted(scores.items(), key=lambda pair: -pair[1])


class HybridRetriever:

    def __init__(self, store, embed_query, reranker=None):
        """
        store        VectorStore (FAISS + chunk metadata)
        embed_query  function(text) -> embedding vector
        reranker     optional function(query, [texts]) -> [scores]
        """

        self.store = store
        self.embed_query = embed_query
        self.reranker = reranker

        self.chunks = store.chunk_metadata
        self._index_of_chunk = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        self._bm25 = None

    # ------------------------------------------------------------------
    @property
    def bm25(self):

        if self._bm25 is None:

            self._bm25 = BM25Index([c["text"] for c in self.chunks])

        return self._bm25

    def _allowed(self, pages):

        if not pages:

            return None

        pages = set(pages)

        return {i for i, c in enumerate(self.chunks) if c["page"] in pages}

    def _vector_ranking(self, query, how_many, allowed):

        total = self.store.index.ntotal

        if total == 0:

            return []

        # With a page filter we need every chunk, then filter afterwards
        fetch = total if allowed is not None else min(how_many, total)

        results = self.store.search(self.embed_query(query), top_k=fetch)

        ranking = [self._index_of_chunk[r["chunk_id"]] for r in results]

        if allowed is not None:

            ranking = [i for i in ranking if i in allowed]

        return ranking[:how_many]

    def _keyword_ranking(self, query, how_many, allowed):

        return [i for i, _ in self.bm25.search(query, top_k=how_many, allowed=allowed)]

    # ------------------------------------------------------------------
    def search(self, query, top_k=4, mode="hybrid", use_reranker=False,
               pages=None, candidates=None):
        """
        Returns up to top_k chunks (dicts with chunk_id, page, text and the
        fields score, vector_rank, keyword_rank, matched_by, rerank_score).
        """

        if mode not in MODES:

            raise ValueError(f"mode must be one of {MODES}")

        if not self.chunks or not str(query).strip():

            return []

        pool = candidates or max(top_k * 3, 10)

        allowed = self._allowed(pages)

        vector = self._vector_ranking(query, pool, allowed) if mode in ("hybrid", "vector") else []
        keyword = self._keyword_ranking(query, pool, allowed) if mode in ("hybrid", "keyword") else []

        fused = reciprocal_rank_fusion([r for r in (vector, keyword) if r])

        order = [index for index, _ in fused]

        scores = dict(fused)

        rerank_scores = {}

        if use_reranker and self.reranker is not None and order:

            shortlist = order[:pool]

            new_scores = self.reranker(query, [self.chunks[i]["text"] for i in shortlist])

            rerank_scores = dict(zip(shortlist, new_scores))

            order = sorted(shortlist, key=lambda i: -rerank_scores[i])

        results = []

        for index in order[:top_k]:

            chunk = dict(self.chunks[index])

            chunk["score"] = float(scores[index])
            chunk["vector_rank"] = vector.index(index) + 1 if index in vector else None
            chunk["keyword_rank"] = keyword.index(index) + 1 if index in keyword else None
            chunk["matched_by"] = [
                name for name, ranking in (("vector", vector), ("keyword", keyword))
                if index in ranking
            ]

            if index in rerank_scores:

                chunk["rerank_score"] = float(rerank_scores[index])

            results.append(chunk)

        return results
