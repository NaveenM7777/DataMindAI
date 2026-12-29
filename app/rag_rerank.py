"""
Optional reranker.

Retrieval is fast but rough: it compares the question and each chunk
separately. A cross-encoder reads the question AND the chunk together, which
is slower but more accurate, so it is used only on a short list.

The model (about 90 MB) is downloaded the first time it is used.
"""

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_model = None


def cross_encoder_scores(query, texts):
    """Relevance score of each text for the query (higher is better)."""

    global _model

    if _model is None:

        from sentence_transformers import CrossEncoder

        _model = CrossEncoder(DEFAULT_MODEL)

    scores = _model.predict([(query, text) for text in texts])

    return [float(s) for s in scores]
