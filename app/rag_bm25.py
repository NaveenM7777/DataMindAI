"""
BM25 keyword search (no extra library needed).

BM25 scores a chunk higher when it contains the query words, rare words count
more than common ones, and very long chunks are not unfairly favoured.
It is great for exact terms (names, codes, numbers) where embeddings are weak.
"""

import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was",
    "were", "what", "when", "where", "which", "who", "will", "with", "do", "does",
    "can", "i", "my", "me", "you", "your", "this", "these", "those", "there",
}


def tokenize(text):
    """Lowercase words and numbers, without very common words."""

    return [
        token for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if token not in STOPWORDS
    ]


class BM25Index:

    def __init__(self, texts, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.doc_tokens = [tokenize(text) for text in texts]
        self.doc_freqs = [Counter(tokens) for tokens in self.doc_tokens]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]

        self.n_docs = len(texts)
        self.avg_length = (sum(self.doc_lengths) / self.n_docs) if self.n_docs else 0.0

        document_frequency = Counter()

        for tokens in self.doc_tokens:

            document_frequency.update(set(tokens))

        self.idf = {
            term: math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in document_frequency.items()
        }

    def scores(self, query):
        """BM25 score of every document for the query."""

        query_terms = set(tokenize(query))

        scores = [0.0] * self.n_docs

        if not query_terms or self.avg_length == 0:

            return scores

        for index, frequencies in enumerate(self.doc_freqs):

            length_norm = 1 - self.b + self.b * self.doc_lengths[index] / self.avg_length

            for term in query_terms:

                frequency = frequencies.get(term, 0)

                if frequency:

                    scores[index] += self.idf[term] * (
                        frequency * (self.k1 + 1)
                        / (frequency + self.k1 * length_norm)
                    )

        return scores

    def search(self, query, top_k=10, allowed=None):
        """
        Returns [(document_index, score), ...] best first.
        Documents that share no word with the query are left out.
        `allowed` optionally restricts the search to some document indexes.
        """

        scores = self.scores(query)

        ranked = sorted(
            (
                (index, score) for index, score in enumerate(scores)
                if score > 0 and (allowed is None or index in allowed)
            ),
            key=lambda pair: -pair[1],
        )

        return ranked[:top_k]
