"""Hybrid lexical retrieval (BM25 + TF-IDF cosine, fused with reciprocal rank fusion).

Access control is applied BEFORE scoring: chunks the caller may not see are removed from the
candidate set, so they are never scored, returned, logged as hits or sent to an LLM.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .ingest import Chunk
from .text import tokenize

ADMIN_GROUP = "admin"
RRF_K = 60


def is_allowed(chunk: Chunk, groups: frozenset[str]) -> bool:
    return ADMIN_GROUP in groups or bool(groups.intersection(chunk.access_groups))


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25: float
    cosine: float


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[Hit]
    acl_excluded: int
    candidates_considered: int


class HybridRetriever:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.tokens = [tokenize(c.index_text) for c in chunks]
        self.tfs = [Counter(t) for t in self.tokens]
        self.lengths = np.array([len(t) for t in self.tokens], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(chunks) else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(chunks)
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        self.bm25_idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.tfidf_idf = np.zeros(len(self.vocab))
        for t, d in df.items():
            self.tfidf_idf[self.vocab[t]] = math.log((1 + n) / (1 + d)) + 1
        self.matrix = np.zeros((n, len(self.vocab)))
        for row, tf in enumerate(self.tfs):
            for t, c in tf.items():
                self.matrix[row, self.vocab[t]] = (1 + math.log(c)) * self.tfidf_idf[self.vocab[t]]
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        self.matrix = self.matrix / np.where(norms == 0, 1, norms)

    def _query_vector(self, q_tokens: list[str]) -> np.ndarray:
        vec = np.zeros(len(self.vocab))
        for t, c in Counter(q_tokens).items():
            if t in self.vocab:
                vec[self.vocab[t]] = (1 + math.log(c)) * self.tfidf_idf[self.vocab[t]]
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def _bm25(self, row: int, q_tokens: list[str]) -> float:
        tf, score = self.tfs[row], 0.0
        denom_len = self.k1 * (1 - self.b + self.b * self.lengths[row] / self.avg_len)
        for t in set(q_tokens):
            f = tf.get(t, 0)
            if f:
                score += self.bm25_idf[t] * f * (self.k1 + 1) / (f + denom_len)
        return score

    def search(
        self,
        query: str,
        groups: frozenset[str],
        top_k: int = 4,
        min_similarity: float = 0.12,
        min_coverage: float = 0.5,
    ) -> RetrievalResult:
        """Return the top_k allowed chunks. A chunk is a candidate only if it has BM25 > 0, cosine >=
        min_similarity and contains at least min_coverage of the distinct query terms; otherwise the
        caller gets no hits and the service abstains."""
        allowed = [i for i, c in enumerate(self.chunks) if is_allowed(c, groups)]
        excluded = len(self.chunks) - len(allowed)
        q_tokens = tokenize(query)
        if not q_tokens or not allowed:
            return RetrievalResult([], excluded, 0)
        cos = self.matrix[allowed] @ self._query_vector(q_tokens)
        q_terms = set(q_tokens)
        scored = []
        for pos, row in enumerate(allowed):
            coverage = len(q_terms.intersection(self.tfs[row])) / len(q_terms)
            bm = self._bm25(row, q_tokens)
            if bm > 0 and cos[pos] >= min_similarity and coverage >= min_coverage:
                scored.append((row, bm, float(cos[pos])))
        by_bm = {row: r for r, (row, _, _) in enumerate(sorted(scored, key=lambda x: -x[1]))}
        by_cos = {row: r for r, (row, _, _) in enumerate(sorted(scored, key=lambda x: -x[2]))}
        hits = [
            Hit(self.chunks[row], 1 / (RRF_K + by_bm[row] + 1) + 1 / (RRF_K + by_cos[row] + 1), float(bm), c)
            for row, bm, c in scored
        ]
        hits.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return RetrievalResult(hits[:top_k], excluded, len(scored))
