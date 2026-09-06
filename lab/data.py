"""Synthetic embedding corpus and exact-search ground truth.

Generates clustered unit-norm embeddings that loosely mimic the geometry of
text-embedding output, plus query vectors drawn near existing documents so
nearest-neighbour structure is non-trivial.
"""

import numpy as np


def make_corpus(
    n_docs: int = 2000,
    n_queries: int = 50,
    dim: int = 256,
    n_clusters: int = 32,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_clusters, dim))
    assignments = rng.integers(0, n_clusters, size=n_docs)
    docs = centers[assignments] + 0.35 * rng.normal(size=(n_docs, dim))
    docs /= np.linalg.norm(docs, axis=1, keepdims=True)

    query_ids = rng.choice(n_docs, size=n_queries, replace=False)
    queries = docs[query_ids] + 0.25 * rng.normal(size=(n_queries, dim))
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    return docs.astype(np.float32), queries.astype(np.float32)


def exact_topk(docs: np.ndarray, queries: np.ndarray, k: int = 10) -> np.ndarray:
    scores = queries @ docs.T
    return np.argsort(-scores, axis=1)[:, :k]


def recall_at_k(candidates: np.ndarray, truth: np.ndarray) -> float:
    hits = [
        len(set(row_c.tolist()) & set(row_t.tolist())) / truth.shape[1]
        for row_c, row_t in zip(candidates, truth)
    ]
    return float(np.mean(hits))
