"""Technique 1 — PCA: post-training dimensionality reduction.

Learns the highest-variance directions from a representative sample and
projects existing embeddings into a smaller space. Works with any embedding
model, but the same fitted projection must be applied to both indexed
vectors and queries.
"""

import numpy as np
from sklearn.decomposition import PCA


def compress(docs: np.ndarray, queries: np.ndarray, target_dim: int):
    pca = PCA(n_components=target_dim, random_state=0).fit(docs)
    d = pca.transform(docs)
    q = pca.transform(queries)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return d.astype(np.float32), q.astype(np.float32)


def search(d: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-(q @ d.T), axis=1)[:, :k]


def bytes_per_vector(target_dim: int) -> int:
    return target_dim * 4
