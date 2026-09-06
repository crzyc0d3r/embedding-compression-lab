"""Technique 2 — Matryoshka-style truncation: keep only leading dimensions.

Matryoshka Representation Learning trains a model so that leading prefixes
of the embedding remain independently useful, letting you truncate at
inference without a separate model per target size (OpenAI reports
text-embedding-3-large at 256 dims beating 1,536-dim ada-002 on MTEB).
Our synthetic corpus is not MRL-trained, so this demo shows the mechanics
(truncate + renormalize) and the quality cost of truncating a non-MRL
embedding — exactly the gap MRL training closes.
"""

import numpy as np


def compress(docs: np.ndarray, queries: np.ndarray, target_dim: int):
    d = docs[:, :target_dim].copy()
    q = queries[:, :target_dim].copy()
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return d, q


def search(d: np.ndarray, q: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-(q @ d.T), axis=1)[:, :k]


def bytes_per_vector(target_dim: int) -> int:
    return target_dim * 4
