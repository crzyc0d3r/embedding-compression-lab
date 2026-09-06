"""Technique 4 — Binary quantization: one bit per dimension.

Each dimension becomes a single sign bit packed 8-per-byte, a 32x reduction
versus float32. Similarity search becomes XOR plus a population count
(Hamming distance) instead of floating-point arithmetic. One bit preserves
coarse direction but drops magnitude, so it pairs well with rescoring.
"""

import numpy as np


def encode(x: np.ndarray) -> np.ndarray:
    return np.packbits(x > 0, axis=1)


_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


def hamming_search(doc_bits: np.ndarray, query_bits: np.ndarray, k: int) -> np.ndarray:
    dists = np.array([
        _POPCOUNT[np.bitwise_xor(doc_bits, qb)].sum(axis=1) for qb in query_bits
    ])
    return np.argsort(dists, axis=1)[:, :k]


def bytes_per_vector(dim: int) -> int:
    return dim // 8
