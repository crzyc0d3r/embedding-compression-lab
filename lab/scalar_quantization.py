"""Technique 3 — Scalar quantization: float32 -> int8 per dimension.

Keeps the dimension count fixed and maps each value to an 8-bit code using a
per-dimension scale and offset (stored as small metadata), a 4x reduction in
raw vector payload. Search dequantizes (or uses int8 dot products).
"""

import numpy as np


def fit(docs: np.ndarray):
    lo = docs.min(axis=0)
    hi = docs.max(axis=0)
    scale = np.where(hi > lo, (hi - lo) / 255.0, 1.0)
    return lo, scale


def encode(x: np.ndarray, lo: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.clip(np.rint((x - lo) / scale), 0, 255).astype(np.uint8)


def decode(codes: np.ndarray, lo: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return codes.astype(np.float32) * scale + lo


def search(codes: np.ndarray, lo, scale, queries: np.ndarray, k: int) -> np.ndarray:
    restored = decode(codes, lo, scale)
    restored /= np.linalg.norm(restored, axis=1, keepdims=True)
    return np.argsort(-(queries @ restored.T), axis=1)[:, :k]


def bytes_per_vector(dim: int) -> int:
    return dim  # one byte per dimension (scale/offset metadata amortized)
