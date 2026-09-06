"""Technique 5 — Product quantization: encode subvectors as centroid IDs.

Splits each vector into m subvectors, clusters every subspace with k-means,
and stores only the nearest centroid ID per subvector (one byte each for 256
centroids). Query-to-document distances are approximated with per-subspace
centroid lookup tables (asymmetric distance computation).
"""

import numpy as np
from sklearn.cluster import KMeans


def fit(docs: np.ndarray, n_subvectors: int = 16, n_centroids: int = 64, seed: int = 0):
    dim = docs.shape[1]
    sub_dim = dim // n_subvectors
    codebooks, codes = [], []
    for i in range(n_subvectors):
        block = docs[:, i * sub_dim:(i + 1) * sub_dim]
        km = KMeans(n_clusters=n_centroids, n_init=4, random_state=seed).fit(block)
        codebooks.append(km.cluster_centers_.astype(np.float32))
        codes.append(km.labels_.astype(np.uint8))
    return codebooks, np.stack(codes, axis=1)


def adc_search(codebooks, codes: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    n_subvectors = codes.shape[1]
    sub_dim = queries.shape[1] // n_subvectors
    results = []
    for q in queries:
        # Lookup table: similarity of each query subvector to every centroid.
        tables = np.stack([
            codebooks[i] @ q[i * sub_dim:(i + 1) * sub_dim]
            for i in range(n_subvectors)
        ])
        scores = tables[np.arange(n_subvectors)[None, :], codes].sum(axis=1)
        results.append(np.argsort(-scores)[:k])
    return np.array(results)


def bytes_per_vector(n_subvectors: int = 16) -> int:
    return n_subvectors  # one uint8 code per subvector
