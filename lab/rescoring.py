"""Two-stage retrieval: over-fetch from a compressed index, rescore in full
precision. Rescoring restores ordering quality but cannot recover items the
compressed first stage missed entirely, so the fetch multiplier matters.
"""

import numpy as np


def rescore(docs_full: np.ndarray, queries_full: np.ndarray,
            candidates: np.ndarray, k: int) -> np.ndarray:
    out = []
    for q, cand in zip(queries_full, candidates):
        scores = docs_full[cand] @ q
        out.append(cand[np.argsort(-scores)][:k])
    return np.array(out)
