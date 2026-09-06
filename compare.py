"""Benchmark all five compression techniques on one synthetic corpus.

For each technique: bytes per vector, recall@10 against exact float32
search, and recall after two-stage rescoring (over-fetch 4x, rescore with
full-precision embeddings).
"""

import numpy as np

from lab import (binary_quantization, data, mrl_truncation, pca_reduction,
                 product_quantization, rescoring, scalar_quantization)

K = 10
FETCH = 4 * K
TARGET_DIM = 64


def main() -> None:
    docs, queries = data.make_corpus()
    truth = data.exact_topk(docs, queries, K)
    dim = docs.shape[1]
    rows = [("float32 exact", dim * 4, 1.0, None)]

    d, q = pca_reduction.compress(docs, queries, TARGET_DIM)
    cand = pca_reduction.search(d, q, FETCH)
    rows.append(("PCA -> %dd" % TARGET_DIM, pca_reduction.bytes_per_vector(TARGET_DIM),
                 data.recall_at_k(cand[:, :K], truth),
                 data.recall_at_k(rescoring.rescore(docs, queries, cand, K), truth)))

    d, q = mrl_truncation.compress(docs, queries, TARGET_DIM)
    cand = mrl_truncation.search(d, q, FETCH)
    rows.append(("truncate -> %dd" % TARGET_DIM, mrl_truncation.bytes_per_vector(TARGET_DIM),
                 data.recall_at_k(cand[:, :K], truth),
                 data.recall_at_k(rescoring.rescore(docs, queries, cand, K), truth)))

    lo, scale = scalar_quantization.fit(docs)
    codes = scalar_quantization.encode(docs, lo, scale)
    cand = scalar_quantization.search(codes, lo, scale, queries, FETCH)
    rows.append(("int8 scalar", scalar_quantization.bytes_per_vector(dim),
                 data.recall_at_k(cand[:, :K], truth),
                 data.recall_at_k(rescoring.rescore(docs, queries, cand, K), truth)))

    doc_bits = binary_quantization.encode(docs)
    query_bits = binary_quantization.encode(queries)
    cand = binary_quantization.hamming_search(doc_bits, query_bits, FETCH)
    rows.append(("binary (1 bit)", binary_quantization.bytes_per_vector(dim),
                 data.recall_at_k(cand[:, :K], truth),
                 data.recall_at_k(rescoring.rescore(docs, queries, cand, K), truth)))

    codebooks, codes = product_quantization.fit(docs)
    cand = product_quantization.adc_search(codebooks, codes, queries, FETCH)
    rows.append(("product quant", product_quantization.bytes_per_vector(),
                 data.recall_at_k(cand[:, :K], truth),
                 data.recall_at_k(rescoring.rescore(docs, queries, cand, K), truth)))

    print(f"{'technique':<18}{'bytes/vec':>10}{'recall@10':>11}{'rescored':>10}")
    for name, nbytes, recall, rescored in rows:
        extra = f"{rescored:>10.3f}" if rescored is not None else f"{'—':>10}"
        print(f"{name:<18}{nbytes:>10}{recall:>11.3f}{extra}")

    full = dim * 4
    print("\ncompression vs float32:")
    for name, nbytes, _, _ in rows[1:]:
        print(f"  {name:<18}{full / nbytes:>5.1f}x smaller")


if __name__ == "__main__":
    main()
