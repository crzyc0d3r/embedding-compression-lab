# Embedding Compression Lab

Five embedding-compression techniques implemented from scratch and benchmarked on
one synthetic corpus: PCA reduction, Matryoshka-style truncation, int8 scalar
quantization, binary quantization with Hamming search, and product quantization
with asymmetric distance computation — plus the two-stage rescoring pattern that
makes the aggressive ones usable.

## Why

Ten million 1,536-dimensional embeddings occupy about 62 GB in float32, 15 GB in
int8, and 2 GB as packed bits — before the ANN index, metadata, and allocator
overhead. Compression works along two axes: the **number of dimensions stored**
(PCA, Matryoshka truncation) and the **bits per dimension** (scalar, binary, and
product quantization). The compressed representation rarely produces the final
ranking: you over-fetch candidates from the compressed index and rescore them with
full-precision embeddings. Rescoring fixes ordering, but it cannot recover an item
the compressed stage missed — which the benchmark makes visible.

## Architecture

```mermaid
flowchart LR
    C[data.py<br/>synthetic corpus + queries] --> X[exact float32 top-k<br/>ground truth]
    C --> P[pca_reduction]
    C --> M[mrl_truncation]
    C --> S[scalar_quantization]
    C --> B[binary_quantization]
    C --> Q[product_quantization]
    P & M & S & B & Q --> F[over-fetched candidates]
    F --> R[rescoring.py<br/>full-precision rerank]
    X & F & R --> E[compare.py<br/>bytes/vec + recall@10]
```

## Code map

| File | Responsibility |
| --- | --- |
| `lab/data.py` | Clustered unit-norm synthetic embeddings, exact top-k ground truth, recall@k metric |
| `lab/pca_reduction.py` | Fit PCA on the corpus, project docs and queries with the same transform |
| `lab/mrl_truncation.py` | Truncate to leading dimensions + renormalize (the Matryoshka inference-time mechanic) |
| `lab/scalar_quantization.py` | Per-dimension scale/offset float32→uint8 encode/decode (4x payload reduction) |
| `lab/binary_quantization.py` | Sign-bit packing (32x) and XOR + popcount Hamming search |
| `lab/product_quantization.py` | Per-subspace k-means codebooks, uint8 codes, ADC lookup-table search |
| `lab/rescoring.py` | Two-stage retrieval: rescore over-fetched candidates in full precision |
| `compare.py` | Runs everything on one corpus and prints bytes/vector, recall@10, rescored recall |

## Sample results

```
technique          bytes/vec  recall@10  rescored
float32 exact           1024      1.000         —
PCA -> 64d               256      0.416     0.898
truncate -> 64d          256      0.180     0.448
int8 scalar              256      0.978     1.000
binary (1 bit)            32      0.210     0.562
product quant             16      0.276     0.750
```

Two lessons fall out directly: scalar quantization is nearly free at 4x; and
naive truncation of a non-Matryoshka embedding is the worst performer at the same
budget — MRL works because the *training objective* makes leading prefixes
independently useful (OpenAI reports text-embedding-3-large truncated to 256
dimensions still beating full-width ada-002 on MTEB). With a real MRL model, the
truncation row climbs toward the PCA row without fitting any transform. Techniques
also compose: truncate first, then quantize the survivor dimensions.

## Run

```bash
pip install -r requirements.txt
python compare.py
```

Numbers vary slightly with the random seed in `lab/data.py`.

## References

- [Matryoshka Representation Learning](https://github.com/RAIVNLab/MRL)
- [Faiss](https://github.com/facebookresearch/faiss) — production PQ/IVF implementations of these ideas
