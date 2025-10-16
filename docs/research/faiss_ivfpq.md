# FAISS IVF‑PQ Deep Dive

Prerequisites: vector quantization, k‑means, cosine/inner product.

TL;DR: IVF clusters partition the space; PQ compresses residuals. Tune `nlist`, `nprobe`, and `m` to balance recall and latency. Build with the same metric (cosine/IP) used in inference.

## Intuition
- IVF: search only a few relevant coarse clusters.
- PQ: represent vectors with short codes to lower memory and speed up distance comp.

## Sizing guidelines
- nlist ≈ √N (start); nprobe 8–16; m selected to keep code size 8–16 bytes.
- Validate recall@1/3 vs latency p50/p95.

## Build/merge flow
- Encode intents → train IVF/PQ → add vectors → optionally merge shards.
- Persist `index.faiss` under `models/` with metadata of metric and dims.

## References (annotated)
- FAISS wiki – IVF, PQ, and HNSW comparisons.
- Jégou et al. (2011) – Product Quantization for large‑scale ANN.


