# Keywords and Glossary

Short, practical definitions with links to deeper notes.

- Embedding: Dense vector representation of text. See `research/vector_search_and_embeddings.md`.
- Cosine similarity: Measure of angle between vectors; scale‑invariant.
- ANN (Approximate Nearest Neighbor): Fast search for nearest vectors; FAISS implements several.
- FAISS IVF‑PQ: Inverted file index with product quantization; balances speed and memory.
- nlist / nprobe: Number of coarse clusters; number probed at query.
- Calibration: Post‑hoc mapping from logits to probabilities. See `research/calibration_and_abstention.md`.
- Abstention: Withhold prediction when confidence is below threshold.
- Macro‑F1: Average F1 across intents equally.
- Recall@k: Fraction of examples with the correct label in the top‑k results.
- p50 / p95 latency: Median / 95th‑percentile end‑to‑end latency.
- Ontology: The set of supported intents and definitions; stored in `data/intents.yml`.


