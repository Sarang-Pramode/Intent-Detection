# Vector Search and Embeddings

Prerequisites: basic linear algebra (dot product, norm), cosine similarity.

TL;DR: Normalize embeddings for cosine/IP equivalence; cluster by intent center; ensure the same preprocessing across train/infer to avoid drift.

## Topics
- Geometry: cosine vs Euclidean; why normalization matters.
- Intent prototypes: averaging embeddings of positives to form class vectors.
- Negative sampling: improves margin for head training.

## References
- Mikolov et al. – word vectors and analogy; intuition for embeddings.
- SBERT papers – sentence‑level embeddings used in retrieval.


