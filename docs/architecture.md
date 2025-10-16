# System Architecture

Prerequisites: cosine similarity, embeddings, ANN search basics.

TL;DR: A fast 2‑stage router. Stage 1 encodes text and retrieves top‑k intents via FAISS (IVF‑PQ). Stage 2 scores candidates with a light classifier head and calibrates confidence to decide accept vs abstain.

Why it matters: Understanding the components and their contracts accelerates debugging, tuning, and safe deployment.

## ASCII overview

```
User Utterance
    |
    v
text_normalize.py  -- lower, strip, basic cleaning
    |
    v
Encoder (ONNX, int8, CPU)
    |  embedding (d)
    v
FAISS Index (IVF-PQ)
    |  top-k candidates (ids, distances)
    v
Classifier Head (ONNX)
    |  per-intent logits / probs
    v
Calibrator + Thresholds
    |  accept / abstain, top-1 / top-3
    v
FastAPI Response (service/main.py)
```

## Components and contracts
- Text normalization (`src/text_normalize.py`)
  - Input: raw string; Output: normalized string
- Encoder (`models/encoder.onnx`)
  - Input: tokenized text; Output: L2‑normalized embedding vector of size d
- Vector index (FAISS IVF‑PQ)
  - Input: embedding; Output: top‑k nearest centroid/code matches (ids + distances)
- Head classifier (`models/head.onnx`)
  - Input: embedding (or pooled features); Output: logits/probabilities over intents
- Calibrator (`src/calibrate.py`)
  - Input: logits + labels; Output: calibrated probabilities + abstain thresholds
- API service (`service/main.py`)
  - Input: request payload; Output: intent prediction with confidence and optional alternatives

## Data flow and shapes
- Embedding dimension: see `docs/model_params.md`
- Top‑k: 3 by default for recall@3 and alternatives
- Distances: cosine or inner product depending on index build; keep consistent across build/inference

## Key invariants
- Same text normalization in training and serving
- Consistent embedding normalization (unit vectors) if using cosine/inner product equivalence
- Index and head trained on the same ontology version

## Related code
- `src/inference.py`, `src/build_index.py`, `src/encode_intents.py`, `src/calibrate.py`, `service/main.py`

## References (annotated)
- Johnson et al., “Billion‑scale similarity search with GPUs/FAISS” – core ANN concepts
- ONNX Runtime docs – session options and CPU execution providers
- Platt (1999) – sigmoid calibration for SVM; basis for Platt scaling


