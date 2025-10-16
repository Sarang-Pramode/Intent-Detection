# Inference Pipeline

Prerequisites: embeddings, cosine similarity, top‑k retrieval, softmax/probabilities.

TL;DR: Normalize → encode → ANN retrieve top‑k → head score → calibrate → accept/abstain → respond. Measure latency p50/p95 end‑to‑end and per‑stage.

## Mini ASCII flow
```
text → normalize → encode → FAISS top‑k → head logits → calibrated probs → decision
```

## Steps
1. Normalize: deterministic cleaning in `src/text_normalize.py`.
2. Encode: ONNX Runtime generates embedding `x ∈ ℝ^d`; unit‑normalize if required.
3. Retrieve: FAISS IVF‑PQ returns `k=3` nearest intent vectors.
4. Score: head ONNX produces logits for candidate intents.
5. Calibrate: temperature/Platt scaling fit on held‑out; apply at serve.
6. Decide: if max prob ≥ threshold → predict intent; else abstain.

## Latency measurement
- Record timestamps per stage and overall p50/p95. Targets: p50<20ms, p95<35ms.
- Include serialization and FastAPI overhead.

## Failure/edge cases
- OOD inputs → expect low calibrated confidence; abstain.
- Empty/whitespace input → validation error at API.
- Drift: re‑encode intents and rebuild FAISS periodically.

## Code pointers
- `src/inference.py`, `service/main.py`, `src/build_index.py`, `src/calibrate.py`


