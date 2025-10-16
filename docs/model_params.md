# Model Parameters and Tuning Guide

Prerequisites: vector norms, ANN basics, logistic/softmax, calibration.

TL;DR: Start with conservative defaults, change one knob at a time, re‑measure recall@1/3 and latency p50/p95.

## Encoder
- Dimension d: choose per exported model (documented in `src/encode_intents.py`).
- Pooling: CLS or mean‑pool; keep consistent in train/infer.
- Quantization: int8 for encoder to improve latency; verify accuracy impact.

## FAISS IVF‑PQ
- nlist (coarse clusters): trade recall vs. speed; larger → faster probes, but more memory.
- nprobe (probed clusters): higher → higher recall, higher latency.
- m (subquantizers) and code size: control compression vs. accuracy.
- Guidance: start with nlist≈sqrt(N), nprobe 8–16, m so that code size is 8–16 bytes/vector.

## Classifier Head
- Hidden sizes and activation per `src/train_head.py`.
- Export to ONNX and consider fp16/int8 if supported without accuracy loss.

## Calibration
- Temperature or Platt scaling on validation split.
- Target operating point: maintain coverage while keeping false positives low; pick threshold from reliability curve.

## Defaults snapshot
- top‑k=3, recall@3 reported; abstain threshold tuned per release.

## When to retune
- Ontology changes, drift in traffic, or new latency budget.

## References
- FAISS wiki on IVF‑PQ parameters
- Guo et al., “On Calibration of Modern Neural Networks”


