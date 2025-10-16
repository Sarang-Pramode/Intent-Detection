# Evaluation Metrics and Latency Gates

Prerequisites: precision/recall, top‑k accuracy, percentile latency.

TL;DR: Report macro‑F1, per‑intent recall@1/3, top‑k accuracy (k=3), and endpoint p50/p95 latency. Audit confusion pairs and few‑shot intents separately.

## Metrics
- Macro‑F1: average F1 across intents equally.
- Recall@1 / Recall@3: fraction of examples where the correct label appears in top‑1 / top‑3.
- Top‑k accuracy (k=3): top‑k contains the gold label and we select correct candidate.
- Few‑shot slice: track intents with ≤10 positives separately.

## Latency
- Measure end‑to‑end at the FastAPI endpoint, including serialization.
- Targets: p50 < 20 ms; p95 < 35 ms.
- Also track per‑stage timings: normalize, encode, ANN search, head, calibrate.

## Calibration validation
- Fit temperature/Platt on held‑out data.
- Reliability curve: predicted prob vs empirical accuracy; choose operating threshold to balance coverage vs errors.

## Confusion audit
- Show top confusing intent pairs by error counts.
- For each pair: sample errors, propose wording distinctions, and consider new negatives.

## Implementation notes
- See `tests/test_inference.py` for reference structure of correctness and latency tests.
- Log metrics with structured fields; avoid printing raw dicts.

## References
- Saito, “Precision‑Recall Plot Is More Informative than ROC for Imbalanced Data”
- Guo et al., “On Calibration of Modern Neural Networks”


