# Intent Detection – Study Docs

This folder contains beginner–intermediate friendly study notes and deep dives for our 2‑stage intent router. Use this as a learning path and a source of technical references.

## How to use this folder
- Start with `architecture.md` for the big picture and the ASCII diagram.
- Read `inference_pipeline.md` to understand end‑to‑end flow.
- Skim `keywords_glossary.md` whenever you hit unfamiliar terms.
- Dive into `model_params.md` before tuning.
- Review `evaluation_metrics.md` and `dataset_and_ontology.md` to validate quality and latency.
- Use `research/*` for deeper theory and implementation tradeoffs.
- Open `notebooks/*` to experiment interactively with small, synthetic examples.

## Learning paths
1. Architecture‑first
   - architecture.md → inference_pipeline.md → model_params.md → research/faiss_ivfpq.md → research/onnx_runtime.md
2. Modeling‑first
   - keywords_glossary.md → research/vector_search_and_embeddings.md → model_params.md → research/calibration_and_abstention.md
3. Evaluation/Serving‑first
   - evaluation_metrics.md → research/serving_and_fastapi.md → latency sections in inference_pipeline.md

## Cross‑links to code
- `src/inference.py` – core scoring and routing
- `src/build_index.py` – FAISS index creation
- `src/encode_intents.py` – offline encoding of class exemplars
- `service/main.py` – FastAPI app and endpoints
- `data/intents.yml` – ontology; see also `docs/dataset_and_ontology.md`

## Key references (annotated)
- FAISS wiki: IVF‑PQ overview and tuning notes (why nlist/nprobe trade off recall/latency)
- ONNX Runtime perf guide: CPU EP knobs, threading, graph optimization
- Guo et al. (2017): Calibration of modern neural nets (temperature scaling)

## Conventions
- Each doc begins with prerequisites, a TL;DR, and why it matters.
- Metrics targets follow our project gates: macro‑F1, recall@1/3, top‑k=3, p50<20ms, p95<35ms.


