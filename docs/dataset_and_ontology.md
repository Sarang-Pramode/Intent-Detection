# Dataset and Ontology

Prerequisites: basic YAML/JSON, train/val/test splits.

TL;DR: `data/intents.yml` defines the ontology; `data/train.jsonl` holds raw training examples. Keep at least 3 positives per intent for production; de‑duplicate and avoid leakage across splits.

## `intents.yml`
- Fields per intent:
  - `label`: machine name (e.g., `check_account_balance`)
  - `description`: 1–2 lines, human readable
  - `positives`: 3–50 example utterances
  - `negatives` (optional): hard negatives
  - `routing_meta`: downstream `service_id`, `auth_scope`, optional `pii_gates`

## `train.jsonl`
- One JSON per line: `{ "text": str, "label": str }`
- Store raw text; normalization happens in the pipeline.

## Validation rules
- At least 3 positives per intent to go live.
- Maintain few‑shot slice (≤10 positives) for separate reporting.

## Quality checks
- De‑duplicate examples; ensure label balance where possible.
- Add hard negatives for frequently confused intents.

## Code pointers
- `src/text_normalize.py`, `src/encode_intents.py`, `src/build_index.py`


