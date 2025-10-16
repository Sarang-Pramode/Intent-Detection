# Serving and FastAPI

Prerequisites: HTTP basics, JSON, Pydantic models.

TL;DR: Validate inputs strictly, measure per‑stage timings, and return structured predictions with confidence and alternatives. Keep one warm encoder session and index in memory.

## Design notes
- Input validation: reject empty/oversized strings early.
- Time each stage and attach metrics to logs.
- Use uvicorn workers sized for CPU cores; avoid oversubscription with ONNX threads.

## References
- FastAPI docs – validation and performance
- Uvicorn/gunicorn deployment guides


