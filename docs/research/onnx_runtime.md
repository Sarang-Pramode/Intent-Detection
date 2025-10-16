# ONNX Runtime (CPU, int8) Deep Dive

Prerequisites: ONNX export basics, tensors, quantization (int8), thread pools.

TL;DR: Use ONNX Runtime with CPU EP, enable intra/inter‑op threading carefully, and prefer static input shapes when possible. Quantized int8 models reduce latency with minor accuracy costs if calibrated.

## Concepts
- Execution Providers (EP): CPU vs CUDA; we use CPU for portability and low tail latency.
- SessionOptions: graph optimization level, thread counts, arena strategies.
- Quantization: dynamic vs static; aim for static (per‑channel) for best accuracy.

## Practical guidance
- Reuse a single InferenceSession per process; avoid re‑creating per request.
- Pin `intra_op_num_threads` to match physical cores if the server is dedicated.
- Use I/O binding for zero‑copy where feasible; batch=1 for latency.

## Code pointers
- `src/inference.py`, `src/encode_intents.py`

## References (annotated)
- ONNX Runtime performance tuning guide – concrete knobs and tradeoffs.
- Intel oneDNN backend notes – how int8 kernels are implemented on CPU.


