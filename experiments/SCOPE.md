# Benchmark scope

This document pins down what RLHFast measures, so later phases (methodology,
ablations, writing) stay anchored to one question instead of drifting.

## Research question

How does reward-model scoring latency/throughput for RLHF loops compare
across inference paths — a native C++ engine, the Hugging Face reference
implementation, ONNX Runtime (Python and C++), and standard Python serving
stacks (FastAPI, Triton, torch.compile) — and which specific engineering
choices (zero-copy buffers, native tokenization, buffer preallocation)
account for any difference?

Framed as an empirical benchmark/technical report, not a novel-algorithm
claim: we characterize where a native inference path helps for reward-model
scoring, and by how much, under a fixed workload.

## Fixed variables

- Primary model: `OpenAssistant/reward-model-deberta-v3-large-v2`
  (encoder sequence-classification reward model).
- Backup model (generalization check, Phase 3): `OpenAssistant/reward-model-electra-large-discriminator`.
- Task: pairwise reward scoring, `tokenizer(prompt, response)` -> scalar reward.
- ONNX export: opset 17 (`models/export_scripts/export_openassistant_deberta_v3.py`).
- Hardware: single reference machine, CPU-only (see `configs/hardware/reference_machine.yaml`).
  GPU comparison is out of scope unless time permits (Phase 3 stretch goal).

## Axes varied

- Backend: `hf_reference`, `onnx_runtime` (Python), `onnx_runtime` (C++ engine),
  `fastapi_baseline` (real FastAPI/uvicorn server over localhost HTTP,
  wrapping `hf_reference`), `torch_compile_baseline` (real `torch.compile()`
  inference). Both baselines run genuine inference -- no synthetic
  latency/reward formulas.
- Batch size: 1, 2, 4, 8 (`configs/benchmarks/encoder_mvp.yaml`).
- Prompt/response length bucket: 32, 128, 512 tokens.
- Concurrency: single-request first; concurrent load is a Phase 2 extension
  if the harness supports it cleanly.
- C++ engine ablation flags (Phase 3): `enable_zero_copy`, `enable_native_tokenizer`,
  `enable_preallocation`, toggled independently.

## Out of scope

- Training-time RLHF loop integration beyond the existing `python/integrations/openrlhf`
  adapter — this project benchmarks inference, not end-to-end training throughput.
- Multi-GPU / distributed serving.
- Model architectures beyond the two OpenAssistant reward models above.
- **Triton Inference Server.** An earlier scaffold version of this repo had a
  `TritonBaseline` that computed latency/reward from a hardcoded formula
  rather than running Triton at all -- it has been removed rather than fixed,
  since a real comparison needs Docker Desktop running plus a multi-GB
  `tritonserver` image pull, which wasn't available in this environment.
  If added later, it must run a real Triton server against the exported
  ONNX model, not a synthetic stand-in.

## What "done" looks like for this study

Reproducible tables/figures (`experiments/tables/`, `experiments/figures/`)
showing p50/p95/p99 latency and throughput per backend x batch size x
sequence length, backed by numeric parity validation
(`models/validation/validate_deberta_v3_parity.py`) proving every backend
scores the same inputs consistently before its speed is compared.
