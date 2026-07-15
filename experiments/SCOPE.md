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
- Backup model (generalization check, Phase 3): `OpenAssistant/reward-model-electra-large-discriminator`
  -- **checked** (`docs/backup_model_check.md`): Python-only scope (its WordPiece
  tokenizer isn't supported by the C++ engine's SentencePiece-only native tokenizer);
  the ONNX-Runtime-vs-PyTorch-eager finding generalizes and is even larger here
  (~4.7x vs ~1.7x for DeBERTa); a real (not noise-level) parity gap was found and is
  flagged as an open issue, not silently accepted.
- Task: pairwise reward scoring, `tokenizer(prompt, response)` -> scalar reward.
- ONNX export: opset 17 (`models/export_scripts/export_openassistant_deberta_v3.py`).
- Hardware: single reference machine (see `configs/hardware/reference_machine.yaml`),
  CPU and GPU (NVIDIA CUDA EP / torch.compile-cuda) both in scope -- see
  `docs/cuda_setup.md` for the CUDA/cuDNN/ONNX Runtime GPU toolchain and current
  CPU vs GPU numbers.

## Axes varied

- Backend: `hf_reference`, `onnx_runtime` (Python), `onnx_runtime` (C++ engine),
  `fastapi_baseline` (real FastAPI/uvicorn server over localhost HTTP,
  wrapping `hf_reference`), `torch_compile_baseline` (real `torch.compile()`
  inference). Both baselines run genuine inference -- no synthetic
  latency/reward formulas. **Answers the research question's "which engineering
  choices account for the difference" directly** (`docs/speedup_isolation.md`):
  Python `onnx_runtime` and C++ `onnx_runtime` perform the same on CPU within noise
  (~349ms vs 335.85ms p50) -- the C++ engine's advantage over `hf_reference`/
  `torch_compile`/`fastapi` is an ONNX-Runtime-vs-PyTorch-eager-mode effect, not a
  C++-vs-Python effect. The C++ implementation's own contribution is narrower: real
  native-tokenization savings (~300μs/request, `docs/ablations_experiment.md`) and no
  measurable zero-copy/preallocation effect.
- Batch size: 1, 2, 4, 8 -- **real for the C++ engine's `OnnxRewardBackend`** (single
  padded `{batch, seq_len}` ONNX Runtime forward pass per batch, correctness-validated
  bit-identical to batch=1 on CPU and within fp32 rounding tolerance on GPU; see
  `docs/batching_experiment.md`). Still **not implemented** for
  `HuggingFaceRewardBackend` or the Python `OnnxRuntimeRewardBackend` -- those fall
  back to `RewardBackend.score_batch`'s default per-row loop, so `torch_compile` and
  `fastapi`/`hf_reference` baseline numbers remain batch=1 only. Key finding: naive
  (arrival-order) batching backfires on both CPU and GPU because one long row in a
  batch forces the whole batch to pad up to it; length-aware batch scheduling
  (`--bucket-batches`) recovers a ~35% GPU throughput gain, but CPU throughput never
  exceeds batch=1 regardless of scheduling, since ORT's CPU EP has no real
  batch-parallelism to exploit.
- Prompt/response length bucket: 32, 128, 512 tokens -- implemented via dataset
  curation (`scripts/build/build_sample_dataset.py` selects real rows whose natural
  token length clusters near each target, tagged with a `length_bucket` column in
  `python/benchmark_harness/sample_dataset.csv`), not via runtime padding/truncation.
- Concurrency: single-request first; concurrent load is a Phase 2 extension
  if the harness supports it cleanly.
- C++ engine ablation flags (Phase 3, see `docs/ablations_experiment.md`):
  `enable_zero_copy` and `enable_preallocation` are now real alternate code paths in
  `OnnxRewardBackend::Score()` (correctness-validated bit-identical to the default
  path), but controlled measurement (200-trial fixed-length runs plus a repeat-baseline
  noise control, CPU and GPU) found **no effect distinguishable from run-to-run
  process noise** for either -- a ~1KB copy and 1-2 heap allocations are 3-5 orders of
  magnitude smaller than a DeBERTa-v3-large forward pass. `enable_native_tokenizer`
  doesn't have an in-process alternative to switch to, so it's measured instead as an
  isolated tokenizer-only microbenchmark (no model inference): native C++
  SentencePiece is genuinely ~3.6-3.8x faster than Python's `AutoTokenizer` (112.9μs
  vs 407.9μs avg) -- a real, if secondary, contributor to the C++ engine's advantage.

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

## Statistical rigor

Every number above was originally a single process launch's point estimate. See
`docs/statistical_rigor.md`: each system was rerun as 3-5 independent process launches
(not just repeated calls within one process, since the Phase 3 ablation work found
real process-level noise -- OS scheduling, CPU turbo scaling) and reported as mean +
95% CI. This confirmed the C++ engine's CPU advantage is unambiguous (non-overlapping
CIs vs. every Python baseline) and, more importantly, confirmed that `torch_compile`
beating the C++ engine at the median on GPU is a real, statistically-supported effect,
not a single-run fluke -- report it as such rather than an outlier to explain away.
