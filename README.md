# RLHFast

A benchmark study of reward-model inference for RLHF pipelines: how much does a
native C++ inference engine actually buy you over standard Python serving paths, and
where does the difference come from?

## Research question

Reward models sit in the hot path of every RLHF training loop — every rollout gets
scored before the policy update. This repo asks a narrow, empirical question: for a
representative reward model, how does scoring latency/throughput compare across a
native C++ engine, the Hugging Face reference implementation, ONNX Runtime (Python and
C++), and standard Python serving stacks (FastAPI, `torch.compile`) — and which
specific engineering choices explain the difference?

It is a benchmark and systems study, not a novel-algorithm paper. See
[`experiments/SCOPE.md`](experiments/SCOPE.md) for the full scope and what is
deliberately excluded.

## Key findings

Full results with methodology and raw data: **[`findings.md`](findings.md)**.

1. The C++ engine beats every Python baseline outright on CPU (no confidence interval
   overlap), and beats HF eager/FastAPI on GPU — but `torch.compile` genuinely edges
   it out at the GPU median.
2. **The advantage is ONNX Runtime, not C++.** Calling the same ONNX Runtime session
   from Python costs the same as calling it from C++, within noise. The real lever is
   inference-graph execution vs. PyTorch eager mode.
3. Naive batching backfires on every system tested, on both CPU and GPU. Length-aware
   batch scheduling recovers throughput, but only pays off on GPU — CPU has no real
   batch-parallelism to exploit.
4. Of the C++ engine's named optimizations, only native (non-Python) tokenization has
   a measurable effect (~3.8x faster tokenization). Zero-copy buffers and
   preallocation show no effect distinguishable from ordinary process-launch noise —
   confirmed with an explicit noise-floor control, not assumed.
5. The core finding reproduces on a second model architecture (Electra, WordPiece
   tokenizer) and is even larger there. Electra now runs the full native C++ path too
   (`docs/wordpiece_tokenizer.md`), not just the Python backends.
6. A single engine instance/session doesn't get faster under concurrent multi-threaded
   load, on either device or over real HTTP — throughput stays flat as concurrency
   increases, since one shared session serializes concurrent requests rather than
   parallelizing them (`docs/concurrency_experiment.md`).

## Model

- Primary: `OpenAssistant/reward-model-deberta-v3-large-v2`
- Generalization check: `OpenAssistant/reward-model-electra-large-discriminator`

## Repository structure

```
cpp/                    native C++ engine: ONNX Runtime backend, SentencePiece tokenizer, batching
python/                 rlhfast package: HF/ONNX/torch.compile backends, benchmark harness
scripts/build/          dataset generation (real rows sampled from Anthropic/hh-rlhf)
scripts/run/            benchmark drivers (single-run, batching sweeps, repeated-trial CIs)
scripts/plot/           figure/table generation from collected results
models/export_scripts/  PyTorch -> ONNX export
models/validation/      HF-vs-ONNX parity checks
configs/                benchmark and hardware configs
experiments/            SCOPE.md, raw/processed results, figures, tables
docs/                   one file per experiment: methodology, what was checked, what was found
findings.md             consolidated results
```

## Reproducing

**[`docs/reproducing.md`](docs/reproducing.md)** is the complete path from a fresh
clone to every number in `findings.md`: toolchain setup (CPU-only and GPU), model
export, correctness validation, dataset generation, the main benchmark suite,
batching, ablations, and statistical rigor.

Short version, CPU-only:

```bash
pip install -e .
python models/export_scripts/export_openassistant_deberta_v3.py --output-dir models/artifacts/openassistant_deberta_v3_large_v2
python models/validation/validate_deberta_v3_parity.py --onnx-model models/artifacts/openassistant_deberta_v3_large_v2/model.onnx
cmake -S . -B build -G Ninja && cmake --build build
build/cpp/rlhfast_parity_check.exe models/artifacts/openassistant_deberta_v3_large_v2/model.onnx experiments/processed/deberta_v3_tokens.csv 1e-3
python scripts/build/build_sample_dataset.py
python scripts/run/run_benchmarks.py --config configs/benchmarks/encoder_deberta_v3_reference.yaml
```

GPU adds a CUDA Toolkit + MSVC + cuDNN + Triton toolchain; see
[`docs/cuda_setup.md`](docs/cuda_setup.md) for exactly why each piece is needed and
what breaks without it.

## Methodology notes

- Every performance number follows a correctness check: the C++ engine's output is
  parity-validated against the HF reference before its speed is compared
  (~5.7e-6 CPU / ~0.004 GPU absolute error).
- No synthetic latency or reward formulas anywhere in the current codebase — an
  earlier scaffold had some (a fake Triton baseline, placeholder tokenizer scores);
  they were found and replaced with real measurements, not patched over.
- Every headline number is a mean with a 95% confidence interval across independent
  process launches, not a single run's point estimate
  (`docs/statistical_rigor.md`).

## Limitations

- `torch.compile`'s batch>1 path wasn't independently correctness-checked at first
  (same code path as the already-validated HF eager batching) — since fixed:
  `models/validation/validate_torch_compile_batching.py` confirms 2.4e-7 max abs error
  at batch=4 vs batch=1, the same noise floor as every other batching check.
- FastAPI now supports batching too (`/score_batch`, validated to 3.6e-7 max abs error
  vs batch=1) — this was a documented gap, closed rather than left open.
- The backup model's ONNX export originally showed a real, unresolved numerical
  discrepancy against its PyTorch reference — root-caused to a missing
  `token_type_ids` export input (Electra has real segment embeddings, DeBERTa doesn't,
  so this only affected Electra) and fixed; both models are now parity-validated to the
  same ~1e-5 noise floor (`docs/backup_model_check.md`).
- The C++ engine's native tokenizer was SentencePiece-only; a native WordPiece
  tokenizer was added and validated token-for-token against HF's real tokenizer (60/60
  dataset rows match exactly, including a real truncation-strategy bug caught and
  fixed in the process), so Electra now runs the full C++ path too
  (`docs/wordpiece_tokenizer.md`).
- Concurrent-load benchmarking was added (`docs/concurrency_experiment.md`): a single
  shared engine instance doesn't scale throughput under concurrency on CPU, GPU, or
  over real HTTP.
- Single reference machine remains a real limitation — this environment has access to
  exactly one development machine, not a second one to cross-validate cross-hardware
  generalization claims on. A larger, independently-sampled 150-row dataset confirms
  the core finding holds at 2.5x the primary sample size
  (`docs/dataset_scale_robustness.md`), which is the closest substitute available for
  a true multi-machine check.

## License

See individual model cards on Hugging Face for model licensing.
