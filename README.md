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
   tokenizer) and is even larger there.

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

- FastAPI has no batching implementation (would need an HTTP request-schema change).
- `torch.compile`'s batching wasn't independently correctness-checked above batch=1
  (uses the same padding/extraction code already validated for the HF eager path).
- The backup model's ONNX export shows a real, unresolved numerical discrepancy
  against its PyTorch reference (`docs/backup_model_check.md`) — its latency numbers
  are unaffected, but its reward values should not be trusted precisely yet.
- The C++ engine's native tokenizer is SentencePiece-only; models with a WordPiece
  tokenizer (e.g. Electra) run on the Python backends only.
- Single reference machine; a 60-row dataset (adequate for what's tested here, modest
  for claims of broader generalization).

## License

See individual model cards on Hugging Face for model licensing.
