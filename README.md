# RLHFast

A benchmark study of reward model inference for RLHF pipelines: how much speed does a
native C++ inference engine actually buy you over standard Python serving paths, and
where does that speed come from?

## Research question

Reward models sit in the hot path of every RLHF training loop. Every rollout gets
scored before the policy update. This repo asks a narrow, empirical question: for a
representative reward model, how does scoring latency and throughput compare across a
native C++ engine, the Hugging Face reference implementation, ONNX Runtime (Python and
C++), and standard Python serving stacks (FastAPI, `torch.compile`)? And which
specific engineering choices actually explain the difference?

It's a benchmark and systems study, not a novel-algorithm paper.

## Key findings

Full results with methodology and raw data: **[`findings.md`](findings.md)**.

1. The C++ engine beats every Python baseline on CPU, with no overlap in confidence
   intervals. It also beats HF eager mode and FastAPI on GPU, but `torch.compile`
   actually edges it out at the GPU median.
2. **The advantage comes from ONNX Runtime, not from C++.** Calling the same ONNX
   Runtime session from Python costs the same as calling it from C++, within noise.
   What actually matters is running an inference graph instead of PyTorch eager mode,
   not which language calls into it.
3. Naive batching hurts throughput on every system tested, on both CPU and GPU.
   Length-aware batch scheduling recovers it, but only on GPU. The CPU has no real
   batch-parallelism to exploit.
4. Of the C++ engine's named optimizations, only native (non-Python) tokenization has
   a measurable effect (about 3.8x faster tokenization). Zero-copy buffers and
   preallocation show no effect beyond ordinary process-launch noise, confirmed with an
   explicit noise-floor control rather than assumed.
5. The core finding reproduces on a second model architecture (Electra, WordPiece
   tokenizer), and it's even bigger there. Electra now runs the full native C++ path
   too (`docs/wordpiece_tokenizer.md`), not just the Python backends.
6. A single engine instance or session doesn't get any faster under concurrent
   multi-threaded load, on either device or over real HTTP. Throughput stays flat as
   concurrency goes up, since one shared session serializes concurrent requests instead
   of running them in parallel (`docs/concurrency_experiment.md`).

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

**[`docs/reproducing.md`](docs/reproducing.md)** walks through the whole path from a
fresh clone to every number in `findings.md`: toolchain setup (CPU-only and GPU),
model export, correctness validation, dataset generation, the main benchmark suite,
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

GPU adds a CUDA Toolkit, MSVC, cuDNN, and Triton toolchain; see
[`docs/cuda_setup.md`](docs/cuda_setup.md) for exactly why each piece is needed and
what breaks without it.

## Methodology notes

- Every performance number follows a correctness check: the C++ engine's output is
  parity-validated against the HF reference before its speed is compared (about
  5.7e-6 CPU / 0.004 GPU absolute error).
- No synthetic latency or reward formulas remain anywhere in the current codebase. An
  earlier scaffold had some (a fake Triton baseline, placeholder tokenizer scores);
  they were found and replaced with real measurements, not patched over.
- Every headline number is a mean with a 95% confidence interval across independent
  process launches, not a single run's point estimate (`docs/statistical_rigor.md`).

## Limitations

### Closed gaps

- `torch.compile`'s batch>1 path wasn't independently correctness-checked at first
  (it shares a code path with the already-validated HF eager batching). This has since
  been fixed: `models/validation/validate_torch_compile_batching.py` confirms 2.4e-7
  max abs error at batch=4 vs batch=1, the same noise floor as every other batching
  check.
- FastAPI now supports batching too (`/score_batch`, validated to 3.6e-7 max abs error
  vs batch=1). This was a documented gap, now closed.
- The backup model's ONNX export originally showed a real, unresolved numerical
  discrepancy against its PyTorch reference. It was root-caused to a missing
  `token_type_ids` export input (Electra has real segment embeddings, DeBERTa doesn't,
  so only Electra was affected) and fixed. Both models are now parity-validated to the
  same ~1e-5 noise floor (`docs/backup_model_check.md`).
- The C++ engine's native tokenizer used to be SentencePiece-only. A native WordPiece
  tokenizer was added and validated token-for-token against HF's real tokenizer (60/60
  dataset rows match exactly, including a real truncation-strategy bug caught and
  fixed in the process), so Electra now runs the full C++ path too
  (`docs/wordpiece_tokenizer.md`).
- Concurrent-load benchmarking was added (`docs/concurrency_experiment.md`): a single
  shared engine instance doesn't scale throughput under concurrency on CPU, GPU, or
  over real HTTP.
- Batching and ablation sweeps were rerun on Electra's C++ path (same conclusions as
  DeBERTa in both cases) and batching was rerun at 150 rows (2.5x the primary sample,
  results match within noise). See the "Rerun on Electra's C++ path" and "Rerun at
  2.5x scale" sections of `docs/batching_experiment.md`/`docs/ablations_experiment.md`.
- Multiple independent engine instances under concurrent load were tried (a new
  `--multi-instance` flag). The result flips the earlier guess that this would be "the
  more realistic path to throughput scaling": it turns out to be worse, not better.
  At concurrency=8, both models fail every launch with a GPU out-of-memory error
  (8 independent sessions need more VRAM than this machine's 6GB card has). A
  follow-up check found the real ceiling is lower than that: concurrency 5, 6, and 7
  fail the same way, so the actual limit is somewhere around 4 to 5 independent
  sessions, not specifically 8. At the concurrency levels that do complete,
  multi-instance is still much slower than one shared session (around 19x slower for
  DeBERTa at concurrency=2, and Electra collapses the same way once it reaches
  concurrency=4). On CPU, no crash, but throughput drops as concurrency grows (N
  independent thread pools fighting over the same physical cores). The crash used to
  abort the whole process with an unhandled exception; `benchmark_main.cpp` now
  catches it and exits cleanly with a normal failure code instead. See the "Rerun on
  Electra, and with multiple independent engine instances" section of
  `docs/concurrency_experiment.md`.
- The concurrency sweep (shared and multi-instance, both models, CPU and GPU) was
  rerun with the same 5-independent-launch, confidence-interval methodology as the
  rest of the study, closing the "single-run" gap noted below for levels 2, 4, and 8.

### Future work

- **Single reference machine.** This environment has access to exactly one
  development machine, not a second physical or cloud machine to cross-check
  cross-hardware generalization claims on. Whether the CPU-vs-GPU story, the
  ONNX-Runtime-vs-eager-mode finding, and so on hold on server-class hardware, a
  different CPU microarchitecture, or a different OS is untested and should be stated
  as a limitation, not implied to have been checked. A larger, independently-sampled
  150-row dataset confirms the core finding holds at 2.5x the primary sample size
  (`docs/dataset_scale_robustness.md`), which is the closest substitute available for
  a true multi-machine check.
- **Multiple engine instances across processes** (rather than threads within one
  process) weren't tried. This shouldn't change the GPU VRAM or CPU core contention
  findings above, since those are hardware limits, but process-level isolation is
  still untested.
- **The concurrency 5, 6, and 7 checks used to pin down the GPU multi-instance
  ceiling are single-run**, done by hand to find roughly where the crash starts,
  not part of the CI sweep. Levels 2, 4, and 8 are now CI-backed (see above); the
  exact boundary between 4 and 5 is a quick check, not a rigorous result, and could
  shift with GPU driver state or memory fragmentation.

### Out of scope

- Training-time RLHF loop integration beyond the existing
  `python/integrations/openrlhf` adapter. This project benchmarks inference, not
  end-to-end training throughput.
- Multi-GPU and distributed serving.
- Model architectures beyond the two OpenAssistant reward models above.
- **Triton Inference Server.** An earlier scaffold version of this repo had a
  `TritonBaseline` that computed latency and reward from a hardcoded formula rather
  than running Triton at all. It was removed rather than fixed, since a real
  comparison needs Docker Desktop running plus a multi-GB `tritonserver` image pull,
  which wasn't available in this environment. If added later, it must run a real
  Triton server against the exported ONNX model, not a synthetic stand-in.

## License

Code in this repository is MIT licensed, see [`LICENSE`](LICENSE). Model weights are
not covered by this license; see individual model cards on Hugging Face for model
licensing.
