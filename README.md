# RLHFast

A benchmark study of reward-model inference for RLHF pipelines: how much performance
benefit a native C++ inference engine provides over standard Python serving paths, and
where that benefit originates.

## Research question

Reward models sit in the hot path of every RLHF training loop — every rollout is
scored before the policy update. This repository addresses a narrow, empirical
question: for a representative reward model, how does scoring latency and throughput
compare across a native C++ engine, the Hugging Face reference implementation, ONNX
Runtime (Python and C++), and standard Python serving stacks (FastAPI,
`torch.compile`) — and which specific engineering choices account for the difference?

This is a benchmark and systems study, not a novel-algorithm paper. See
[`experiments/SCOPE.md`](experiments/SCOPE.md) for the full scope and what is
deliberately excluded.

## Key findings

Full results with methodology and raw data: **[`findings.md`](findings.md)**.

1. The C++ engine outperforms every Python baseline on CPU (no confidence-interval
   overlap), and outperforms HF eager mode and FastAPI on GPU — but `torch.compile`
   outperforms it at the GPU median.
2. **The advantage originates from ONNX Runtime, not from C++.** Calling the same
   ONNX Runtime session from Python costs the same as calling it from C++, within
   noise. The primary determinant is inference-graph execution versus PyTorch eager
   mode, not implementation language.
3. Naive batching reduces throughput on every system tested, on both CPU and GPU.
   Length-aware batch scheduling recovers throughput, but only on GPU — the CPU
   execution provider offers no batch-parallelism to exploit.
4. Of the C++ engine's named optimizations, only native (non-Python) tokenization
   shows a measurable effect (approximately 3.8x faster tokenization). Zero-copy
   buffers and preallocation show no effect distinguishable from ordinary
   process-launch noise, confirmed with an explicit noise-floor control rather than
   assumed.
5. The core finding reproduces on a second model architecture (Electra, WordPiece
   tokenizer) and is larger there. Electra now runs the full native C++ path as well
   (`docs/wordpiece_tokenizer.md`), not only the Python backends.
6. A single engine instance/session does not become faster under concurrent
   multi-threaded load, on either device or over real HTTP — throughput remains flat
   as concurrency increases, since one shared session serializes concurrent requests
   rather than parallelizing them (`docs/concurrency_experiment.md`).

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

**[`docs/reproducing.md`](docs/reproducing.md)** documents the complete path from a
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

GPU support additionally requires a CUDA Toolkit, MSVC, cuDNN, and Triton toolchain;
see [`docs/cuda_setup.md`](docs/cuda_setup.md) for the rationale behind each
requirement and the failure modes that result from omitting it.

## Methodology notes

- Every performance number follows a correctness check: the C++ engine's output is
  parity-validated against the HF reference before its speed is compared
  (approximately 5.7e-6 CPU / 0.004 GPU absolute error).
- No synthetic latency or reward formulas remain anywhere in the current codebase. An
  earlier scaffold contained some (a fake Triton baseline, placeholder tokenizer
  scores); these were identified and replaced with real measurements rather than
  patched over.
- Every headline number is reported as a mean with a 95% confidence interval across
  independent process launches, not a single run's point estimate
  (`docs/statistical_rigor.md`).

## Limitations

### Closed gaps

- `torch.compile`'s batch>1 path was not independently correctness-checked at first
  (it shares a code path with the already-validated HF eager batching); this has
  since been fixed: `models/validation/validate_torch_compile_batching.py` confirms
  2.4e-7 max absolute error at batch=4 versus batch=1, within the same noise floor as
  every other batching check.
- FastAPI now supports batching as well (`/score_batch`, validated to 3.6e-7 max
  absolute error versus batch=1); this was a documented gap, now closed.
- The backup model's ONNX export originally showed a real, unresolved numerical
  discrepancy against its PyTorch reference, root-caused to a missing
  `token_type_ids` export input (Electra has real segment embeddings; DeBERTa does
  not, so only Electra was affected) and subsequently fixed. Both models are now
  parity-validated to the same approximately 1e-5 noise floor
  (`docs/backup_model_check.md`).
- The C++ engine's native tokenizer previously supported SentencePiece only. A native
  WordPiece tokenizer was added and validated token-for-token against HF's reference
  tokenizer (60/60 dataset rows match exactly, including a real truncation-strategy
  bug identified and fixed in the process), so Electra now runs the full C++ path as
  well (`docs/wordpiece_tokenizer.md`).
- Concurrent-load benchmarking was added (`docs/concurrency_experiment.md`): a single
  shared engine instance does not scale throughput under concurrency on CPU, GPU, or
  over real HTTP.
- Batching and ablation sweeps were rerun on Electra's C++ path (yielding the same
  conclusions as DeBERTa in both cases), and batching was rerun at 150 rows (2.5x the
  primary sample size, with results matching within noise). See the "Rerun on
  Electra's C++ path" and "Rerun at 2.5x scale" sections of
  `docs/batching_experiment.md` and `docs/ablations_experiment.md`.
- Multiple independent engine instances under concurrent load were evaluated (via a
  new `--multi-instance` flag). The finding reverses the earlier expectation that
  this would be the more realistic path to throughput scaling: it performs worse, not
  better. Eight independent GPU sessions exceed this machine's 6 GB of VRAM and crash
  outright; at lower concurrency the process does not crash but is 15-27x slower than
  a single shared session. On CPU, no crash occurs, but throughput degrades to 30-60%
  of the shared-instance figure as concurrency increases, consistent with N
  independent thread pools oversubscribing the same physical cores. See "Rerun on
  Electra, and with multiple independent engine instances" in
  `docs/concurrency_experiment.md`.

### Future work

- **Single reference machine.** This environment provides access to exactly one
  development machine, not a second physical or cloud machine against which to
  cross-validate cross-hardware generalization claims. Whether the CPU-versus-GPU
  result, the ONNX-Runtime-versus-eager-mode finding, and related conclusions hold on
  server-class hardware, a different CPU microarchitecture, or a different operating
  system remains untested and should be stated as a limitation rather than implied to
  have been checked. A larger, independently-sampled 150-row dataset confirms the
  core finding holds at 2.5x the primary sample size
  (`docs/dataset_scale_robustness.md`), which is the closest available substitute for
  a genuine multi-machine check.
- **Multiple engine instances across processes** (rather than threads within a single
  process) were not evaluated. This would not be expected to change the GPU-VRAM or
  CPU-core-contention findings above, since those reflect hardware limits rather than
  a threading artifact, but process-level isolation remains untested.
- **Concurrency measurements (shared and multi-instance) are single-run**, unlike the
  primary latency comparison's 3-5 independent launches with confidence intervals
  (`docs/statistical_rigor.md`); they should be treated as directional rather than
  confidence-interval-backed.

### Out of scope

- Training-time RLHF loop integration beyond the existing
  `python/integrations/openrlhf` adapter. This project benchmarks inference, not
  end-to-end training throughput.
- Multi-GPU and distributed serving.
- Model architectures beyond the two OpenAssistant reward models evaluated here.
- **Triton Inference Server.** An earlier scaffold version of this repository
  included a `TritonBaseline` that computed latency and reward from a hardcoded
  formula rather than running Triton at all; it was removed rather than fixed, since
  a genuine comparison requires a running Docker Desktop instance and a multi-GB
  `tritonserver` image pull, neither of which was available in this environment. If
  added in future work, it must run a real Triton server against the exported ONNX
  model rather than a synthetic stand-in.

## License

See individual model cards on Hugging Face for model licensing.
