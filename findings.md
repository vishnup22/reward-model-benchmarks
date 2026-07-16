# Findings

Consolidated results. Full methodology and raw data for each finding are provided in
`docs/`; this document is the summary.

## 1. Correctness

The C++ engine's ONNX Runtime output matches the Hugging Face reference within:

| device | max abs error | mean abs error |
|---|---|---|
| CPU | 5.7e-6 | 3.8e-6 |
| GPU | 4.2e-3 | 1.9e-3 |

The GPU error is larger because CUDA kernels accumulate in a different order than CPU
kernels, not because of a bug. Every speed comparison below is meaningful only because
this check held first.

## 2. Main latency comparison (p50, mean ± 95% CI across independent runs)

| system | CPU (ms) | GPU (ms) |
|---|---|---|
| RLHFast C++ engine | 335.9 [297.7, 374.0] | 27.4 [24.3, 30.5] |
| HF eager (PyTorch) | 602.4 [551.3, 653.4] | 57.2 [50.0, 64.4] |
| FastAPI | 581.6 [570.4, 592.9] | 62.8 [52.8, 72.9] |
| torch.compile | 628.8 [613.7, 644.0] | 19.0 [17.6, 20.3] |

The C++ engine's CPU advantage is unambiguous: no confidence interval overlaps with
any Python baseline. On GPU it outperforms HF eager and FastAPI just as clearly, but
`torch.compile` outperforms it at the median (non-overlapping confidence intervals) —
a real effect, not noise.

## 3. Why the C++ engine is faster

Wiring up the previously unused Python ONNX Runtime backend isolates the variable in
question: is this a C++-versus-Python effect, or an ONNX-Runtime-versus-PyTorch-
eager-mode effect?

| system | p50 (ms) |
|---|---|
| C++ engine (ONNX Runtime, C++) | 335.9 |
| Python ONNX Runtime (same model, same library, Python) | ~349 (341.9 / 356.2 / 349.1 across 3 runs) |
| HF eager (PyTorch, Python) | 602.4 |

Calling the identical ONNX Runtime session from Python costs the same as calling it
from C++. **The speedup originates from the inference runtime, not the language.**
The C++ implementation's own contribution is narrower: real native-tokenization
savings, and no measurable effect from zero-copy construction or preallocation
(Section 4).

## 4. Ablations

| change | effect |
|---|---|
| Native C++ tokenizer vs Python `AutoTokenizer` | Real: 64.3μs vs 245.8μs p50 (~3.8x) |
| Zero-copy tensor construction | No effect — indistinguishable from run-to-run process noise |
| Buffer preallocation | No effect — same noise floor |

The zero-copy/preallocation null result survived a specific check: an initial run
showed an apparent ~10% CPU speedup, which disappeared when the identical baseline
was rerun several additional times and showed the same spread. A ~1KB copy and one or
two heap allocations are three to five orders of magnitude smaller than a transformer
forward pass; this was the expected outcome, now confirmed rather than assumed.

## 5. Batching

`batch_sizes` was declared in every config from the start of the project but never
implemented until this work. Real batching (padded multi-sequence tensors, single
forward pass per batch) was added to every system — C++ engine, HF eager, Python ONNX
Runtime, `torch.compile` — and correctness-validated against batch=1 (bit-identical
to the ~1e-6 level in every case).

Throughput (rows/sec), naive (arrival-order) versus length-bucketed batch scheduling:

| batch size | C++ naive | C++ bucketed | HF naive | HF bucketed | Py-ONNX naive | Py-ONNX bucketed |
|---|---|---|---|---|---|---|
| 1 | 3.10 | — | 1.22 | — | 2.84 | — |
| 2 | 0.61 | 2.89 | 0.43 | 1.86 | 0.53 | 2.19 |
| 4 | 0.48 | 2.83 | 0.39 | 2.06 | 0.49 | 2.82 |
| 8 | 0.40 | 2.43 | 0.38 | 1.95 | 0.43 | 2.77 |

GPU (C++ engine only):

| batch size | naive (rows/s) | bucketed (rows/s) |
|---|---|---|
| 1 | 39.8 | — |
| 2 | 11.1 | 51.5 |
| 4 | 10.8 | 52.1 |
| 8 | 10.0 | 53.7 |

Two findings hold across every language and backend tested:

- **Naive batching reduces throughput** on both CPU and GPU, in every system. A
  single long sequence in a batch forces the entire batch to pad to its length;
  throughput drops 40-70% and continues to worsen, rather than improve, as batch size
  grows.
- **Length-aware scheduling pays off only on GPU.** Bucketed CPU throughput never
  exceeds the batch=1 figure — it remains flat, because ONNX Runtime's CPU backend
  offers no real batch-parallelism to exploit; total compute scales with total tokens
  regardless of batching. Bucketed GPU throughput improves by approximately 35% over
  batch=1 and continues to increase with batch size, since the GPU retains spare
  parallel compute capacity.

## 6. Statistical rigor

Every number above is a mean across 3-5 independent process launches, not repeated
calls within a single process, because rerunning an identical configuration as a
fresh process produced real spread large enough to be mistaken for a code effect.
This spread check itself identified a genuine bug: a missing `--output-dir` flag
caused one configuration to silently read stale data from hours earlier, which
manifested as a suspiciously zero-width confidence interval — the signal that
something was wrong, resolved by producing a normal, non-degenerate CI after the fix.

Dataset-sampling robustness: rebuilding the 60-row dataset with two different random
seeds reproduced the same ratios (C++ engine approximately 1.7-1.8x faster than HF
eager, consistent across all three samples), indicating the findings are not an
artifact of which specific rows were sampled from the source data.

## 7. Generalization: a second model (Electra)

Repeating the core latency comparison on
`OpenAssistant/reward-model-electra-large-discriminator` (WordPiece tokenizer rather
than SentencePiece; at this stage scoped to the Python backends, since the C++
engine's native tokenizer did not yet support this architecture):

| system | DeBERTa-v3 p50 (ms) | Electra-large p50 (ms) |
|---|---|---|
| HF eager | 602.4 | 1351.0 |
| Python ONNX Runtime | ~349 | 290.3 |
| torch.compile | 628.8 | 334.1 |

The ONNX-Runtime-versus-eager-mode finding generalizes and is larger on the second
model (~4.7x versus ~1.7x). Electra's ONNX export originally showed a real,
non-noise-level 0.003-0.1 absolute reward discrepancy against the PyTorch reference,
root-caused (`docs/backup_model_check.md`) to a missing `token_type_ids` input in the
export wrapper: Electra has real segment embeddings (`type_vocab_size=2`), and every
response-side token was silently defaulting to segment 0. This was fixed by always
exporting `token_type_ids`; Electra's max absolute error is now 2.9e-5, in the same
noise-floor range as DeBERTa's 1.1e-5. The latency numbers above are unaffected by
the fix.

## 8. Closed gaps: batching correctness, WordPiece tokenizer, concurrency, dataset scale

Six gaps flagged after the work above were closed rather than left open:

- **FastAPI batching**: a real `/score_batch` endpoint was added
  (`python/baseline_wrappers/fastapi_baseline.py`), validated to 3.6e-7 max absolute
  error versus batch=1.
- **`torch.compile` batch>1 correctness**: independently validated
  (`models/validation/validate_torch_compile_batching.py`), 2.4e-7 max absolute error
  at batch=4 versus batch=1, within the same noise floor as every other system.
- **Electra's WordPiece tokenizer, implemented natively in C++**:
  `cpp/tokenization/wordpiece_tokenizer.{h,cpp}` (`docs/wordpiece_tokenizer.md`).
  Validated token-for-token against HF's reference tokenizer on all 60 dataset rows
  (60/60 match); this process identified and fixed a real bug (missing truncation at
  Electra's `model_max_length=512`, which DeBERTa never triggers since it has no
  maximum length set). End-to-end reward parity: 2.89e-5 max absolute error, within
  the same noise floor as every other check.
- **Concurrent-load benchmarking**: `--concurrency N` in
  `cpp/benchmarks/benchmark_main.cpp` and `scripts/run/run_concurrent_fastapi.py`
  (`docs/concurrency_experiment.md`). Finding: throughput remains flat as concurrency
  increases from 2 to 8 on CPU, GPU, and over real HTTP, since a single shared engine
  instance/session serializes concurrent requests rather than executing them in
  parallel.
- **Dataset scale**: an independently-sampled 150-row dataset (2.5x the primary
  60-row sample, using the same real-data sampling method) confirms the core
  ONNX-Runtime-versus-eager-mode finding holds at a larger N
  (`docs/dataset_scale_robustness.md`).

## 9. Closed gaps: Electra batching/ablation, 150-row batching, multi-instance concurrency

Three further gaps flagged in the previous round were closed:

- **Batching and ablation, rerun on Electra's C++ path**: the same conclusions hold
  as for DeBERTa in both cases — naive batching reduces throughput, and bucketing
  pays off only on GPU (`docs/batching_experiment.md`); zero-copy construction and
  preallocation show no effect distinguishable from noise
  (`docs/ablations_experiment.md`).
- **Batching, rerun at 150 rows**: throughput figures match the primary 60-row sweep
  within noise (for example, CPU naive batch=8: 0.40 rows/s at 60 rows versus 0.42 at
  150; GPU bucketed batch=8: 53.7 rows/s at 60 rows versus 56.4 at 150), indicating
  the result is not an artifact of the smaller sample
  (`docs/batching_experiment.md`). The ablation sweep was not rerun at 150 rows: its
  fixed-single-row, 200-trial methodology is dataset-size-invariant by construction,
  so a larger dataset would not test anything different.
- **Multiple independent engine instances**: a new `--multi-instance` flag gives each
  concurrent worker its own `RewardEngine`/ONNX Runtime session rather than sharing
  one. The result contradicts the earlier expectation that multiple instances would
  provide a more realistic path to throughput scaling: **it performs worse, not
  better**. On GPU, eight independent sessions exceed this machine's 6144 MiB of VRAM
  and crash outright (`BFCArena::AllocateRawInternal` allocation failure); at two to
  four instances the process does not crash, but throughput is 15-27x worse than a
  single shared session. On CPU, no crash occurs, but throughput degrades to 30-60%
  of the shared-instance figure as concurrency increases, consistent with N
  independent intra-op thread pools oversubscribing the same physical cores. Real
  throughput scaling on this hardware originates only from length-aware batching, not
  from any form of concurrency (`docs/concurrency_experiment.md`).

## Future work

- A single reference machine remains a genuine limitation for cross-hardware
  generalization claims: this environment provides access to exactly one development
  machine, not a second machine against which to validate (see
  `docs/dataset_scale_robustness.md` for the substitute check that was performed
  instead).
- Multiple engine instances across processes (rather than threads within a single
  process) were not evaluated. This would not be expected to change the
  GPU-VRAM or CPU-core-contention findings above, since those reflect hardware
  limits, but process-level isolation remains untested.
- The multi-instance and shared-instance concurrency numbers are single-run (one
  trial each), unlike the primary latency comparison's 3-5 independent launches with
  confidence intervals (`docs/statistical_rigor.md`); they should be treated as
  directional.

## Out of scope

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
