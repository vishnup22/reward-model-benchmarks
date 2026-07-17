# Findings

Consolidated results. Full methodology and raw data for each finding live in `docs/`;
this is the summary.

## 1. Correctness

The C++ engine's ONNX Runtime output matches the Hugging Face reference within:

| device | max abs error | mean abs error |
|---|---|---|
| CPU | 5.7e-6 | 3.8e-6 |
| GPU | 4.2e-3 | 1.9e-3 |

GPU error is larger because CUDA kernels accumulate in a different order than CPU
kernels, not because of a bug. Every speed comparison below only means something
because this check held first.

## 2. Main latency comparison (p50, mean ± 95% CI across independent runs)

| system | CPU (ms) | GPU (ms) |
|---|---|---|
| RLHFast C++ engine | 335.9 [297.7, 374.0] | 27.4 [24.3, 30.5] |
| HF eager (PyTorch) | 602.4 [551.3, 653.4] | 57.2 [50.0, 64.4] |
| FastAPI | 581.6 [570.4, 592.9] | 62.8 [52.8, 72.9] |
| torch.compile | 628.8 [613.7, 644.0] | 19.0 [17.6, 20.3] |

The C++ engine's CPU advantage is unambiguous: no confidence interval overlaps with
any Python baseline. On GPU it beats HF eager and FastAPI just as clearly, but
`torch.compile` genuinely edges it out at the median (non-overlapping confidence
intervals), which is real, not noise.

## 3. Why the C++ engine is faster

Wiring up the unused Python ONNX Runtime backend isolates the variable: is this a
C++-vs-Python effect, or an ONNX-Runtime-vs-PyTorch-eager-mode effect?

| system | p50 (ms) |
|---|---|
| C++ engine (ONNX Runtime, C++) | 335.9 |
| Python ONNX Runtime (same model, same library, Python) | ~349 (341.9 / 356.2 / 349.1 across 3 runs) |
| HF eager (PyTorch, Python) | 602.4 |

Calling the identical ONNX Runtime session from Python costs the same as calling it
from C++. **The speedup is the inference runtime, not the language.** The C++
implementation's own contribution is narrower: real native-tokenization savings and no
measurable effect from zero-copy or preallocation (Section 4).

## 4. Ablations

| change | effect |
|---|---|
| Native C++ tokenizer vs Python `AutoTokenizer` | Real: 64.3μs vs 245.8μs p50 (~3.8x) |
| Zero-copy tensor construction | No effect, indistinguishable from run-to-run process noise |
| Buffer preallocation | No effect, same noise floor |

The zero-copy/preallocation null result survived a specific check: an initial run
showed an apparent ~10% CPU speedup, which disappeared when the identical baseline was
rerun several more times and showed the same spread. A ~1KB copy and one or two heap
allocations are three to five orders of magnitude smaller than a transformer forward
pass. This was always the expected outcome, now confirmed rather than assumed.

## 5. Batching

`batch_sizes` was declared in every config from the start but never implemented until
this work. Real batching (padded multi-sequence tensors, single forward pass per
batch) was added to every system, C++ engine, HF eager, Python ONNX Runtime, and
`torch.compile`, and correctness-validated against batch=1 (bit-identical to ~1e-6
level in every case).

Throughput (rows/sec), naive (arrival-order) vs length-bucketed batch scheduling:

| batch size | C++ naive | C++ bucketed | HF naive | HF bucketed | Py-ONNX naive | Py-ONNX bucketed |
|---|---|---|---|---|---|---|
| 1 | 3.10 | n/a | 1.22 | n/a | 2.84 | n/a |
| 2 | 0.61 | 2.89 | 0.43 | 1.86 | 0.53 | 2.19 |
| 4 | 0.48 | 2.83 | 0.39 | 2.06 | 0.49 | 2.82 |
| 8 | 0.40 | 2.43 | 0.38 | 1.95 | 0.43 | 2.77 |

GPU (C++ engine only tested):

| batch size | naive (rows/s) | bucketed (rows/s) |
|---|---|---|
| 1 | 39.8 | n/a |
| 2 | 11.1 | 51.5 |
| 4 | 10.8 | 52.1 |
| 8 | 10.0 | 53.7 |

Two findings, both holding across every language and backend tested:

- **Naive batching backfires**, on CPU and GPU, in every system. One long sequence in
  a batch forces the whole batch to pad up to it. Throughput drops 40-70% and gets
  *worse*, not better, as batch size grows.
- **Length-aware scheduling only pays off on GPU.** Bucketed CPU throughput never
  exceeds batch=1. It stays flat, because ONNX Runtime's CPU backend has no real
  batch-parallelism to exploit; total compute scales with total tokens regardless of
  batching. Bucketed GPU throughput improves ~35% over batch=1 and keeps climbing with
  batch size, since the GPU has spare parallel compute to use.

## 6. Statistical rigor

Every number above is a mean across 3-5 independent process launches, not just
repeated calls within one process, because rerunning an identical config as a fresh
process showed real spread large enough to be mistaken for a code effect. That
spread-check itself caught a real bug: a missing `--output-dir` flag caused one
config to silently read stale data from hours earlier, which showed up as a
suspiciously zero-width confidence interval, the tell that something was wrong before
the fix produced a normal, non-degenerate CI.

Dataset-sampling robustness: rebuilding the 60-row dataset with two different random
seeds reproduced the same ratios (C++ engine ~1.7-1.8x faster than HF eager,
consistent across all three samples). The findings aren't an artifact of which
specific rows got sampled from the source data.

## 7. Generalization: a second model (Electra)

Repeating the core latency comparison on
`OpenAssistant/reward-model-electra-large-discriminator` (WordPiece tokenizer, not
SentencePiece; at this point scoped to the Python backends since the C++ engine's
native tokenizer didn't yet support this architecture):

| system | DeBERTa-v3 p50 (ms) | Electra-large p50 (ms) |
|---|---|---|
| HF eager | 602.4 | 1351.0 |
| Python ONNX Runtime | ~349 | 290.3 |
| torch.compile | 628.8 | 334.1 |

The ONNX-Runtime-vs-eager-mode finding generalizes and is *larger* on the second model
(~4.7x vs ~1.7x). Electra's ONNX export originally showed a real (not noise-level)
0.003-0.1 absolute reward discrepancy against the PyTorch reference, root-caused
(`docs/backup_model_check.md`) to a missing `token_type_ids` input in the export
wrapper: Electra has real segment embeddings (`type_vocab_size=2`) and every
response-side token was silently defaulting to segment 0. Fixed by always exporting
`token_type_ids`; Electra's max abs error is now 2.9e-5, in the same noise-floor range
as DeBERTa's 1.1e-5. Latency numbers above are unaffected by the fix.

## 8. Closed gaps: batching correctness, WordPiece tokenizer, concurrency, dataset scale

Six gaps flagged after the work above were closed rather than left open:

- **FastAPI batching**: added a real `/score_batch` endpoint
  (`python/baseline_wrappers/fastapi_baseline.py`), validated to 3.6e-7 max abs error
  vs batch=1.
- **`torch.compile` batch>1 correctness**: independently validated
  (`models/validation/validate_torch_compile_batching.py`), 2.4e-7 max abs error at
  batch=4 vs batch=1, same noise floor as every other system.
- **Electra's WordPiece tokenizer, natively in C++**:
  `cpp/tokenization/wordpiece_tokenizer.{h,cpp}` (`docs/wordpiece_tokenizer.md`).
  Token-for-token validated against HF's real tokenizer on all 60 dataset rows (60/60
  match), which caught and fixed a real bug (missing truncation at Electra's
  `model_max_length=512`, which DeBERTa never triggers since it has no max length
  set). End-to-end reward parity: 2.89e-5 max abs error, the same noise floor as every
  other check.
- **Concurrent-load benchmarking**: `--concurrency N` in
  `cpp/benchmarks/benchmark_main.cpp` and `scripts/run/run_concurrent_fastapi.py`
  (`docs/concurrency_experiment.md`). Finding: throughput stays flat as concurrency
  increases from 2 to 8 on CPU, GPU, and over real HTTP, since a single shared engine
  instance or session serializes concurrent requests rather than running them in
  parallel.
- **Dataset scale**: an independently-sampled 150-row dataset (2.5x the primary 60
  rows, same real-data sampling method) confirms the core ONNX-Runtime-vs-eager-mode
  finding holds at a larger N (`docs/dataset_scale_robustness.md`).

## 9. Closed gaps: Electra batching/ablation, 150-row batching, multi-instance concurrency

Three more gaps flagged in the previous round, closed:

- **Batching and ablation, rerun on Electra's C++ path**: same conclusions as DeBERTa
  in both cases. Naive batching backfires, bucketing only pays off on GPU
  (`docs/batching_experiment.md`); zero-copy and preallocation show no effect
  distinguishable from noise (`docs/ablations_experiment.md`).
- **Batching, rerun at 150 rows**: throughput numbers match the primary 60-row sweep
  within noise (for example, CPU naive batch=8: 0.40 rows/s at 60 rows vs 0.42 at 150;
  GPU bucketed batch=8: 53.7 rows/s at 60 rows vs 56.4 at 150). Not an artifact of the
  smaller sample (`docs/batching_experiment.md`). Ablation wasn't rerun at 150 rows,
  since its fixed-single-row-200-trials methodology is dataset-size-invariant by
  construction, so there's nothing new to test by changing the dataset.
- **Multiple independent engine instances**: a new `--multi-instance` flag gives each
  concurrent worker its own `RewardEngine`/ONNX Runtime session instead of sharing
  one. The finding is a genuine surprise compared to the earlier guess that multiple
  instances would be "the more realistic path to throughput scaling": **it's worse,
  not better**. On GPU, 8 independent sessions exceed this machine's 6144 MiB VRAM and
  fail every launch (`BFCArena::AllocateRawInternal` allocation failure); a follow-up
  check found this ceiling is actually lower, around 4 to 5 concurrent sessions for
  DeBERTa on this card, since concurrency 5, 6, and 7 fail the same way. At
  concurrency levels that do complete, multi-instance throughput is still much worse
  than one shared session (about 19x worse for DeBERTa at concurrency=2, and Electra
  collapses the same way once it reaches concurrency=4). On CPU, no crash, but
  throughput degrades as concurrency grows, consistent with N independent intra-op
  thread pools oversubscribing the same physical cores. Real throughput scaling on
  this hardware still comes only from length-aware batching, not any flavor of
  concurrency (`docs/concurrency_experiment.md`).
- **Multi-instance and shared concurrency numbers now have confidence intervals**:
  the sweep above was rerun with 5 independent process launches per config, same
  methodology as the rest of the study, for concurrency levels 2, 4, and 8. Latency
  and throughput means with 95% CI are in `docs/concurrency_experiment.md` and
  `experiments/tables/repeated_concurrency_summary.json`. The GPU crash used to take
  the whole process down with an unhandled exception and no clear error message;
  `cpp/benchmarks/benchmark_main.cpp` now catches it and reports a normal failed run
  with a clear message instead, so the crash shows up as an expected, counted failure
  rather than a process abort. This does not change the result: concurrency=8
  multi-instance on GPU still fails every time, since it is a genuine VRAM limit, not
  a bug.

## Future work

- Single reference machine remains a real limitation for cross-hardware
  generalization claims. This environment has access to exactly one development
  machine, not a second one to check against (see `docs/dataset_scale_robustness.md`
  for what was checked instead).
- Multiple engine instances *across processes* (rather than threads within one
  process) weren't tried. This shouldn't change the GPU VRAM or CPU core contention
  findings above, since those are hardware limits, but process-level isolation is
  still untested.
- The exact GPU VRAM ceiling for multi-instance concurrency (somewhere between 4 and
  5 independent sessions for DeBERTa on this card) was found with quick single-run
  checks at concurrency 5, 6, and 7, not the full CI methodology. Levels 2, 4, and 8
  are now CI-backed (see above), but the precise boundary is a directional check, not
  a rigorous result, and could shift with a different GPU or driver state.

## Out of scope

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
