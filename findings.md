# Findings

Consolidated results. Full methodology and raw data for each finding lives in
`docs/`; this is the summary.

## 1. Correctness

The C++ engine's ONNX Runtime output matches the Hugging Face reference within:

| device | max abs error | mean abs error |
|---|---|---|
| CPU | 5.7e-6 | 3.8e-6 |
| GPU | 4.2e-3 | 1.9e-3 |

GPU error is larger because CUDA kernels accumulate in a different order than CPU
kernels, not because of a bug. Every speed comparison below is only meaningful because
this held first.

## 2. Main latency comparison (p50, mean ± 95% CI across independent runs)

| system | CPU (ms) | GPU (ms) |
|---|---|---|
| RLHFast C++ engine | 335.9 [297.7, 374.0] | 27.4 [24.3, 30.5] |
| HF eager (PyTorch) | 602.4 [551.3, 653.4] | 57.2 [50.0, 64.4] |
| FastAPI | 581.6 [570.4, 592.9] | 62.8 [52.8, 72.9] |
| torch.compile | 628.8 [613.7, 644.0] | 19.0 [17.6, 20.3] |

The C++ engine's CPU advantage is unambiguous — no CI overlaps with any Python
baseline. On GPU it beats HF eager and FastAPI just as clearly, but `torch.compile`
genuinely edges it out at the median (non-overlapping CIs) — real, not noise.

## 3. Why the C++ engine is actually faster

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
measurable effect from zero-copy/preallocation (next section).

## 4. Ablations

| change | effect |
|---|---|
| Native C++ tokenizer vs Python `AutoTokenizer` | Real: 64.3μs vs 245.8μs p50 (~3.8x) |
| Zero-copy tensor construction | No effect — indistinguishable from run-to-run process noise |
| Buffer preallocation | No effect — same noise floor |

The zero-copy/preallocation null result survived a specific check: an initial run
showed an apparent ~10% CPU speedup, which disappeared when the identical baseline was
rerun several more times and showed the same spread. A ~1KB copy and one or two heap
allocations are 3-5 orders of magnitude smaller than a transformer forward pass — this
was always the expected outcome, now confirmed rather than assumed.

## 5. Batching

`batch_sizes` was declared in every config from the start but never implemented until
this work. Real batching (padded multi-sequence tensors, single forward pass per
batch) was added to every system — C++ engine, HF eager, Python ONNX Runtime,
`torch.compile` — and correctness-validated against batch=1 (bit-identical to ~1e-6
level in every case).

Throughput (rows/sec), naive (arrival-order) vs length-bucketed batch scheduling:

| batch size | C++ naive | C++ bucketed | HF naive | HF bucketed | Py-ONNX naive | Py-ONNX bucketed |
|---|---|---|---|---|---|---|
| 1 | 3.10 | — | 1.22 | — | 2.84 | — |
| 2 | 0.61 | 2.89 | 0.43 | 1.86 | 0.53 | 2.19 |
| 4 | 0.48 | 2.83 | 0.39 | 2.06 | 0.49 | 2.82 |
| 8 | 0.40 | 2.43 | 0.38 | 1.95 | 0.43 | 2.77 |

GPU (C++ engine only tested):

| batch size | naive (rows/s) | bucketed (rows/s) |
|---|---|---|
| 1 | 39.8 | — |
| 2 | 11.1 | 51.5 |
| 4 | 10.8 | 52.1 |
| 8 | 10.0 | 53.7 |

Two findings, both holding across every language/backend tested:

- **Naive batching backfires**, on CPU and GPU, in every system. One long sequence in
  a batch forces the whole batch to pad up to it — throughput drops 40-70% and gets
  *worse*, not better, as batch size grows.
- **Length-aware scheduling only pays off on GPU.** Bucketed CPU throughput never
  exceeds batch=1 — it stays flat, because ONNX Runtime's CPU backend has no real
  batch-parallelism to exploit; total compute scales with total tokens regardless of
  batching. Bucketed GPU throughput improves ~35% over batch=1 and keeps climbing with
  batch size, since the GPU has spare parallel compute to use.

## 6. Statistical rigor

Every number above is a mean across 3-5 independent process launches (not just
repeated calls within one process), because rerunning an identical config as a fresh
process showed real spread large enough to be mistaken for a code effect. That
spread-check itself caught a real bug: a missing `--output-dir` flag caused one
config to silently read stale data from hours earlier, which showed up as a
suspiciously *zero-width* confidence interval — the tell that something was wrong
before the fix produced a normal, non-degenerate CI.

Dataset-sampling robustness: rebuilding the 60-row dataset with two different random
seeds reproduced the same ratios (C++ engine ~1.7-1.8x faster than HF eager,
consistent across all three samples) — the findings aren't an artifact of which
specific rows got sampled from the source data.

## 7. Generalization: a second model (Electra)

Repeating the core latency comparison on `OpenAssistant/reward-model-electra-large-discriminator`
(WordPiece tokenizer, not SentencePiece — scoped to the Python backends since the C++
engine's native tokenizer doesn't support this architecture yet):

| system | DeBERTa-v3 p50 (ms) | Electra-large p50 (ms) |
|---|---|---|
| HF eager | 602.4 | 1351.0 |
| Python ONNX Runtime | ~349 | 290.3 |
| torch.compile | 628.8 | 334.1 |

The ONNX-Runtime-vs-eager-mode finding generalizes and is *larger* on the second
model (~4.7x vs ~1.7x). Open issue found in the process: Electra's ONNX export shows a
real (not noise-level) 0.003-0.1 absolute reward discrepancy against the PyTorch
reference, confirmed on identical input tensors and not explained by the usual
GELU-approximation mismatch. This doesn't affect the latency comparison above, but the
reward *values* from that export shouldn't be trusted for anything precision-sensitive
until root-caused.

## What's still open

- FastAPI has no batching (would need an HTTP request-schema change, not attempted)
- `torch.compile`'s batching wasn't independently correctness-checked at batch>1
  (same code path as the already-validated HF eager batching, so low risk, but not
  directly tested)
- Electra's parity gap is unresolved
- No WordPiece tokenizer in the C++ engine, so Electra can't use it
- Single reference machine; 60-row dataset (adequate for what's tested here, modest
  for claims of broader generalization)
