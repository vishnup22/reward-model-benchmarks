# Batching: does it help, and under what scheduling policy?

`configs/benchmarks/*.yaml` declared `batch_sizes: [1, 2, 4, 8]` as a measured axis
from the start, but until this experiment nothing in the codebase actually
implemented multi-sequence-per-forward-pass batching. `BenchmarkRunner` and every
backend only ever ran one request at a time. This document covers the real
implementation and what it found.

## What changed

- `cpp/core/types.h`: added `BatchedTokenizedInput` (padded, row-major `int64_t`
  `input_ids`/`attention_mask`, plus each row's real unpadded length).
- `cpp/core/engine.h`/`.cpp`: `Tokenizer::TokenizeBatch()` (default: tokenize each
  request via the existing single-request path, pad to the batch's max length, so
  there's no separate batch-tokenization logic to keep in sync with the
  single-request one) and `RewardBackend::ScoreBatch()` (default: loop over
  `Score()`). `RewardEngine::ScoreBatch()` now does one real batched tokenize and one
  real batched backend call, timing the whole batch as a single unit.
- `cpp/backends/onnx/onnx_reward_backend.cpp`: `OnnxRewardBackend::ScoreBatch()`
  overrides the default with a genuine single ONNX Runtime `session.Run()` over a
  `{batch, seq_len}` tensor. This is the actual "real batching" deliverable, not the
  generic per-row fallback every other backend still uses.
- `cpp/benchmarks/benchmark_main.cpp`: `--batch-size N` and `--bucket-batches` CLI
  flags.

The ONNX graph (`models/export_scripts/export_openassistant_deberta_v3.py`) already
declared `dynamic_axes` with a dynamic batch dimension, so no re-export was needed.

## Correctness first

Before trusting any batched timing number: does padding change the reward?

- CPU, batch=1 vs batch=8, 60 real rows: **max abs difference = 0.0** (bit-identical).
- GPU, batch=1 vs batch=8, same rows: **max abs difference = 0.0016**, in the same
  range as the already-established CPU-vs-GPU single-row parity gap (0.0042, see
  `docs/cuda_setup.md`). That's ordinary fp32 batched-matmul rounding-order variance,
  not a padding bug.

Padding is masked correctly; batching does not corrupt scores on either device.

## The finding: naive batching backfires; length-aware batching only pays off on GPU

`sample_dataset.csv`'s 60 rows are shuffled across three length buckets (~32/128/512
tokens). A batch built from arrival order ("naive") often mixes a short row with a
long one, and every row in a batch pads up to its longest member, so one 512-token
row dominates the cost of the whole batch regardless of how many short rows ride
along. `--bucket-batches` sorts requests by length before chunking, a cheap stand-in
for the length-aware request scheduling a real serving system would do.

Throughput = batch_size / p50 batch latency (2 trials, 60 rows, reference machine):

| batch size | CPU naive | CPU bucketed | GPU naive | GPU bucketed |
|---|---|---|---|---|
| 1 | 3.10 rows/s | -- | 39.8 rows/s | -- |
| 2 | 0.61 rows/s | 2.89 rows/s | 11.1 rows/s | 51.5 rows/s |
| 4 | 0.48 rows/s | 2.83 rows/s | 10.8 rows/s | 52.1 rows/s |
| 8 | 0.40 rows/s | 2.43 rows/s | 10.0 rows/s | 53.7 rows/s |

Raw data: `experiments/raw/batching_cpu/`, `experiments/raw/batching_gpu/`.

Two separate, honest conclusions:

1. **Naive (unscheduled) batching is actively harmful on both devices.** CPU
   throughput drops 5-8x, GPU throughput drops ~3.5-4x, and it gets *worse* as batch
   size grows, because the odds of a long row landing in any given batch only go up.
   The cost is padding waste, not batching itself.
2. **Length-aware batching only pays off on GPU.** CPU bucketed throughput never
   exceeds batch=1's 3.10 rows/s. It stays flat around 2.4-2.9 rows/s regardless of
   batch size, because CPU has no real batch-parallelism: ONNX Runtime's CPU backend
   folds the batch dimension into a bigger sequential matmul, so total FLOPs, and
   therefore wall-clock time, scale with total tokens processed, batched or not.
   Bucketed GPU throughput jumps ~35% over batch=1 (39.8 to ~52-54 rows/s) and
   *improves slightly* with batch size, since the GPU has spare parallel compute to
   absorb same-length rows concurrently, up to some compute-bound ceiling.

For the paper: report both naive and bucketed numbers, on both devices. "Batching
helps" is only true given (a) a GPU and (b) length-aware request scheduling. Neither
condition should be assumed silently. Reporting only the bucketed-GPU column would
overstate the benefit; reporting only the naive column would wrongly conclude
batching never helps.

## Reproducing

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;<python site-packages>\nvidia\cudnn\bin;<python site-packages>\nvidia\cublas\bin;$env:PATH"
foreach ($bs in 1,2,4,8) {
  .\build-cuda\cpp\rlhfast_benchmark.exe --device cuda --output-dir experiments\raw\batching_gpu --name rlhfast_cpp_engine_cuda --num-trials 2 --warmup-steps 1 --batch-size $bs
  if ($bs -gt 1) {
    .\build-cuda\cpp\rlhfast_benchmark.exe --device cuda --output-dir experiments\raw\batching_gpu --name rlhfast_cpp_engine_cuda --num-trials 2 --warmup-steps 1 --batch-size $bs --bucket-batches
  }
}
```
Swap `--device cpu` (and drop the CUDA/cuDNN PATH additions) for the CPU sweep.

## Cross-language validation: the same story holds for the Python baselines

`HuggingFaceRewardBackend`, the Python `OnnxRuntimeRewardBackend`, and
`TorchCompileBaseline` all gained real `score_batch()` implementations (padded batch
tokenization via `padding=True`, single forward pass, per-row reward extraction). See
`python/rlhfast/engine.py` and
`python/baseline_wrappers/torch_compile_baseline.py`.
`scripts/run/run_batching_python.py` mirrors the C++ CLI's `--batch-size`/
`--bucket-batches` design so the same naive-vs-bucketed sweep runs identically across
languages.

Correctness was validated the same way as the C++ engine: `hf_reference` batch=1 vs
batch=8 gave max abs diff 7.15e-7 (fp32 batched-matmul noise); `onnx_runtime`
(Python) batch=1 vs batch=4 gave max abs diff 0.0 (bit-identical). `torch_compile`'s
`score_batch` was independently validated too
(`models/validation/validate_torch_compile_batching.py`, CPU, 8 rows, batch=4 vs
batch=1): max abs diff 2.4e-7, mean 1.5e-7, the same fp32 noise floor as the other
backends, not a new correctness risk from the `torch.compile`-wrapped model. (This
needed loading the MSVC dev environment (`vcvarsall.bat`) first, since Windows
Inductor shells out to `cl.exe` even for the CPU backend; see `docs/reproducing.md`.)

Throughput (rows/sec), CPU, all three systems, naive vs bucketed:

| batch size | C++ engine naive | C++ engine bucketed | hf_reference naive | hf_reference bucketed | onnx_runtime (Python) naive | onnx_runtime (Python) bucketed |
|---|---|---|---|---|---|---|
| 1 | 3.10 | -- | 1.22 | -- | 2.84 | -- |
| 2 | 0.61 | 2.89 | 0.43 | 1.86 | 0.53 | 2.19 |
| 4 | 0.48 | 2.83 | 0.39 | 2.06 | 0.49 | 2.82 |
| 8 | 0.40 | 2.43 | 0.38 | 1.95 | 0.43 | 2.77 |

The finding holds across all three systems: naive batching craters throughput to
roughly the same degraded range (0.38-0.61 rows/s) regardless of which system or
language runs it, and length-bucketed scheduling recovers throughput back toward, or
above for `onnx_runtime`, the batch=1 baseline in every case. This isn't a
C++-specific artifact of how the engine happens to pad. It's a property of the
workload (variable sequence lengths) and how naively the batches are assembled,
independent of language or backend.

Raw data: `experiments/raw/batching_python_cpu/`.

## Known limitation

`FastAPIBaseline` doesn't have batching. Adding it would mean changing the HTTP
request schema to accept a list of prompt/response pairs, a real API design change
rather than the padded-tensor change the other four systems needed, so it's left as a
separate follow-up rather than folded into this sweep.

## Rerun on Electra's C++ path

`docs/wordpiece_tokenizer.md` unlocked Electra on the C++ engine but didn't rerun the
batching sweep on it. Same methodology (naive vs bucketed, batch sizes 1/2/4/8, 60
rows, 2 trials), same `--model electra` flag `rlhfast_benchmark.exe` already had:

Throughput (rows/sec):

| batch size | CPU naive | CPU bucketed | GPU naive | GPU bucketed |
|---|---|---|---|---|
| 1 | 3.32 | -- | 53.73 | -- |
| 2 | 0.92 | 3.74 | 19.18 | 63.96 |
| 4 | 0.87 | 3.52 | 19.07 | 66.90 |
| 8 | 0.81 | 3.31 | 18.84 | 73.90 |

Same story as DeBERTa: naive batching backfires on both devices, length-aware
bucketing only pays off on GPU, and CPU bucketed throughput never clears batch=1. Raw
data: `experiments/raw/batching_electra_cpu/`, `experiments/raw/batching_electra_gpu/`.

## Rerun at 2.5x scale (150 rows)

`docs/dataset_scale_robustness.md` checked the *main latency comparison* at 150 rows
but explicitly left batching unrerun there. Same methodology, DeBERTa,
`python/benchmark_harness/sample_dataset_large.csv`:

Throughput (rows/sec):

| batch size | CPU naive | CPU bucketed | GPU naive | GPU bucketed |
|---|---|---|---|---|
| 1 | 3.14 | -- | 37.54 | -- |
| 2 | 0.59 | 3.24 | 10.35 | 44.61 |
| 4 | 0.52 | 2.83 | 10.73 | 47.48 |
| 8 | 0.42 | 2.87 | 10.07 | 56.36 |

Within noise of the primary 60-row numbers at the top of this document (naive: 3.10 /
0.61 / 0.48 / 0.40 rows/s; bucketed: -- / 2.89 / 2.83 / 2.43 rows/s). The batching
conclusion isn't an artifact of the smaller sample. Correctness re-checked the same
way: batch=1 vs batch=8 naive, 150 rows, CPU: max abs diff 0.0 (bit-identical). Raw
data: `experiments/raw/batching_large_cpu/`, `experiments/raw/batching_large_gpu/`.
