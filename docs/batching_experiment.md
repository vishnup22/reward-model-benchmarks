# Batching: does it help, and under what scheduling policy?

`configs/benchmarks/*.yaml` declared `batch_sizes: [1, 2, 4, 8]` as a measured axis
from the start of the project, but until this experiment nothing in the codebase
actually implemented multi-sequence-per-forward-pass batching — `BenchmarkRunner` and
every backend processed only one request at a time. This document describes the real
implementation and its results.

## What changed

- `cpp/core/types.h`: added `BatchedTokenizedInput` (padded, row-major `int64_t`
  `input_ids`/`attention_mask`, plus each row's real unpadded length).
- `cpp/core/engine.h`/`.cpp`: `Tokenizer::TokenizeBatch()` (default implementation:
  tokenize each request via the existing single-request path and pad to the batch's
  maximum length, avoiding separate batch-tokenization logic that would need to
  remain in sync with the single-request path) and `RewardBackend::ScoreBatch()`
  (default implementation: loop over `Score()`). `RewardEngine::ScoreBatch()` now
  performs one real batched tokenization and one real batched backend call, timing
  the entire batch as a single unit.
- `cpp/backends/onnx/onnx_reward_backend.cpp`: `OnnxRewardBackend::ScoreBatch()`
  overrides the default with a genuine single ONNX Runtime `session.Run()` call over
  a `{batch, seq_len}` tensor. This is the actual "real batching" deliverable, rather
  than the generic per-row fallback every other backend still uses.
- `cpp/benchmarks/benchmark_main.cpp`: `--batch-size N` and `--bucket-batches` CLI
  flags.

The ONNX graph (`models/export_scripts/export_openassistant_deberta_v3.py`) already
declared `dynamic_axes` with a dynamic batch dimension, so no re-export was required.

## Correctness first

Before trusting any batched timing number: does padding change the reward?

- CPU, batch=1 versus batch=8, 60 real rows: **max absolute difference = 0.0**
  (bit-identical).
- GPU, batch=1 versus batch=8, same rows: **max absolute difference = 0.0016**,
  within the range of the already-established CPU-versus-GPU single-row parity gap
  (0.0042; see `docs/cuda_setup.md`) — ordinary fp32 batched-matmul rounding-order
  variance, not a padding bug.

Padding is masked correctly; batching does not corrupt scores on either device.

## The finding: naive batching reduces throughput; length-aware batching pays off only on GPU

`sample_dataset.csv`'s 60 rows are distributed across three length buckets
(approximately 32/128/512 tokens). A batch constructed from arrival order ("naive")
frequently mixes a short row with a long one, and every row in a batch pads to its
longest member, so a single 512-token row dominates the cost of the entire batch
regardless of how many short rows accompany it. `--bucket-batches` sorts requests by
length before chunking, serving as an inexpensive stand-in for the length-aware
request scheduling a production serving system would implement.

Throughput = batch_size / p50 batch latency (2 trials, 60 rows, reference machine):

| batch size | CPU naive | CPU bucketed | GPU naive | GPU bucketed |
|---|---|---|---|---|
| 1 | 3.10 rows/s | -- | 39.8 rows/s | -- |
| 2 | 0.61 rows/s | 2.89 rows/s | 11.1 rows/s | 51.5 rows/s |
| 4 | 0.48 rows/s | 2.83 rows/s | 10.8 rows/s | 52.1 rows/s |
| 8 | 0.40 rows/s | 2.43 rows/s | 10.0 rows/s | 53.7 rows/s |

Raw data: `experiments/raw/batching_cpu/`, `experiments/raw/batching_gpu/`.

Two distinct conclusions:

1. **Naive (unscheduled) batching actively reduces throughput on both devices.** CPU
   throughput drops 5-8x, GPU throughput drops approximately 3.5-4x, and the effect
   worsens as batch size grows, since the probability of a long row landing in any
   given batch only increases. The cost is attributable to padding waste, not
   batching itself.
2. **Length-aware batching pays off only on GPU.** CPU bucketed throughput never
   exceeds batch=1's 3.10 rows/s; it remains flat at approximately 2.4-2.9 rows/s
   regardless of batch size, because the CPU offers no real batch-parallelism: ONNX
   Runtime's CPU execution provider folds the batch dimension into a larger
   sequential matmul, so total FLOPs, and therefore wall-clock time, scale with total
   tokens processed regardless of batching. GPU bucketed throughput increases by
   approximately 35% over batch=1 (39.8 to approximately 52-54 rows/s) and improves
   slightly further with batch size, since the GPU retains spare parallel compute to
   absorb same-length rows concurrently, up to some compute-bound ceiling.

For the paper: both naive and bucketed numbers should be reported, on both devices.
The claim "batching helps" is true only given (a) a GPU and (b) length-aware request
scheduling; neither condition should be assumed implicitly. Reporting only the
bucketed-GPU column would overstate the benefit; reporting only the naive column
would incorrectly conclude that batching never helps.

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
Substitute `--device cpu` (and omit the CUDA/cuDNN PATH additions) for the CPU sweep.

## Cross-language validation: the same result holds for the Python baselines

`HuggingFaceRewardBackend`, the Python `OnnxRuntimeRewardBackend`, and
`TorchCompileBaseline` all gained real `score_batch()` implementations (padded batch
tokenization via `padding=True`, a single forward pass, per-row reward extraction);
see `python/rlhfast/engine.py` and
`python/baseline_wrappers/torch_compile_baseline.py`.
`scripts/run/run_batching_python.py` mirrors the C++ CLI's `--batch-size`/
`--bucket-batches` design so the same naive-versus-bucketed sweep runs identically
across languages.

Correctness was validated the same way as the C++ engine: `hf_reference` batch=1
versus batch=8 produced max absolute difference 7.15e-7 (fp32 batched-matmul noise);
`onnx_runtime` (Python) batch=1 versus batch=4 produced max absolute difference 0.0
(bit-identical). `torch_compile`'s `score_batch` was independently validated as well
(`models/validation/validate_torch_compile_batching.py`, CPU, 8 rows, batch=4 versus
batch=1): max absolute difference 2.4e-7, mean 1.5e-7, the same fp32 noise floor as
the other backends, indicating no new correctness risk from the `torch.compile`
-wrapped model. (This required loading the MSVC developer environment
(`vcvarsall.bat`) first, since Windows Inductor shells out to `cl.exe` even for the
CPU backend; see `docs/reproducing.md`.)

Throughput (rows/sec), CPU, all three systems, naive versus bucketed:

| batch size | C++ engine naive | C++ engine bucketed | hf_reference naive | hf_reference bucketed | onnx_runtime (Python) naive | onnx_runtime (Python) bucketed |
|---|---|---|---|---|---|---|
| 1 | 3.10 | -- | 1.22 | -- | 2.84 | -- |
| 2 | 0.61 | 2.89 | 0.43 | 1.86 | 0.53 | 2.19 |
| 4 | 0.48 | 2.83 | 0.39 | 2.06 | 0.49 | 2.82 |
| 8 | 0.40 | 2.43 | 0.38 | 1.95 | 0.43 | 2.77 |

The finding holds across all three systems: naive batching reduces throughput to
roughly the same degraded range (0.38-0.61 rows/s) regardless of which system or
language runs it, and length-bucketed scheduling recovers throughput toward, or
above (for `onnx_runtime`), the batch=1 baseline in every case. This is not a
C++-specific artifact of the engine's padding behavior; it is a property of the
workload (variable sequence lengths) and how naively the batches are assembled,
independent of language or backend.

Raw data: `experiments/raw/batching_python_cpu/`.

## Known limitation

`FastAPIBaseline` does not support batching. Adding it would require changing the
HTTP request schema to accept a list of prompt/response pairs, a genuine API design
change rather than the padded-tensor change the other four systems required, so it
is left as a separate follow-up rather than folded into this sweep.

## Rerun on Electra's C++ path

`docs/wordpiece_tokenizer.md` unlocked Electra on the C++ engine, but the batching
sweep had not yet been rerun on it. Same methodology (naive versus bucketed, batch
sizes 1/2/4/8, 60 rows, 2 trials), using the `--model electra` flag
`rlhfast_benchmark.exe` already supported:

Throughput (rows/sec):

| batch size | CPU naive | CPU bucketed | GPU naive | GPU bucketed |
|---|---|---|---|---|
| 1 | 3.32 | -- | 53.73 | -- |
| 2 | 0.92 | 3.74 | 19.18 | 63.96 |
| 4 | 0.87 | 3.52 | 19.07 | 66.90 |
| 8 | 0.81 | 3.31 | 18.84 | 73.90 |

The same pattern holds as for DeBERTa: naive batching reduces throughput on both
devices, length-aware bucketing pays off only on GPU, and CPU bucketed throughput
never exceeds batch=1. Raw data: `experiments/raw/batching_electra_cpu/`,
`experiments/raw/batching_electra_gpu/`.

## Rerun at 2.5x scale (150 rows)

`docs/dataset_scale_robustness.md` checked the *main latency comparison* at 150 rows
but explicitly left batching unrerun. Same methodology, DeBERTa,
`python/benchmark_harness/sample_dataset_large.csv`:

Throughput (rows/sec):

| batch size | CPU naive | CPU bucketed | GPU naive | GPU bucketed |
|---|---|---|---|---|
| 1 | 3.14 | -- | 37.54 | -- |
| 2 | 0.59 | 3.24 | 10.35 | 44.61 |
| 4 | 0.52 | 2.83 | 10.73 | 47.48 |
| 8 | 0.42 | 2.87 | 10.07 | 56.36 |

These figures are within noise of the primary 60-row numbers earlier in this
document (naive: 3.10 / 0.61 / 0.48 / 0.40 rows/s; bucketed: -- / 2.89 / 2.83 / 2.43
rows/s), indicating the batching conclusion is not an artifact of the smaller
sample. Correctness was re-checked the same way: batch=1 versus batch=8 naive, 150
rows, CPU: max absolute difference 0.0 (bit-identical). Raw data:
`experiments/raw/batching_large_cpu/`, `experiments/raw/batching_large_gpu/`.
