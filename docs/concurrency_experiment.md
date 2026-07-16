# Concurrent load: does hitting one engine instance from multiple threads help?

`experiments/SCOPE.md` scoped concurrent load as "a Phase 2 extension if the harness
supports it cleanly" and it was never attempted until now. This is a different axis
from batching (`docs/batching_experiment.md`): batching changes *what a single forward
pass computes* (one padded `{batch, seq_len}` tensor); concurrency changes *how many
independent single-request calls are in flight at once* against one shared engine
instance -- the more realistic model of "N clients hitting one running server."

## What changed

- `cpp/benchmarks/benchmark_main.cpp`: `--concurrency N` flag. When `N > 1`, spawns `N`
  worker threads that pull from a shared atomic work-queue index and each call
  `engine.Score()` (single-request, not batched) on one shared `RewardEngine`/
  `OnnxRewardBackend`/`Ort::Session` instance. Wall-clock time for the whole run gives
  aggregate throughput (rows/sec), on top of the usual per-request latency
  percentiles.
- Forced incompatible with `--batch-size > 1`, `--zero-copy`, `--preallocate`: the
  zero-copy and preallocation ablation paths reuse mutable scratch buffers
  (`Impl::scratch_input_ids` etc.) that are not safe to share across threads without a
  lock, which would defeat the point of measuring concurrency. The default (fresh
  `std::vector` per call) path has no shared mutable state, so it's the one used here.
- `scripts/run/run_concurrent_fastapi.py`: the Python counterpart -- `N` client threads
  (a real `ThreadPoolExecutor`) fire genuine HTTP requests at the same running
  `FastAPIBaseline` uvicorn server concurrently.

## Finding: a single engine instance/session serializes concurrent requests everywhere

CPU, DeBERTa, 60 rows, 1 trial:

| concurrency | p50 (ms) | throughput (rows/s) |
|---|---|---|
| 1 | 442.6 | -- (n/a, sequential path) |
| 2 | 782.4 | 1.12 |
| 4 | 1741.8 | 1.18 |
| 8 | 3343.9 | 1.15 |

GPU (CUDA EP), DeBERTa, 60 rows, 1 trial:

| concurrency | p50 (ms) | throughput (rows/s) |
|---|---|---|
| 1 | 42.0 | -- (n/a, sequential path) |
| 2 | 102.3 | 18.9 |
| 4 | 163.9 | 20.8 |
| 8 | 337.1 | 19.8 |

FastAPI baseline (`hf_reference` over real HTTP), CPU, DeBERTa, 60 rows, 1 trial:

| concurrency | p50 (ms) | throughput (rows/s) |
|---|---|---|
| 1 | 866.6 | 0.65 |
| 2 | 2106.2 | 0.65 |
| 4 | 5720.5 | 0.62 |
| 8 | 13552.3 | 0.53 |

Same story, a third time, and slightly worse at concurrency=8 (0.53 vs ~0.65
elsewhere) -- Python's GIL plus a single uvicorn worker thread mean concurrent client
requests don't overlap the actual model forward pass at all; they just queue, and the
thread-pool/HTTP overhead adds a small extra tax as more threads contend for the GIL.

On **all three** systems, throughput stays flat (within noise) as concurrency increases
from 2 to 8, while per-request p50 latency grows roughly linearly with concurrency --
the signature of requests queueing for a shared, effectively single-threaded resource
rather than genuinely overlapping:

- **CPU**: consistent with the batching finding (`docs/batching_experiment.md`) that
  ONNX Runtime's CPU execution provider has no spare parallelism to exploit within one
  session -- concurrent host threads just contend for the same CPU compute one
  `Run()` call has already saturated.
- **GPU**: a single `Ort::Session` executes on one CUDA stream by default, so
  concurrent `Run()` calls from multiple host threads queue up rather than running in
  parallel on the GPU. Throughput (~19-21 rows/s) matches the batch=1 single-stream
  ceiling seen elsewhere, not a multiplied-by-N figure.

**Practical implication for the paper**: naive multi-threading against one shared
engine instance is not a path to higher throughput on this hardware -- true concurrency
gains would need either multiple engine instances (multiple sessions/processes,
increasing memory footprint) or the length-aware *batching* already validated in
`docs/batching_experiment.md`, not simply adding client threads. This mirrors, from a
different angle, the same batching finding: parallelism gains here come from a single
larger padded forward pass on the GPU, not from more concurrent smaller ones.

## Reproducing

```bash
# C++ engine, CPU
for c in 1 2 4 8; do
  ./build/cpp/rlhfast_benchmark.exe --output-dir experiments/raw/concurrency_cpu \
    --name rlhfast_cpp_engine_cpu --num-trials 1 --warmup-steps 1 --concurrency $c
done

# C++ engine, GPU (needs CUDA/cuDNN on PATH, see docs/cuda_setup.md)
for c in 1 2 4 8; do
  ./build-cuda/cpp/rlhfast_benchmark.exe --device cuda --output-dir experiments/raw/concurrency_gpu \
    --name rlhfast_cpp_engine_cuda --num-trials 1 --warmup-steps 1 --concurrency $c
done

# FastAPI baseline (real HTTP, real uvicorn server)
python scripts/run/run_concurrent_fastapi.py --concurrencies 1 2 4 8
```

## Rerun on Electra, and with multiple independent engine instances

Two follow-ups closed together: Electra's C++ path (new since this doc was first
written) had never been swept, and "multiple engine instances instead of one shared
instance" was flagged above as the more realistic path to real throughput scaling but
never tried. `cpp/benchmarks/benchmark_main.cpp` gained a `--multi-instance` flag: with
`--concurrency N --multi-instance`, each of the N worker threads builds and warms up
its **own** `RewardEngine` (own tokenizer, own `OnnxRewardBackend`, own ONNX Runtime
session) instead of sharing one -- construction and warmup happen before the timer
starts, same as the shared-instance path, so session-load time doesn't pollute the
throughput number. Correctness re-checked: shared vs. multi-instance rewards are
bit-identical on both models on GPU (max abs diff 0.0, 60 rows) -- which session
computes the forward pass doesn't change the result.

Throughput (rows/sec), shared vs. multi-instance, both models, CPU and GPU:

| concurrency | CPU shared (DeBERTa) | CPU multi-instance (DeBERTa) | CPU shared (Electra) | CPU multi-instance (Electra) |
|---|---|---|---|---|
| 2 | 1.39 | 1.43 | 2.52 | 2.65 |
| 4 | 1.56 | 0.95 | 2.88 | 1.59 |
| 8 | 1.49 | 0.63 | 3.04 | 1.02 |

| concurrency | GPU shared (DeBERTa) | GPU multi-instance (DeBERTa) | GPU shared (Electra) | GPU multi-instance (Electra) |
|---|---|---|---|---|
| 2 | 19.47 | 1.26 | 40.63 | 3.53 |
| 4 | 22.15 | 0.82 | 40.27 | 1.40 |
| 8 | 22.90 | **crashed (OOM)** | 42.49 | **crashed (OOM)** |

**Multiple independent instances is not a free win on this hardware -- it's actively
worse, and at concurrency=8 it's not viable at all.** Two distinct failure modes:

- **GPU: memory-bound, and it broke.** At concurrency=8, both models crashed during
  session initialization: `onnxruntime::BFCArena::AllocateRawInternal Failed to
  allocate memory for requested buffer`. Eight independent ONNX Runtime CUDA sessions,
  each with its own memory arena for a large transformer, exceeded this GPU's 6144 MiB
  VRAM (`configs/hardware/reference_machine.yaml`). At concurrency=2 and 4 (where it
  didn't crash), multi-instance throughput is *worse* than shared -- 15-27x worse at
  concurrency=2, since each session pays CUDA context/stream setup and now contends
  for the same GPU compute with no coordination, versus one session serializing
  requests efficiently on its single stream.
- **CPU: thread-oversubscription-bound.** No crash, but multi-instance throughput
  degrades as concurrency grows (roughly on par with shared at c=2, then 40-60% of
  shared's throughput at c=4, and 30-40% at c=8). Each independent session likely
  spins up its own intra-op thread pool sized for the available core count; N
  sessions means N thread pools competing for the same physical cores, oversubscribing
  them rather than adding parallelism.

This directly contradicts the intuition (stated as a plausible follow-up in the
original version of this doc) that multiple instances would be "the more realistic
path to real throughput scaling." On this single-machine, single-GPU reference setup,
neither shared nor multi-instance concurrency delivers throughput scaling -- the
former because ONNX Runtime serializes on one session/stream, the latter because
independent sessions either run out of memory or fight each other for the same
compute. Real throughput scaling on this hardware still comes from length-aware
*batching* (`docs/batching_experiment.md`), not from any flavor of request
concurrency. Raw data: `experiments/raw/concurrency_cpu/`, `experiments/raw/concurrency_gpu/`.

## What's still open

- Multiple engine instances *across processes* (as opposed to threads within one
  process) weren't tried -- separate OS processes would isolate each session's memory
  more cleanly (no shared address space) but wouldn't change the GPU VRAM or CPU core
  contention findings above, since those are hardware limits, not a threading
  artifact.
- All concurrency numbers (shared and multi-instance) are single-run (1 trial), unlike
  the primary latency comparison's 3-5 independent launches with confidence intervals
  (`docs/statistical_rigor.md`) -- treat these as directional, not CI-backed.
