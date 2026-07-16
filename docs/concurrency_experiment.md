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

## What's still open

- Only DeBERTa was swept (Electra's C++ path is new -- see `docs/wordpiece_tokenizer.md`
  -- and wasn't included in this sweep).
- Multiple engine instances (as opposed to one shared instance) weren't tried; that's
  the more realistic path to real throughput scaling and is a natural follow-up.
