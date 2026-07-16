# Concurrent load: does hitting one engine instance from multiple threads help?

`experiments/SCOPE.md` scoped concurrent load as "a Phase 2 extension if the harness
supports it cleanly," and it was not attempted until this work. This is a different
axis from batching (`docs/batching_experiment.md`): batching changes *what a single
forward pass computes* (one padded `{batch, seq_len}` tensor), whereas concurrency
changes *how many independent single-request calls are in flight simultaneously*
against one shared engine instance — the more realistic model of "N clients hitting
one running server."

## What changed

- `cpp/benchmarks/benchmark_main.cpp`: `--concurrency N` flag. When `N > 1`, `N`
  worker threads are spawned that pull from a shared atomic work-queue index and each
  call `engine.Score()` (single-request, not batched) on one shared `RewardEngine`/
  `OnnxRewardBackend`/`Ort::Session` instance. Wall-clock time for the entire run
  yields aggregate throughput (rows/sec), in addition to the usual per-request
  latency percentiles.
- Made incompatible by design with `--batch-size > 1`, `--zero-copy`, and
  `--preallocate`: the zero-copy and preallocation ablation paths reuse mutable
  scratch buffers (`Impl::scratch_input_ids`, etc.) that are not safe to share across
  threads without a lock, which would defeat the purpose of measuring concurrency.
  The default path (a fresh `std::vector` per call) has no shared mutable state, so
  it is the one used here.
- `scripts/run/run_concurrent_fastapi.py`: the Python counterpart. `N` client threads
  (a real `ThreadPoolExecutor`) issue genuine HTTP requests against the same running
  `FastAPIBaseline` uvicorn server concurrently.

## Finding: a single engine instance/session serializes concurrent requests in every case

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

The same pattern recurs a third time, and is slightly worse at concurrency=8 (0.53
versus approximately 0.65 elsewhere): Python's GIL, combined with a single uvicorn
worker thread, means concurrent client requests do not overlap the actual model
forward pass at all; they simply queue, and thread-pool/HTTP overhead adds a small
additional cost as more threads contend for the GIL.

On **all three** systems, throughput remains flat (within noise) as concurrency
increases from 2 to 8, while per-request p50 latency grows roughly linearly with
concurrency — the signature of requests queuing for a shared, effectively
single-threaded resource rather than genuinely overlapping:

- **CPU**: consistent with the batching finding (`docs/batching_experiment.md`) that
  ONNX Runtime's CPU execution provider offers no spare parallelism to exploit within
  a single session; concurrent host threads simply contend for the same CPU compute
  a single `Run()` call has already saturated.
- **GPU**: a single `Ort::Session` executes on one CUDA stream by default, so
  concurrent `Run()` calls from multiple host threads queue rather than executing in
  parallel on the GPU. Throughput (approximately 19-21 rows/s) matches the batch=1
  single-stream ceiling observed elsewhere, not a figure multiplied by N.

**Practical implication for the paper**: naive multi-threading against one shared
engine instance is not a path to higher throughput on this hardware. Genuine
concurrency gains would require either multiple engine instances (multiple
sessions/processes, at increased memory cost) or the length-aware *batching* already
validated in `docs/batching_experiment.md`, rather than simply adding client threads.
This mirrors, from a different angle, the same batching finding: parallelism gains
here originate from a single larger padded forward pass on the GPU, not from
additional concurrent smaller ones.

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

Two follow-ups were closed together: Electra's C++ path (introduced after this
document was first written) had never been swept, and "multiple engine instances
instead of one shared instance" had been flagged above as the more realistic path to
throughput scaling but had not been tried. `cpp/benchmarks/benchmark_main.cpp` gained
a `--multi-instance` flag: with `--concurrency N --multi-instance`, each of the N
worker threads constructs and warms up its **own** `RewardEngine` (own tokenizer, own
`OnnxRewardBackend`, own ONNX Runtime session) rather than sharing one. Construction
and warmup occur before the timer starts, matching the shared-instance path, so
session-load time does not pollute the throughput measurement. Correctness was
re-checked: shared and multi-instance rewards are bit-identical on both models on GPU
(max absolute difference 0.0, 60 rows), confirming that which session performs the
forward pass does not change the result.

Throughput (rows/sec), shared versus multi-instance, both models, CPU and GPU:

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

**Multiple independent instances is not a free improvement on this hardware; it is
actively worse, and at concurrency=8 it is not viable at all.** Two distinct failure
modes were observed:

- **GPU: memory-bound, and it failed.** At concurrency=8, both models crashed during
  session initialization: `onnxruntime::BFCArena::AllocateRawInternal Failed to
  allocate memory for requested buffer`. Eight independent ONNX Runtime CUDA
  sessions, each with its own memory arena for a large transformer, exceeded this
  GPU's 6144 MiB of VRAM (`configs/hardware/reference_machine.yaml`). At
  concurrency=2 and 4, where no crash occurred, multi-instance throughput is *worse*
  than shared — 15-27x worse at concurrency=2 — since each session incurs CUDA
  context/stream setup cost and then contends for the same GPU compute with no
  coordination, versus one session serializing requests efficiently on its single
  stream.
- **CPU: bound by thread oversubscription.** No crash occurs, but multi-instance
  throughput degrades as concurrency grows (roughly on par with shared at
  concurrency=2, then 40-60% of shared throughput at concurrency=4, and 30-40% at
  concurrency=8). Each independent session likely spins up its own intra-op thread
  pool sized to the available core count; N sessions therefore produce N thread pools
  competing for the same physical cores, oversubscribing them rather than adding
  parallelism.

This result directly contradicts the expectation, stated as a plausible follow-up in
the original version of this document, that multiple instances would constitute "the
more realistic path to real throughput scaling." On this single-machine, single-GPU
reference setup, neither shared nor multi-instance concurrency delivers throughput
scaling: the former because ONNX Runtime serializes on one session/stream, the latter
because independent sessions either exhaust available memory or compete for the same
compute. Real throughput scaling on this hardware continues to originate from
length-aware *batching* (`docs/batching_experiment.md`), not from any form of request
concurrency. Raw data: `experiments/raw/concurrency_cpu/`,
`experiments/raw/concurrency_gpu/`.

## Future work

- Multiple engine instances *across processes* (as opposed to threads within a single
  process) were not evaluated. Separate OS processes would isolate each session's
  memory more cleanly (no shared address space) but would not be expected to change
  the GPU-VRAM or CPU-core-contention findings above, since those reflect hardware
  limits rather than a threading artifact.
- All concurrency numbers (shared and multi-instance) are single-run (one trial),
  unlike the primary latency comparison's 3-5 independent launches with confidence
  intervals (`docs/statistical_rigor.md`); they should be treated as directional
  rather than confidence-interval-backed.
