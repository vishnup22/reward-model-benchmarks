# Concurrent load: does hitting one engine instance from multiple threads help?

`experiments/SCOPE.md` scoped concurrent load as "a Phase 2 extension if the harness
supports it cleanly" and it was never attempted until now. This is a different axis
from batching (`docs/batching_experiment.md`): batching changes *what a single
forward pass computes* (one padded `{batch, seq_len}` tensor); concurrency changes
*how many independent single-request calls are in flight at once* against one shared
engine instance, the more realistic model of "N clients hitting one running server."

## What changed

- `cpp/benchmarks/benchmark_main.cpp`: `--concurrency N` flag. When `N > 1`, spawns
  `N` worker threads that pull from a shared atomic work-queue index and each call
  `engine.Score()` (single-request, not batched) on one shared `RewardEngine`/
  `OnnxRewardBackend`/`Ort::Session` instance. Wall-clock time for the whole run gives
  aggregate throughput (rows/sec), on top of the usual per-request latency
  percentiles.
- Forced incompatible with `--batch-size > 1`, `--zero-copy`, `--preallocate`: the
  zero-copy and preallocation ablation paths reuse mutable scratch buffers
  (`Impl::scratch_input_ids`, etc.) that aren't safe to share across threads without
  a lock, which would defeat the point of measuring concurrency. The default (fresh
  `std::vector` per call) path has no shared mutable state, so it's the one used
  here.
- `scripts/run/run_concurrent_fastapi.py`: the Python counterpart. `N` client
  threads (a real `ThreadPoolExecutor`) fire genuine HTTP requests at the same
  running `FastAPIBaseline` uvicorn server concurrently.

## Finding: a single engine instance/session serializes concurrent requests everywhere

CPU, DeBERTa, 60 rows, 1 trial:

| concurrency | p50 (ms) | throughput (rows/s) |
|---|---|---|
| 1 | 442.6 | n/a (sequential path) |
| 2 | 782.4 | 1.12 |
| 4 | 1741.8 | 1.18 |
| 8 | 3343.9 | 1.15 |

GPU (CUDA EP), DeBERTa, 60 rows, 1 trial:

| concurrency | p50 (ms) | throughput (rows/s) |
|---|---|---|
| 1 | 42.0 | n/a (sequential path) |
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
elsewhere). Python's GIL plus a single uvicorn worker thread mean concurrent client
requests don't overlap the actual model forward pass at all. They just queue, and the
thread-pool/HTTP overhead adds a small extra tax as more threads contend for the GIL.

On **all three** systems, throughput stays flat (within noise) as concurrency
increases from 2 to 8, while per-request p50 latency grows roughly linearly with
concurrency. That's the signature of requests queueing for a shared, effectively
single-threaded resource rather than genuinely overlapping:

- **CPU**: consistent with the batching finding (`docs/batching_experiment.md`) that
  ONNX Runtime's CPU execution provider has no spare parallelism to exploit within
  one session. Concurrent host threads just contend for the same CPU compute one
  `Run()` call has already saturated.
- **GPU**: a single `Ort::Session` executes on one CUDA stream by default, so
  concurrent `Run()` calls from multiple host threads queue up rather than running in
  parallel on the GPU. Throughput (~19-21 rows/s) matches the batch=1 single-stream
  ceiling seen elsewhere, not a multiplied-by-N figure.

**Practical implication for the paper**: naive multi-threading against one shared
engine instance is not a path to higher throughput on this hardware. True
concurrency gains would need either multiple engine instances (multiple
sessions/processes, increasing memory footprint) or the length-aware *batching*
already validated in `docs/batching_experiment.md`, not simply adding client
threads. This mirrors, from a different angle, the same batching finding:
parallelism gains here come from a single larger padded forward pass on the GPU, not
from more concurrent smaller ones.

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
never tried. `cpp/benchmarks/benchmark_main.cpp` gained a `--multi-instance` flag:
with `--concurrency N --multi-instance`, each of the N worker threads builds and
warms up its **own** `RewardEngine` (own tokenizer, own `OnnxRewardBackend`, own ONNX
Runtime session) instead of sharing one. Construction and warmup happen before the
timer starts, same as the shared-instance path, so session-load time doesn't pollute
the throughput number. Correctness re-checked: shared vs multi-instance rewards are
bit-identical on both models on GPU (max abs diff 0.0, 60 rows). Which session
computes the forward pass doesn't change the result.

The numbers above were single-run when this section was first written. They have
since been rerun with the same repeated-launch methodology as the rest of the paper
(5 independent process launches per config, mean with 95% CI, see
`docs/statistical_rigor.md`), using `scripts/run/repeated_followup_trials.py
--category concurrency`.

p50 latency (ms), mean [95% CI], n=5, shared vs multi-instance, CPU:

| concurrency | shared DeBERTa | multi-instance DeBERTa | shared Electra | multi-instance Electra |
|---|---|---|---|---|
| 2 | 646.2 [568.9, 723.4] | 676.7 [624.1, 729.3] | 394.5 [376.4, 412.6] | 352.9 [342.6, 363.1] |
| 4 | 1336.9 [1302.9, 1370.9] | 2459.3 [2370.7, 2548.0] | 760.8 [733.2, 788.5] | 1800.7 [1675.7, 1925.6] |
| 8 | 2632.7 [2588.9, 2676.5] | 5801.4 [5166.8, 6435.9] | 1716.6 [1648.7, 1784.5] | 3948.7 [3809.5, 4087.9] |

Throughput (rows/sec), mean, n=5, CPU:

| concurrency | shared DeBERTa | multi-instance DeBERTa | shared Electra | multi-instance Electra |
|---|---|---|---|---|
| 2 | 1.49 | 1.35 | 2.84 | 3.09 |
| 4 | 1.53 | 0.90 | 3.33 | 1.44 |
| 8 | 1.65 | 0.66 | 3.05 | 1.25 |

p50 latency (ms), mean [95% CI], n=5, shared vs multi-instance, GPU:

| concurrency | shared DeBERTa | multi-instance DeBERTa | shared Electra | multi-instance Electra |
|---|---|---|---|---|
| 2 | 84.0 [79.0, 88.9] | 1522.2 [1399.9, 1644.6] | 45.1 [39.9, 50.2] | 44.7 [40.1, 49.3] |
| 4 | 153.9 [149.6, 158.2] | 4339.9 [4123.7, 4556.1] | 103.8 [94.7, 112.9] | 2418.6 [2374.6, 2462.7] |
| 8 | 276.8 [272.5, 281.1] | out of memory, 0/5 runs completed | 188.0 [175.4, 200.6] | out of memory, 0/5 runs completed |

Throughput (rows/sec), mean, n=5, GPU:

| concurrency | shared DeBERTa | multi-instance DeBERTa | shared Electra | multi-instance Electra |
|---|---|---|---|---|
| 2 | 22.42 | 1.18 | 40.60 | 37.39 |
| 4 | 24.16 | 0.84 | 35.19 | 1.68 |
| 8 | 24.07 | out of memory, 0/5 runs completed | 41.70 | out of memory, 0/5 runs completed |

**Multiple independent instances is not a free win on this hardware. It's actively
worse, and at concurrency=8 it's not viable at all.** Two distinct failure modes:

- **GPU: memory-bound, and it broke.** At concurrency=8, both models fail every one
  of the 5 launches during session initialization, with the same error each time:
  `onnxruntime::BFCArena::AllocateRawInternal Failed to allocate memory for requested
  buffer`. Eight independent ONNX Runtime CUDA sessions, each with its own memory
  arena for a large transformer, exceed this GPU's 6144 MiB VRAM (
  `configs/hardware/reference_machine.yaml`). At concurrency=2 and 4, where it
  doesn't crash, multi-instance throughput is *worse* than shared: about 19x worse
  at concurrency=2 for DeBERTa, and a similar collapse for Electra once it hits
  concurrency=4, since each session pays its own CUDA context/stream setup and then
  contends for the same GPU compute with no coordination, versus one session
  serializing requests efficiently on its single stream.
- **CPU: thread-oversubscription-bound.** No crash, but multi-instance throughput
  degrades as concurrency grows (roughly on par with shared at concurrency=2, then
  down to 55-65% of shared's throughput at concurrency=4, and 40-75% at
  concurrency=8, model-dependent). Each independent session spins up its own
  intra-op thread pool sized for the available core count, so N sessions means N
  thread pools competing for the same physical cores, oversubscribing them rather
  than adding parallelism.

A follow-up check narrowed down exactly where the GPU ceiling sits. The sweep above
only tests concurrency levels 2, 4, and 8, so it never lands directly on the boundary.
Running DeBERTa multi-instance by hand at concurrency 5, 6, and 7 (single runs, not
part of the CI sweep, so treat this as a quick check rather than a rigorous result)
shows the same `BFCArena` allocation failure at all three levels. So the real ceiling
for this model on this 6 GiB card is somewhere around 4 to 5 concurrent independent
sessions, not "only at 8." The earlier text in this section implied 8 was the specific
threshold; that was simply the only high concurrency level the sweep happened to
test, not evidence that lower levels were safe.

The crash itself used to take the whole process down with an unhandled exception
(`terminate called after throwing an instance of 'Ort::Exception'`, exiting with a
raw Windows abort code that gave no hint of what actually happened). `cpp/benchmarks/
benchmark_main.cpp` now catches that exception around the multi-instance construction
loop and exits with a plain code 3 and a message saying how many instances it managed
to build before running out of memory. This does not make concurrency=8 multi-instance
work. It is still a genuine hardware limit and it still fails every time. It just
fails in a way that is easy to tell apart from an actual bug, and the sweep script
already treats it as an expected failure (`allow_failures=True` for this specific
config) rather than aborting the whole run.

This directly contradicts the earlier guess (stated as a plausible follow-up in the
original version of this doc) that multiple instances would be "the more realistic
path to real throughput scaling." On this single-machine, single-GPU reference setup,
neither shared nor multi-instance concurrency delivers throughput scaling. The former
because ONNX Runtime serializes on one session or stream, the latter because
independent sessions either run out of memory or fight each other for the same
compute. Real throughput scaling on this hardware still comes from length-aware
*batching* (`docs/batching_experiment.md`), not from any flavor of request
concurrency. Raw data: `experiments/raw/concurrency_cpu/`,
`experiments/raw/concurrency_gpu/`, summarized CI numbers in
`experiments/tables/repeated_concurrency_summary.json`.

## Limitations

- The exact GPU VRAM ceiling (somewhere between 4 and 5 independent sessions for
  DeBERTa on this 6 GiB card) was found with quick single-run checks at concurrency
  5, 6, and 7, not the full 5-launch CI methodology used everywhere else in this
  study. The direction of the finding (a real, low ceiling, not just a concurrency=8
  problem) is solid, but the precise boundary could shift a little with GPU driver
  state, memory fragmentation from whatever else is running, or a different card.
- This was only tested on one machine with one 6 GiB GPU. A card with more VRAM would
  push the ceiling higher, and the CPU thread-oversubscription result is tied to this
  machine's core count. Neither result should be read as a fixed number that applies
  to all hardware.

## Future work

- Multiple engine instances *across processes* (as opposed to threads within one
  process) weren't tried. Separate OS processes would isolate each session's memory
  more cleanly (no shared address space) but wouldn't change the GPU VRAM or CPU core
  contention findings above, since those are hardware limits, not a threading
  artifact.
- The shared and multi-instance concurrency numbers at levels 2, 4, and 8 are now
  backed by 5 independent launches with confidence intervals, same as the rest of the
  study. The concurrency 5, 6, and 7 checks used to locate the GPU ceiling are still
  single-run and should stay that way only for a quick sanity check, not for anything
  reported as a headline number.
- Reducing the per-session GPU memory footprint (a quantized or smaller model, or
  sharing ONNX Runtime's memory arena across sessions instead of giving each one its
  own) could let more independent instances fit before hitting this ceiling. That
  would be a different experiment from the one here, since it changes what is being
  measured, and any accuracy tradeoff from quantization would need its own parity
  check before the numbers could be trusted.
