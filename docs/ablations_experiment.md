# Phase 3 ablations: which engineering choices actually explain the speedup?

`experiments/SCOPE.md` names three C++ engine ablation flags -- `enable_zero_copy`,
`enable_native_tokenizer`, `enable_preallocation` -- as things to isolate. Before this
work, none of them gated any actual behavior (grep confirmed `enable_zero_copy` and
`enable_native_tokenizer` only set debug/reporting labels, and `enable_preallocation`
wasn't referenced anywhere outside its own declaration). This document covers making
them real and what the resulting measurements found.

## What changed

- `cpp/core/types.h`: `TokenizedInput` gained `input_ids_i64`/`attention_mask_i64`,
  populated directly by `SentencePieceTokenizer::Tokenize()` alongside the existing
  int32 fields.
- `cpp/backends/onnx/onnx_reward_backend.h`/`.cpp`: `OnnxBackendConfig` gained real
  `enable_zero_copy`/`enable_preallocation` fields. `OnnxRewardBackend::Score()` now has
  three genuinely different code paths:
  - **zero_copy**: builds the ONNX tensor directly from `input.input_ids_i64.data()` --
    no copy or conversion at `Score()` time at all.
  - **preallocation**: copies into a scratch buffer owned by `Impl` and reused
    (grow-only) across calls -- no heap allocation once the buffer has grown to the
    largest request seen.
  - **default** (both false): unchanged from before this work -- a fresh
    `std::vector<int64_t>` allocated and copy-converted from int32 on every call.
- `cpp/benchmarks/benchmark_main.cpp`: `--zero-copy`/`--preallocate` CLI flags.
- `cpp/tools/tokenizer_bench_main.cpp` + `scripts/profile/tokenizer_bench.py`: isolated
  tokenizer-only microbenchmarks (no model inference) for native C++ SentencePiece vs.
  Python's `AutoTokenizer`, since that's the fair way to measure the "native tokenizer"
  question -- the C++ engine has no alternate in-process tokenizer to switch to, so
  comparing against the Python-side is the meaningful ablation.
- `cpp/benchmarks/dataset_csv.h` and `cpp/benchmarks/stats.h`: extracted from
  `benchmark_main.cpp` so the new tokenizer tool doesn't duplicate ~90 lines of CSV
  parsing and the percentile/median/mean helpers.

## Correctness first

`--zero-copy` and `--preallocate` vs. the default path, 60 real rows, batch=1:
**max abs reward difference = 0.0** for both (`experiments/raw/ablation_validation/`).
Bit-identical -- these are genuinely alternate implementations of the same
computation, not behavior changes.

## Finding 1: zero-copy and preallocation show no effect distinguishable from noise

Initial single-trial runs over the full 60-row (variable-length) dataset showed
"faster" numbers for zero-copy and preallocation -- but that setup can't actually
detect a microsecond-scale effect: request-to-request token length varies 26-554
tokens, so model-inference variance alone swamps whatever a ~1KB copy and one or two
heap allocations could cost.

Redesigned the experiment to isolate the effect: 200 repeated trials on one **fixed**
120-token row (`experiments/raw/ablation_fixed_row.csv`), removing cross-request length
variance entirely.

| config | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---|
| baseline | 345.8 | 35.5 |
| zero-copy | 324.5 | 30.3 |
| preallocate | 311.3 | 34.4 |

This looked like a real ~10% CPU speedup for preallocation -- until a control: **running
the identical baseline config three more times** (`baserun1`/`baserun2`/`baserun3` in
`experiments/raw/ablation_cpu/`) gave p50s of 303.4, 291.2, 288.3ms, and a GPU rerun
(`baserun2` in `experiments/raw/ablation_gpu/`) gave 28.4ms -- in both cases, spread
across identical-config reruns is comparable to or larger than the "effect" originally
seen between configs. This is very likely ordinary run-to-run process noise (laptop CPU
frequency/turbo scaling between separate process launches is the leading suspect, not
the code change).

**Conclusion: at this model's scale, neither zero-copy tensor construction nor scratch-
buffer preallocation produces a measurable latency difference.** A DeBERTa-v3-large
forward pass costs tens to hundreds of milliseconds; a ~1KB copy and 1-2 heap
allocations cost nanoseconds to low microseconds -- three to five orders of magnitude
smaller. This is a legitimate, useful negative result: it says the C++ engine's actual
speedup over the Python baselines does **not** come from these buffer-management
details, so the paper shouldn't credit them.

## Finding 2: native tokenization is a real, measurable contributor

Isolated tokenizer-only timing (no model inference), same 60 real rows, 10 trials each:

| tokenizer | p50 (μs) | p95 (μs) | avg (μs) |
|---|---|---|---|
| native C++ SentencePiece | 64.3 | 303.3 | 112.9 |
| Python `AutoTokenizer` | 245.8 | 948.5 | 407.9 |

Native C++ tokenization is **~3.8x faster at p50, ~3.6x faster on average**. Unlike the
zero-copy/preallocation result, this is a real, plausible, substantial effect --
consistent with the general cost of Python interpreter/object overhead per call versus
a native C++ library call, and large enough (hundreds of microseconds) to matter
relative to per-request overhead in a serving context, even though it's still small
relative to model inference time itself.

## What this means for the paper

Of the three named ablation levers, only one -- native (non-Python) tokenization --
demonstrably contributes to the C++ engine's advantage over the Python baselines. The
other two don't measurably matter at this model's scale. That's a more precise and
defensible claim than "the C++ engine is faster because of zero-copy buffers, native
tokenization, and preallocation" (which was never actually tested before this work) --
report it as: avoiding Python-side tokenization overhead is a real, if secondary,
contributor; the dominant source of the C++ engine's speedup is elsewhere (a native
ONNX Runtime session in-process vs. HTTP/Python/torch.compile-JIT paths), which these
ablations don't by themselves fully explain and would need further isolation to pin down.

## Rerun on Electra's C++ path

Same fixed-row methodology (200 trials, 20 warmup, one fixed 120-token row), now that
`docs/wordpiece_tokenizer.md` gives Electra a native C++ tokenizer path too. Correctness
check first (batch=1, 60 real rows): zero-copy and preallocate both bit-identical to
baseline (max abs diff 0.0), same as DeBERTa.

| config | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---|
| baseline | 231.1 | 16.5 |
| zero-copy | 229.7 | 17.4 |
| preallocate | 228.7 | 17.4 |
| baseline rerun 1 | 238.6 | 18.0 |
| baseline rerun 2 | 233.3 | 18.6 |

Same conclusion as DeBERTa: the spread across configs (228.7-238.6ms CPU, 16.5-18.6ms
GPU) is the same size as the spread across identical-baseline reruns -- no effect
distinguishable from run-to-run process noise, on either model. This isn't a
DeBERTa-specific quirk; at this scale of model, a ~1KB copy and 1-2 heap allocations
don't move the needle regardless of which transformer is doing the forward pass.
Raw data: `experiments/raw/ablation_electra_cpu/`, `experiments/raw/ablation_electra_gpu/`.

## Reproducing

```bash
# correctness check
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --num-trials 1 --warmup-steps 0
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --num-trials 1 --warmup-steps 0 --zero-copy
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --num-trials 1 --warmup-steps 0 --preallocate
# (diff the reward column across the three _raw.csv outputs -- should be 0.0)

# fixed-row timing sweep (repeat for --device cuda)
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --dataset experiments/raw/ablation_fixed_row.csv --num-trials 200 --warmup-steps 20
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --dataset experiments/raw/ablation_fixed_row.csv --num-trials 200 --warmup-steps 20 --zero-copy
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --dataset experiments/raw/ablation_fixed_row.csv --num-trials 200 --warmup-steps 20 --preallocate
# always rerun baseline 2-3x as a noise control before trusting any difference

# tokenizer-only comparison
./build-cuda/cpp/rlhfast_tokenizer_bench.exe --num-trials 10 --warmup-steps 5
python scripts/profile/tokenizer_bench.py --num-trials 10 --warmup-steps 5
```
