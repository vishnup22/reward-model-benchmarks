# Phase 3 ablations: which engineering choices actually explain the speedup?

`experiments/SCOPE.md` named three C++ engine ablation flags — `enable_zero_copy`,
`enable_native_tokenizer`, `enable_preallocation` — as targets for isolation. Prior to
this work, none of them gated any actual behavior (inspection confirmed that
`enable_zero_copy` and `enable_native_tokenizer` only set debug/reporting labels, and
`enable_preallocation` was not referenced anywhere outside its own declaration). This
document describes making them functionally real and reports the resulting
measurements.

## What changed

- `cpp/core/types.h`: `TokenizedInput` gained `input_ids_i64`/`attention_mask_i64`
  fields, populated directly by `SentencePieceTokenizer::Tokenize()` alongside the
  existing int32 fields.
- `cpp/backends/onnx/onnx_reward_backend.h`/`.cpp`: `OnnxBackendConfig` gained real
  `enable_zero_copy`/`enable_preallocation` fields. `OnnxRewardBackend::Score()` now
  implements three genuinely distinct code paths:
  - **zero_copy**: constructs the ONNX tensor directly from
    `input.input_ids_i64.data()`, with no copy or conversion at `Score()` time.
  - **preallocation**: copies into a scratch buffer owned by `Impl` and reused
    (grow-only) across calls, avoiding heap allocation once the buffer has grown to
    the largest request seen.
  - **default** (both false): unchanged from prior behavior — a fresh
    `std::vector<int64_t>` allocated and copy-converted from int32 on every call.
- `cpp/benchmarks/benchmark_main.cpp`: `--zero-copy`/`--preallocate` CLI flags.
- `cpp/tools/tokenizer_bench_main.cpp` and `scripts/profile/tokenizer_bench.py`:
  isolated tokenizer-only microbenchmarks (no model inference) comparing native C++
  SentencePiece against Python's `AutoTokenizer`. This is the appropriate way to
  measure the "native tokenizer" question, since the C++ engine has no alternate
  in-process tokenizer to switch to; comparison against the Python side is the
  meaningful ablation.
- `cpp/benchmarks/dataset_csv.h` and `cpp/benchmarks/stats.h`: extracted from
  `benchmark_main.cpp` so the new tokenizer tool does not duplicate approximately 90
  lines of CSV parsing and the percentile/median/mean helpers.

## Correctness first

`--zero-copy` and `--preallocate` versus the default path, 60 real rows, batch=1:
**max absolute reward difference = 0.0** for both
(`experiments/raw/ablation_validation/`). The results are bit-identical, confirming
these are genuinely alternate implementations of the same computation rather than
behavioral changes.

## Finding 1: zero-copy and preallocation show no effect distinguishable from noise

Initial single-trial runs over the full 60-row (variable-length) dataset showed
apparently faster numbers for zero-copy and preallocation, but that setup cannot
reliably detect a microsecond-scale effect: request-to-request token length varies
from 26 to 554 tokens, so model-inference variance alone swamps whatever a ~1KB copy
and one or two heap allocations could cost.

The experiment was redesigned to isolate the effect: 200 repeated trials on a single
**fixed** 120-token row (`experiments/raw/ablation_fixed_row.csv`), removing
cross-request length variance entirely.

| config | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---|
| baseline | 345.8 | 35.5 |
| zero-copy | 324.5 | 30.3 |
| preallocate | 311.3 | 34.4 |

This initially appeared to be a real ~10% CPU speedup for preallocation, until a
control experiment — **rerunning the identical baseline configuration three
additional times** (`baserun1`/`baserun2`/`baserun3` in
`experiments/raw/ablation_cpu/`) — produced p50 values of 303.4, 291.2, and 288.3 ms,
and a GPU rerun (`baserun2` in `experiments/raw/ablation_gpu/`) produced 28.4 ms. In
both cases, the spread across identical-configuration reruns is comparable to or
larger than the effect originally observed between configurations. This is most
plausibly attributed to ordinary run-to-run process noise (CPU frequency/turbo
scaling between separate process launches is the leading candidate explanation, not
the code change).

**Conclusion: at this model's scale, neither zero-copy tensor construction nor
scratch-buffer preallocation produces a measurable latency difference.** A
DeBERTa-v3-large forward pass costs tens to hundreds of milliseconds; a ~1KB copy and
one to two heap allocations cost nanoseconds to low microseconds — three to five
orders of magnitude smaller. This is a legitimate, informative negative result: it
indicates that the C++ engine's speedup over the Python baselines does **not**
originate from these buffer-management details, and the paper should not attribute
the speedup to them.

## Finding 2: native tokenization is a real, measurable contributor

Isolated tokenizer-only timing (no model inference), same 60 real rows, 10 trials
each:

| tokenizer | p50 (μs) | p95 (μs) | avg (μs) |
|---|---|---|---|
| native C++ SentencePiece | 64.3 | 303.3 | 112.9 |
| Python `AutoTokenizer` | 245.8 | 948.5 | 407.9 |

Native C++ tokenization is **approximately 3.8x faster at p50 and 3.6x faster on
average**. Unlike the zero-copy/preallocation result, this is a real, plausible, and
substantial effect, consistent with the general cost of Python interpreter/object
overhead per call relative to a native C++ library call, and large enough (hundreds
of microseconds) to matter relative to per-request overhead in a serving context,
though still small relative to model inference time itself.

## Implications

Of the three named ablation levers, only one — native (non-Python) tokenization —
demonstrably contributes to the C++ engine's advantage over the Python baselines. The
other two do not measurably matter at this model's scale. This is a more precise and
defensible claim than attributing the C++ engine's speed to zero-copy buffers, native
tokenization, and preallocation collectively, which was never actually tested prior
to this work. The appropriate characterization is: avoiding Python-side tokenization
overhead is a real, if secondary, contributor; the dominant source of the C++
engine's speedup lies elsewhere (a native ONNX Runtime session executed in-process,
versus HTTP/Python/torch.compile-JIT paths), which these ablations do not by
themselves fully explain and would require further isolation to determine precisely.

## Rerun on Electra's C++ path

Same fixed-row methodology (200 trials, 20 warmup steps, one fixed 120-token row),
now that `docs/wordpiece_tokenizer.md` provides Electra with a native C++ tokenizer
path as well. Correctness was checked first (batch=1, 60 real rows): zero-copy and
preallocate are both bit-identical to baseline (max absolute difference 0.0), as with
DeBERTa.

| config | CPU p50 (ms) | GPU p50 (ms) |
|---|---|---|
| baseline | 231.1 | 16.5 |
| zero-copy | 229.7 | 17.4 |
| preallocate | 228.7 | 17.4 |
| baseline rerun 1 | 238.6 | 18.0 |
| baseline rerun 2 | 233.3 | 18.6 |

The conclusion matches DeBERTa: the spread across configurations (228.7-238.6 ms CPU,
16.5-18.6 ms GPU) is the same size as the spread across identical-baseline reruns —
no effect distinguishable from run-to-run process noise, on either model. This is not
a DeBERTa-specific artifact; at this scale of model, a ~1KB copy and one to two heap
allocations do not move the measurement regardless of which transformer performs the
forward pass. Raw data: `experiments/raw/ablation_electra_cpu/`,
`experiments/raw/ablation_electra_gpu/`.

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
# always rerun the baseline 2-3 times as a noise control before trusting any difference

# tokenizer-only comparison
./build-cuda/cpp/rlhfast_tokenizer_bench.exe --num-trials 10 --warmup-steps 5
python scripts/profile/tokenizer_bench.py --num-trials 10 --warmup-steps 5
```
