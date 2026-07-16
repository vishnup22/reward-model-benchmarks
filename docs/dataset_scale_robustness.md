# Does the core finding hold on a larger dataset?

Every result elsewhere in this repository uses the 60-row
`python/benchmark_harness/sample_dataset.csv` (20 rows each at approximately
32/128/512 real tokens, drawn from Anthropic/hh-rlhf `helpful-base`). 60 rows is
adequate for what is actually claimed (a within-machine backend comparison, not a
claim about the input distribution), but a natural question for a paper is whether
the headline finding is an artifact of a small sample. This document adds a second,
larger sample as a robustness check; it does **not** replace the primary 60-row
results used elsewhere in this repository.

## What was built

`scripts/build/build_sample_dataset.py` gained a `--rows-per-bucket` override (using
the same sampling logic — the same three length buckets, the same real
Anthropic/hh-rlhf source, the same seed `20260714`), so a larger sample can be
regenerated without duplicating the script.
`python/benchmark_harness/sample_dataset_large.csv` was generated with 50
rows/bucket (150 rows total, 2.5x the primary set) rather than overwriting the
original 60-row file that every other document, table, and figure in this
repository already references.

```bash
python scripts/build/build_sample_dataset.py --rows-per-bucket 50 \
    --output python/benchmark_harness/sample_dataset_large.csv
```

## Result: the core finding holds

CPU, DeBERTa, 150 rows, single run each (see "What was not rerun" below):

| system | p50 (ms), 60 rows (`findings.md`) | p50 (ms), 150 rows |
|---|---|---|
| RLHFast C++ engine | 335.9 | 407.1 |
| HF eager (PyTorch) | 602.4 | 894.1 |
| ONNX Runtime (Python) | ~349 | 381.6 |

Ratios (hf_reference / ONNX-Runtime-based system):

| ratio | 60 rows | 150 rows |
|---|---|---|
| hf_reference / C++ engine | ~1.79x | ~2.20x |
| hf_reference / onnx_runtime (Python) | ~1.7x (`docs/speedup_isolation.md`) | ~2.34x |

Absolute latencies are higher at 150 rows because the bucket sampling drew a
different, independent set of real rows, not a superset of the 60-row set (both were
sampled from the same seed but with different `--rows-per-bucket`, so the exact token
counts within each bucket differ); this reflects the sampled data, not a change in
system behavior. The finding that matters — that ONNX Runtime, and the C++ engine
built on it, is substantially faster than PyTorch eager mode for this workload —
holds at 2.5x the sample size, and the effect is, if anything, larger here (2.2-2.3x
versus 1.7-1.8x), consistent with `docs/backup_model_check.md`'s finding that this
ratio varies by workload/model but never disappears or reverses.

## What was not rerun (scope of this check)

- **Single run, no confidence interval.** The primary 60-row results use 3-5
  independent process launches (`docs/statistical_rigor.md`); this check uses one
  launch per system, so the 150-row numbers should be treated as a directional
  confirmation rather than a confidence-interval-backed replacement for the primary
  results.
- **`torch_compile` and GPU were not rerun** on the 150-row set. `torch_compile`
  recompiles for each distinct input shape, and single-request (unbatched) scoring
  over 150 rows of varying real lengths implies up to 150 separate CPU compilations,
  which was impractical within this check's time budget. This was skipped rather
  than run partially and reported misleadingly.
- **Batching has since been rerun** on the 150-row set (CPU and GPU, naive versus
  bucketed, batch sizes 1/2/4/8); see the "Rerun at 2.5x scale" section in
  `docs/batching_experiment.md`. The conclusion matches the primary 60-row numbers
  within noise.
- **Ablations were not rerun** on the larger set. The fixed-row methodology in
  `docs/ablations_experiment.md` isolates noise by repeating a single *fixed* row 200
  times, so it is dataset-size-invariant by construction, and reusing additional rows
  from a larger dataset would not test anything different.

## Multi-machine testing: still out of scope, and why

`experiments/SCOPE.md` originally scoped this study to a single reference machine
(`configs/hardware/reference_machine.yaml`); that scope decision is preserved in
README.md's "Out of scope" section. That remains true here: this project has access
to exactly one development machine (the one specified in that file), not a second
physical or cloud machine against which to cross-validate. This is a genuine
limitation for generalization claims (for example, whether the CPU-versus-GPU story
holds on server-class hardware, different CPU microarchitectures, or a different
operating system) and should be stated as such in the paper's limitations section,
not omitted or implied to have been checked. If a second machine becomes available,
the reproducibility package (`docs/reproducing.md`) is structured so the entire
pipeline (export, parity validation, benchmarking, figure generation) can be rerun
there directly.
