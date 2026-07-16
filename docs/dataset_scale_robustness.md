# Does the core finding hold on a bigger dataset?

Every result elsewhere in this repo uses the 60-row
`python/benchmark_harness/sample_dataset.csv` (20 rows each at ~32/128/512 real
tokens, from Anthropic/hh-rlhf `helpful-base`). 60 rows is enough for what's actually
claimed (a within-machine backend comparison, not a claim about the input
distribution), but a natural question for a paper is whether the headline finding is
an artifact of a small sample. This adds a second, larger sample as a robustness
check. It does **not** replace the primary 60-row results used everywhere else.

## What was built

`scripts/build/build_sample_dataset.py` gained a `--rows-per-bucket` override (same
sampling logic, same three length buckets, same real Anthropic/hh-rlhf source, same
seed `20260714`) so a bigger sample can be regenerated without duplicating the
script. `python/benchmark_harness/sample_dataset_large.csv` was generated with 50
rows/bucket (150 rows total, 2.5x the primary set) rather than overwriting the
original 60-row file that every other doc/table/figure in this repo already
references.

```bash
python scripts/build/build_sample_dataset.py --rows-per-bucket 50 \
    --output python/benchmark_harness/sample_dataset_large.csv
```

## Result: the core finding holds

CPU, DeBERTa, 150 rows, single run each (see "What wasn't rerun" below):

| system | p50 (ms), 60 rows (`findings.md`) | p50 (ms), 150 rows |
|---|---|---|
| RLHFast C++ engine | 335.9 | 407.1 |
| HF eager (PyTorch) | 602.4 | 894.1 |
| ONNX Runtime (Python) | ~349 | 381.6 |

Ratios (hf_reference / onnx-runtime-based system):

| ratio | 60 rows | 150 rows |
|---|---|---|
| hf_reference / C++ engine | ~1.79x | ~2.20x |
| hf_reference / onnx_runtime (Python) | ~1.7x (`docs/speedup_isolation.md`) | ~2.34x |

Absolute latencies are higher at 150 rows because the bucket sampling drew a
different, independent set of real rows, not a superset of the 60-row set (both were
sampled from the same seed but with different `--rows-per-bucket`, so the exact token
counts within each bucket differ), not because anything about the systems changed.
The finding that matters, that ONNX Runtime (and the C++ engine built on it) is
substantially faster than PyTorch eager mode for this workload, holds at 2.5x the
sample size, and the effect is, if anything, bigger here (2.2-2.3x vs 1.7-1.8x),
consistent with `docs/backup_model_check.md`'s finding that this ratio varies by
workload/model but never disappears or reverses.

## What wasn't rerun (being honest about the scope of this check)

- **Single run, no confidence interval.** The primary 60-row results use 3-5
  independent process launches (`docs/statistical_rigor.md`); this check is one
  launch per system, so treat the 150-row numbers as a directional confirmation, not
  a CI-backed replacement for the primary results.
- **`torch_compile` and GPU were not rerun** on the 150-row set. `torch_compile`
  recompiles per distinct input shape, and single-request (unbatched) scoring over
  150 rows of varying real lengths means up to 150 separate CPU compilations, which
  was impractical within this check's time budget. Skipped rather than run partially
  and reported misleadingly.
- **Batching has since been rerun** on the 150-row set (CPU+GPU, naive vs bucketed,
  batch sizes 1/2/4/8). See the "Rerun at 2.5x scale" section in
  `docs/batching_experiment.md`. Same conclusion within noise of the primary 60-row
  numbers.
- **Ablations were not rerun** on the larger set. The fixed-row methodology in
  `docs/ablations_experiment.md` isolates noise by repeating one *fixed* row 200
  times, so it's dataset-size-invariant by construction and reusing more rows from a
  bigger dataset wouldn't test anything different.

## Multi-machine testing: still out of scope, and why

`experiments/SCOPE.md` already scopes this study to a single reference machine
(`configs/hardware/reference_machine.yaml`). That remains true here: this project has
access to exactly one development machine (the one specced in that file), not a
second physical or cloud machine to cross-check against. This is a real limitation
for generalization claims (for example, "does the CPU-vs-GPU story hold on
server-class hardware, different CPU microarchitectures, or a different OS") and
should be stated as such in the paper's limitations section, not silently left out or
implied to have been checked. If a second machine becomes available later, the
reproducibility package (`docs/reproducing.md`) is written so the entire pipeline
(export, parity-validate, benchmark, figures) can be rerun there directly.
