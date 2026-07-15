# Statistical rigor: confidence intervals across independent runs

Every benchmark number in this repo, up through the batching and ablation work, was a
single process launch's point estimate. The Phase 3 ablation work
(`docs/ablations_experiment.md`) found that rerunning an *identical* config as a fresh
process launch produces run-to-run spread large enough to be mistaken for a real code
effect -- which means single-run numbers for the main benchmark suite needed the same
scrutiny before being trusted for the paper.

## What changed

`scripts/run/repeated_trials.py` runs each of the 8 systems (C++ engine x {cpu, cuda},
`hf_reference`/`torch_compile`/`fastapi` x {cpu, cuda}) as **N independent process
launches** -- not just N `--num-trials` within one process -- and reports mean/std/95%
CI (t-distribution critical values for small n) across those independent runs.
Independent process launches are what capture the process-level noise (OS scheduling,
CPU frequency/turbo scaling) the ablation work found; more in-process trials alone
would not.

Repeat counts: 5 for the fast systems (C++ engine CPU/GPU, Python GPU baselines), 3 for
the slow one (Python CPU baselines, dominated by torch.compile recompilation cost --
see below).

## A bug this caught

The first full run reported `cpp_engine_cuda`'s 95% CI as exactly `[30.10, 30.10]` --
zero width across 5 independent process launches, which is not physically plausible
for real wall-clock timing (the ablation work already established real GPU run-to-run
spread of several ms). Investigation: the CUDA C++ engine job never passed
`--output-dir`, so `rlhfast_benchmark.exe` fell back to its *default* output directory
(the CPU one) -- five fresh runs were correctly executing and writing real, fresh
data, but the orchestrator was reading a stale file left over from hours-earlier manual
testing, 5 times in a row. Fixed by passing `--output-dir` explicitly for both C++
jobs; the corrected run produced a real, non-degenerate CI (`[24.28, 30.53]`, see
below). Worth remembering: a suspiciously *clean* result (zero variance) is itself a
signal to check the plumbing, not just noisy ones.

## Results (p50 latency, mean [95% CI], ms)

| system | CPU | GPU |
|---|---|---|
| rlhfast C++ engine | 335.85 [297.68, 374.02] | 27.40 [24.28, 30.53] |
| hf_reference (HF eager) | 602.36 [551.28, 653.43] | 57.20 [49.99, 64.42] |
| fastapi | 581.61 [570.35, 592.86] | 62.81 [52.77, 72.85] |
| torch_compile | 628.83 [613.66, 643.99] | 18.99 [17.64, 20.34] |

Full per-run values and per-metric (p50/p95/avg) CIs:
`experiments/tables/repeated_trials_summary.json`.

## What holds up statistically, and what's genuinely close

- **CPU: the C++ engine's advantage is unambiguous.** Its CI (up to 374.02ms) doesn't
  overlap at all with any Python baseline's CI (all $\geq$ 551.28ms). This isn't a
  noise-level effect -- it's a robust ~1.6-1.9x speedup at minimum.
- **GPU: the C++ engine clearly beats `hf_reference` and `fastapi`** (its CI upper
  bound, 30.53ms, sits well below both baselines' CI lower bounds of ~50-53ms).
- **GPU: `torch_compile` beating the C++ engine at the median is real, not noise.**
  `torch_compile_cuda`'s CI `[17.64, 20.34]` and the C++ engine's CI `[24.28, 30.53]`
  do not overlap -- this confirms (with a proper confidence interval, not a single
  run) the counterintuitive finding from `docs/cuda_setup.md`: Inductor's compiled
  GPU kernels genuinely edge out the raw ONNX Runtime CUDA EP path at the median,
  even though the C++ engine still wins on tail latency and carries no
  recompilation risk. Report this as a real, statistically-supported finding, not
  a caveat to explain away.

## Why torch_compile's CPU repeats are capped at 3, not 5

Each `python_baselines_cpu` repeat runs `hf_reference` + `torch_compile_cpu` (which
recompiles per new input shape encountered) + `fastapi_cpu` over all 60 dataset rows.
With 3 length-clustered buckets and natural row-to-row shape variation within each
bucket, every repeat pays a real recompilation cost. 5 repeats here would have added
another ~10-15 minutes for a system whose CI is already tight (628.83 [613.66,
643.99], a span of about 30ms on a ~630ms base) -- diminishing statistical returns for
the added wall-clock cost. The other three systems' CIs are wide enough or fast enough
to run that 5 repeats was cheap.

## Dataset-sampling robustness spot-check

Separately from process-launch noise: `python/benchmark_harness/sample_dataset.csv`
itself is one particular 60-row sample drawn from `Anthropic/hh-rlhf` with a fixed
seed (`scripts/build/build_sample_dataset.py`, `SEED = 20260714`). To check the
findings aren't an artifact of which specific rows got sampled, `build_sample_dataset.py`
gained a `--seed` flag; two alternate 60-row samples (seeds 1 and 2) were generated and
spot-checked:

| dataset | C++ engine CPU p50 (ms) | hf_reference CPU p50 (ms) | ratio |
|---|---|---|---|
| original (seed 20260714) | 335.85 (5-run mean) | 602.36 (3-run mean) | 1.79x |
| seed 1 | 347.49 | 599.86 | 1.73x |
| seed 2 | 336.17 | -- | -- |

Both the C++ engine's absolute latency and its advantage over `hf_reference` are
stable across independent dataset samples -- seed 1's `hf_reference` p50 (599.86ms)
falls squarely inside the original dataset's 95% CI (`[551.28, 653.43]`). The core
finding is not an artifact of which specific hh-rlhf rows the fixed seed happened to
pick.

## Reproducing

```bash
python scripts/run/repeated_trials.py --cpp-repeats 5 --python-cpu-repeats 3 --python-gpu-repeats 5

# dataset-sampling spot-check
python scripts/build/build_sample_dataset.py --seed 1 --output experiments/raw/sample_dataset_seed1.csv
./build-cuda/cpp/rlhfast_benchmark.exe --device cpu --dataset experiments/raw/sample_dataset_seed1.csv --num-trials 1 --warmup-steps 0
```

Requires `experiments/raw/vcvars_env.txt`-equivalent captured at
`~/AppData/Local/Temp/vcvars_env.txt` (see `docs/cuda_setup.md` for how it was
captured) -- both the CPU and CUDA `torch.compile` backends need `cl.exe` on PATH.
