"""followup sweeps"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from repeated_trials_lib import ROOT, cpu_env, cuda_env, run_repeats, summarize

BATCH_CONFIGS = [(1, False), (2, False), (2, True), (4, False), (4, True), (8, False), (8, True)]
CONCURRENCY_LEVELS = [2, 4, 8]


def build_name(base: str, model: str, batch_size: int = 1, bucketed: bool = False,
                concurrency: int = 1, multi_instance: bool = False,
                zero_copy: bool = False, preallocate: bool = False) -> str:
    """matches cpp"""
    name = base
    if model == "electra":
        name += "_electra"
    if concurrency > 1:
        name += f"_concurrency{concurrency}"
        name += "_multiinstance" if multi_instance else "_shared"
    if batch_size > 1:
        name += f"_batch{batch_size}"
        name += "_bucketed" if bucketed else "_naive"
    if zero_copy:
        name += "_zerocopy"
    if preallocate:
        name += "_prealloc"
    return name


def devices_for(filter_: str | None) -> list[tuple[str, dict]]:
    all_devices = [("cpu", cpu_env()), ("cuda", cuda_env())]
    if filter_:
        return [d for d in all_devices if d[0] == filter_]
    return all_devices


def electra_batching(repeats: int, device_filter: str | None, results: dict, failures: dict) -> None:
    exes = {"cpu": ROOT / "build/cpp/rlhfast_benchmark.exe", "cuda": ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"}
    out_dirs = {"cpu": ROOT / "experiments/raw/batching_electra_cpu", "cuda": ROOT / "experiments/raw/batching_electra_gpu"}
    bases = {"cpu": "rlhfast_cpp_engine_cpu", "cuda": "rlhfast_cpp_engine_cuda"}
    for device, env in devices_for(device_filter):
        out_dir, base = out_dirs[device], bases[device]
        for batch_size, bucketed in BATCH_CONFIGS:
            name = build_name(base, "electra", batch_size, bucketed)
            cmd = [str(exes[device]), "--device", device, "--model", "electra", "--output-dir", str(out_dir),
                   "--name", base, "--num-trials", "2", "--warmup-steps", "1", "--batch-size", str(batch_size)]
            if bucketed:
                cmd.append("--bucket-batches")
            key = f"{device}::{name}"
            collected, fail = run_repeats(key, cmd, {key: out_dir / f"{name}_metrics.json"}, repeats, env=env)
            results.update(collected)
            failures[key] = fail


def large_batching(repeats: int, device_filter: str | None, results: dict, failures: dict) -> None:
    dataset = str(ROOT / "python/benchmark_harness/sample_dataset_large.csv")
    exes = {"cpu": ROOT / "build/cpp/rlhfast_benchmark.exe", "cuda": ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"}
    out_dirs = {"cpu": ROOT / "experiments/raw/batching_large_cpu", "cuda": ROOT / "experiments/raw/batching_large_gpu"}
    bases = {"cpu": "rlhfast_cpp_engine_cpu", "cuda": "rlhfast_cpp_engine_cuda"}
    for device, env in devices_for(device_filter):
        out_dir, base = out_dirs[device], bases[device]
        for batch_size, bucketed in BATCH_CONFIGS:
            name = build_name(base, "deberta", batch_size, bucketed)
            cmd = [str(exes[device]), "--device", device, "--dataset", dataset, "--output-dir", str(out_dir),
                   "--name", base, "--num-trials", "2", "--warmup-steps", "1", "--batch-size", str(batch_size)]
            if bucketed:
                cmd.append("--bucket-batches")
            key = f"{device}::{name}"
            collected, fail = run_repeats(key, cmd, {key: out_dir / f"{name}_metrics.json"}, repeats, env=env)
            results.update(collected)
            failures[key] = fail


def electra_ablation(repeats: int, device_filter: str | None, results: dict, failures: dict) -> None:
    dataset = str(ROOT / "experiments/raw/ablation_fixed_row.csv")
    exes = {"cpu": ROOT / "build/cpp/rlhfast_benchmark.exe", "cuda": ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"}
    out_dirs = {"cpu": ROOT / "experiments/raw/ablation_electra_cpu_ci", "cuda": ROOT / "experiments/raw/ablation_electra_gpu_ci"}
    configs = [("baseline", False, False), ("zerocopy", True, False), ("prealloc", False, True)]
    for device, env in devices_for(device_filter):
        out_dir = out_dirs[device]
        for base_name, zero_copy, preallocate in configs:
            name = build_name(base_name, "electra", zero_copy=zero_copy, preallocate=preallocate)
            cmd = [str(exes[device]), "--device", device, "--model", "electra", "--dataset", dataset,
                   "--num-trials", "200", "--warmup-steps", "20", "--output-dir", str(out_dir), "--name", base_name]
            if zero_copy:
                cmd.append("--zero-copy")
            if preallocate:
                cmd.append("--preallocate")
            key = f"{device}::{name}"
            collected, fail = run_repeats(key, cmd, {key: out_dir / f"{name}_metrics.json"}, repeats, env=env)
            results.update(collected)
            failures[key] = fail


def concurrency(repeats: int, device_filter: str | None, results: dict, failures: dict) -> None:
    exes = {"cpu": ROOT / "build/cpp/rlhfast_benchmark.exe", "cuda": ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"}
    out_dirs = {"cpu": ROOT / "experiments/raw/concurrency_cpu", "cuda": ROOT / "experiments/raw/concurrency_gpu"}
    bases = {"cpu": "rlhfast_cpp_engine_cpu", "cuda": "rlhfast_cpp_engine_cuda"}
    for device, env in devices_for(device_filter):
        out_dir, base = out_dirs[device], bases[device]
        for model in ["deberta", "electra"]:
            for level in CONCURRENCY_LEVELS:
                for multi_instance in (False, True):
                    name = build_name(base, model, concurrency=level, multi_instance=multi_instance)
                    cmd = [str(exes[device]), "--device", device, "--model", model, "--output-dir", str(out_dir),
                           "--name", base, "--num-trials", "1", "--warmup-steps", "1", "--concurrency", str(level)]
                    if multi_instance:
                        cmd.append("--multi-instance")
                    key = f"{device}::{name}"
                    # gpu oom
                    allow_fail = device == "cuda" and multi_instance and level == 8
                    collected, fail = run_repeats(key, cmd, {key: out_dir / f"{name}_metrics.json"}, repeats,
                                                   env=env, allow_failures=allow_fail)
                    results.update(collected)
                    failures[key] = fail


CATEGORIES = {
    "electra-batching": electra_batching,
    "large-batching": large_batching,
    "electra-ablation": electra_ablation,
    "concurrency": concurrency,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", required=True, choices=sorted(CATEGORIES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                         help="restrict to one device; default runs both")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    output = args.output or ROOT / "experiments" / "tables" / f"repeated_{args.category.replace('-', '_')}_summary.json"

    results: dict[str, list[dict[str, float]]] = {}
    failures: dict[str, int] = {}
    CATEGORIES[args.category](args.repeats, args.device, results, failures)

    summary = summarize(results, failures)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n=== {args.category} summary (p50_ms mean [95% CI]) ===")
    for system, entry in summary.items():
        if "p50_ms" in entry:
            p50 = entry["p50_ms"]
            print(f"{system}: {p50['mean']:.2f} [{p50['ci95_low']:.2f}, {p50['ci95_high']:.2f}] "
                  f"(n={entry['n_runs']}, failures={entry['n_failures']})")
        else:
            print(f"{system}: no successful runs (n={entry['n_runs']}, failures={entry['n_failures']})")


if __name__ == "__main__":
    main()
