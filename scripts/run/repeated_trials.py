"""repeated launches"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from repeated_trials_lib import ROOT, VCVARS_DUMP, cpu_env, cuda_env, run_repeats, summarize

if not VCVARS_DUMP.exists():
    raise RuntimeError(f"{VCVARS_DUMP} not found -- regenerate it before running this script")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpp-repeats", type=int, default=5)
    parser.add_argument("--python-cpu-repeats", type=int, default=3)
    parser.add_argument("--python-gpu-repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments" / "tables" / "repeated_trials_summary.json")
    args = parser.parse_args()

    all_results: dict[str, list[dict[str, float]]] = {}

    cpu_dir = ROOT / "experiments" / "raw" / "encoder_deberta_v3_reference"
    gpu_dir = ROOT / "experiments" / "raw" / "encoder_deberta_v3_reference_gpu"

    cpp_cpu, _ = run_repeats(
        "cpp_engine_cpu",
        [str(ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"), "--device", "cpu", "--num-trials", "1", "--warmup-steps", "0",
         "--output-dir", str(cpu_dir)],
        {"cpp_engine_cpu": cpu_dir / "rlhfast_cpp_engine_cpu_metrics.json"},
        args.cpp_repeats,
    )
    all_results.update(cpp_cpu)

    cpp_cuda, _ = run_repeats(
        "cpp_engine_cuda",
        [str(ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"), "--device", "cuda", "--num-trials", "1", "--warmup-steps", "0",
         "--output-dir", str(gpu_dir)],
        {"cpp_engine_cuda": gpu_dir / "rlhfast_cpp_engine_cuda_metrics.json"},
        args.cpp_repeats,
        env=cuda_env(),
    )
    all_results.update(cpp_cuda)

    python_cpu, _ = run_repeats(
        "python_baselines_cpu",
        ["python", "scripts/run/run_benchmarks.py", "--config", "configs/benchmarks/encoder_deberta_v3_reference.yaml", "--baseline-device", "cpu"],
        {
            "hf_reference_cpu": cpu_dir / "hf_reference_metrics.json",
            "torch_compile_cpu": cpu_dir / "torch_compile_cpu_metrics.json",
            "fastapi_cpu": cpu_dir / "fastapi_cpu_metrics.json",
        },
        args.python_cpu_repeats,
        env=cpu_env(),
    )
    all_results.update(python_cpu)

    python_gpu, _ = run_repeats(
        "python_baselines_cuda",
        ["python", "scripts/run/run_benchmarks.py", "--config", "configs/benchmarks/encoder_deberta_v3_reference_gpu.yaml", "--baseline-device", "cuda"],
        {
            "hf_reference_cuda": gpu_dir / "hf_reference_metrics.json",
            "torch_compile_cuda": gpu_dir / "torch_compile_cuda_metrics.json",
            "fastapi_cuda": gpu_dir / "fastapi_cuda_metrics.json",
        },
        args.python_gpu_repeats,
        env=cuda_env(),
    )
    all_results.update(python_gpu)

    summary = summarize(all_results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Summary (p50_ms mean [95% CI]) ===")
    for system, entry in summary.items():
        p50 = entry["p50_ms"]
        print(f"{system}: {p50['mean']:.2f} [{p50['ci95_low']:.2f}, {p50['ci95_high']:.2f}] (n={entry['n_runs']})")


if __name__ == "__main__":
    main()
