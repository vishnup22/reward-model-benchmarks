"""Reruns each benchmark system as N separate process launches and reports
mean/std/95% CI. Separate launches, not just more --num-trials in one
process, because we found real process-to-process noise (see
docs/ablations_experiment.md) big enough to fake a code effect.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VCVARS_DUMP = Path.home() / "AppData/Local/Temp/vcvars_env.txt"


def _with_vcvars(env: dict[str, str]) -> dict[str, str]:
    # torch.compile needs cl.exe on PATH, CPU and CUDA backends both (see docs/cuda_setup.md)
    if not VCVARS_DUMP.exists():
        raise RuntimeError(f"{VCVARS_DUMP} not found -- regenerate it before running this script")
    # merge case-insensitively so we don't end up with both "Path" and "PATH"
    lower_to_actual = {key.lower(): key for key in env}
    for line in VCVARS_DUMP.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        target_key = lower_to_actual.get(key.lower(), key)
        env[target_key] = value
        lower_to_actual[key.lower()] = target_key
    return env


def _set_ci(env: dict[str, str], key: str, value: str) -> None:
    for existing in env:
        if existing.lower() == key.lower():
            env[existing] = value
            return
    env[key] = value


def _get_ci(env: dict[str, str], key: str, default: str = "") -> str:
    for existing, value in env.items():
        if existing.lower() == key.lower():
            return value
    return default


def cpu_env() -> dict[str, str]:
    return _with_vcvars(os.environ.copy())


def cuda_env() -> dict[str, str]:
    env = _with_vcvars(os.environ.copy())
    cuda_home = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
    cuda_bin = cuda_home + r"\bin"
    cudnn_bin = str(Path.home() / "AppData/Roaming/Python/Python314/site-packages/nvidia/cudnn/bin")
    cublas_bin = str(Path.home() / "AppData/Roaming/Python/Python314/site-packages/nvidia/cublas/bin")
    _set_ci(env, "CUDA_PATH", cuda_home)
    _set_ci(env, "PATH", os.pathsep.join([cuda_bin, cudnn_bin, cublas_bin, _get_ci(env, "PATH")]))
    return env


def read_metrics(path: Path) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))


def ci95(values: list[float]) -> tuple[float, float, float]:
    n = len(values)
    m = statistics.mean(values)
    if n < 2:
        return m, 0.0, 0.0
    sd = statistics.stdev(values)
    # t critical values for 95% CI, small-n table (df = n-1)
    t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    t = t_table.get(n - 1, 1.96)
    half_width = t * sd / (n ** 0.5)
    return m, sd, half_width


def run_repeats(name: str, cmd: list[str], metrics_paths: dict[str, Path], repeats: int, env=None) -> dict[str, list[dict[str, float]]]:
    collected: dict[str, list[dict[str, float]]] = {key: [] for key in metrics_paths}
    for i in range(repeats):
        print(f"[{name}] repeat {i + 1}/{repeats}: {' '.join(cmd)}")
        subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for key, path in metrics_paths.items():
            collected[key].append(read_metrics(path))
    return collected


def summarize(all_results: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    for system, runs in all_results.items():
        entry: dict[str, object] = {"n_runs": len(runs)}
        for metric in ["p50_ms", "p95_ms", "avg_ms"]:
            values = [run[metric] for run in runs]
            mean, sd, half_width = ci95(values)
            entry[metric] = {
                "mean": mean,
                "std": sd,
                "ci95_low": mean - half_width,
                "ci95_high": mean + half_width,
                "values": values,
            }
        summary[system] = entry
    return summary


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

    cpp_cpu = run_repeats(
        "cpp_engine_cpu",
        [str(ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"), "--device", "cpu", "--num-trials", "1", "--warmup-steps", "0",
         "--output-dir", str(cpu_dir)],
        {"cpp_engine_cpu": cpu_dir / "rlhfast_cpp_engine_cpu_metrics.json"},
        args.cpp_repeats,
    )
    all_results.update(cpp_cpu)

    cpp_cuda = run_repeats(
        "cpp_engine_cuda",
        [str(ROOT / "build-cuda/cpp/rlhfast_benchmark.exe"), "--device", "cuda", "--num-trials", "1", "--warmup-steps", "0",
         "--output-dir", str(gpu_dir)],
        {"cpp_engine_cuda": gpu_dir / "rlhfast_cpp_engine_cuda_metrics.json"},
        args.cpp_repeats,
        env=cuda_env(),
    )
    all_results.update(cpp_cuda)

    python_cpu = run_repeats(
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

    python_gpu = run_repeats(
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
