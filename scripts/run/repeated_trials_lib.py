"""shared helpers"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VCVARS_DUMP = Path.home() / "AppData/Local/Temp/vcvars_env.txt"


def _with_vcvars(env: dict[str, str]) -> dict[str, str]:
    # needs cl.exe
    if not VCVARS_DUMP.exists():
        return env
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
    # t table
    t_table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
    t = t_table.get(n - 1, 1.96)
    half_width = t * sd / (n ** 0.5)
    return m, sd, half_width


def run_repeats(name: str, cmd: list[str], metrics_paths: dict[str, Path], repeats: int, env=None,
                 allow_failures: bool = False) -> tuple[dict[str, list[dict[str, float]]], int]:
    """repeated launches"""
    collected: dict[str, list[dict[str, float]]] = {key: [] for key in metrics_paths}
    failures = 0
    for i in range(repeats):
        print(f"[{name}] repeat {i + 1}/{repeats}: {' '.join(cmd)}")
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode != 0:
            if allow_failures:
                print(f"[{name}] repeat {i + 1}/{repeats} failed (exit {result.returncode}), recording as a crash")
                failures += 1
                continue
            raise subprocess.CalledProcessError(result.returncode, cmd)
        for key, path in metrics_paths.items():
            collected[key].append(read_metrics(path))
    return collected, failures


def summarize(all_results: dict[str, list[dict[str, float]]], failures: dict[str, int] | None = None
              ) -> dict[str, dict[str, object]]:
    summary: dict[str, dict[str, object]] = {}
    failures = failures or {}
    for system, runs in all_results.items():
        entry: dict[str, object] = {"n_runs": len(runs), "n_failures": failures.get(system, 0)}
        if not runs:
            summary[system] = entry
            continue
        for metric in ["p50_ms", "p95_ms", "avg_ms", "throughput_rows_per_sec"]:
            values = [run[metric] for run in runs if metric in run and run[metric] >= 0]
            if not values:
                continue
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
