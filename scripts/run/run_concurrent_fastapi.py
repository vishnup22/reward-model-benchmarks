"""Concurrent-load sweep for FastAPIBaseline: N client threads fire real HTTP
requests at the same running uvicorn server concurrently, measuring aggregate
throughput under concurrent load -- the same axis benchmark_main.cpp's
--concurrency flag measures for the C++ engine (docs/concurrency_experiment.md).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from baseline_wrappers import FastAPIBaseline
from benchmark_harness.dataset import load_requests
from benchmark_harness.metrics import percentile
from statistics import mean, median

MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"


def run_sweep(dataset_path: Path, output_path: Path, concurrencies: list[int], num_trials: int) -> None:
    requests = load_requests(dataset_path)
    system = FastAPIBaseline(model_name=MODEL_NAME, device="cpu")
    results = []
    try:
        # warm up
        system.score(requests[0])

        for concurrency in concurrencies:
            total_requests = num_trials * len(requests)
            work_items = [requests[i % len(requests)] for i in range(total_requests)]

            start = time.monotonic()
            if concurrency == 1:
                latencies_ms = [system.score(request).latency_ms for request in work_items]
            else:
                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    latencies_ms = [result.latency_ms for result in pool.map(system.score, work_items)]
            wall_seconds = time.monotonic() - start

            throughput = total_requests / wall_seconds if wall_seconds > 0 else 0.0
            row = {
                "concurrency": concurrency,
                "count": total_requests,
                "p50_ms": median(latencies_ms),
                "p95_ms": percentile(latencies_ms, 0.95),
                "p99_ms": percentile(latencies_ms, 0.99),
                "avg_ms": mean(latencies_ms),
                "throughput_rows_per_sec": throughput,
            }
            print(row)
            results.append(row)
    finally:
        system.shutdown()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "python/benchmark_harness/sample_dataset.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/raw/concurrency_fastapi/fastapi_concurrency.json")
    parser.add_argument("--concurrencies", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--num-trials", type=int, default=1)
    args = parser.parse_args()
    run_sweep(args.dataset, args.output, args.concurrencies, args.num_trials)
