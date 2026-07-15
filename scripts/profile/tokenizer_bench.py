"""Times AutoTokenizer alone, no model inference, for comparison against
cpp/tools/tokenizer_bench_main.cpp.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from statistics import mean, median

from transformers import AutoTokenizer

MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * pct))
    return ordered[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("python/benchmark_harness/sample_dataset.csv"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=5)
    args = parser.parse_args()

    with args.dataset.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"no rows loaded from {args.dataset}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)

    for _ in range(args.warmup_steps):
        tokenizer(rows[0]["prompt"], rows[0]["response"], truncation=False)

    latencies_us: list[float] = []
    for _ in range(args.num_trials):
        for row in rows:
            start = time.perf_counter_ns()
            tokenizer(row["prompt"], row["response"], truncation=False)
            latencies_us.append((time.perf_counter_ns() - start) / 1000.0)

    result = {
        "tokenizer": "python_hf_autotokenizer",
        "count": len(latencies_us),
        "p50_us": median(latencies_us),
        "p95_us": percentile(latencies_us, 0.95),
        "p99_us": percentile(latencies_us, 0.99),
        "avg_us": mean(latencies_us),
    }
    print(
        f"tokenizer=python_hf_autotokenizer count={result['count']} "
        f"p50_us={result['p50_us']:.3f} p95_us={result['p95_us']:.3f} "
        f"p99_us={result['p99_us']:.3f} avg_us={result['avg_us']:.3f}"
    )
    if args.output:
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
