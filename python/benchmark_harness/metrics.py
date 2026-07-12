from __future__ import annotations

from statistics import mean, median

from rlhfast.types import RewardResult


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * pct))
    return ordered[index]


def summarize_results(results: list[RewardResult]) -> dict[str, float]:
    latencies = [result.latency_ms for result in results]
    tokens = [result.token_count for result in results]
    return {
        "count": float(len(results)),
        "avg_tokens": mean(tokens) if tokens else 0.0,
        "p50_ms": median(latencies) if latencies else 0.0,
        "p95_ms": percentile(latencies, 0.95),
        "p99_ms": percentile(latencies, 0.99),
        "avg_ms": mean(latencies) if latencies else 0.0,
    }
