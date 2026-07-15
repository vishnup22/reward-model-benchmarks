from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from rlhfast.config import BenchmarkConfig
from rlhfast.engine import RewardEngine
from rlhfast.types import RewardRequest, RewardResult

from .dataset import load_requests
from .metrics import summarize_results


class ScoringSystem(Protocol):
    def score(self, request: RewardRequest) -> RewardResult:
        ...


class BenchmarkRunner:
    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_engine(self) -> dict[str, float]:
        requests = load_requests(self.config.workload.dataset_path)
        engine = RewardEngine.create_default(self.config.engine)
        results = self._run_requests(engine, requests)
        return self._write_outputs(self.config.engine.backend_name, requests, results)

    def run_system(self, name: str, system: ScoringSystem) -> dict[str, float]:
        requests = load_requests(self.config.workload.dataset_path)
        results = self._run_requests(system, requests)
        return self._write_outputs(name, requests, results)

    def run_system_batched(
        self, name: str, system, batch_size: int, bucket_batches: bool = False
    ) -> dict[str, float]:
        # mirrors the C++ engine's --batch-size/--bucket-batches
        requests = load_requests(self.config.workload.dataset_path)
        if bucket_batches:
            requests = sorted(requests, key=lambda request: int(request.metadata.get("token_count", 0)))

        batches = [requests[i : i + batch_size] for i in range(0, len(requests), batch_size)]

        for _ in range(self.config.workload.warmup_steps):
            system.score_batch(batches[0])

        results: list[RewardResult] = []
        for _ in range(self.config.workload.num_trials):
            for batch in batches:
                results.extend(system.score_batch(batch))

        return self._write_outputs(name, requests, results)

    def _run_requests(self, system: ScoringSystem, requests: list[RewardRequest]) -> list[RewardResult]:
        results: list[RewardResult] = []
        for _ in range(self.config.workload.warmup_steps):
            system.score(requests[0])
        for _ in range(self.config.workload.num_trials):
            for request in requests:
                results.append(system.score(request))
        return results

    def _write_outputs(
        self,
        name: str,
        requests: list[RewardRequest],
        results: list[RewardResult],
    ) -> dict[str, float]:
        metrics = summarize_results(results)
        metrics_path = self.output_dir / f"{name}_metrics.json"
        raw_path = self.output_dir / f"{name}_raw.csv"
        config_path = self.output_dir / f"{name}_config.json"

        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        config_path.write_text(json.dumps(asdict(self.config), indent=2, default=str), encoding="utf-8")

        with raw_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow([
                "prompt",
                "response",
                "reward",
                "latency_ms",
                "token_count",
                "used_zero_copy",
                "backend",
                "model_name",
            ])
            for request, result in zip(requests * self.config.workload.num_trials, results, strict=False):
                writer.writerow(
                    [
                        request.prompt,
                        request.response,
                        result.reward,
                        result.latency_ms,
                        result.token_count,
                        result.used_zero_copy,
                        result.metadata.get("backend", "unknown"),
                        result.metadata.get("model_name", "unknown"),
                    ]
                )
        return metrics
