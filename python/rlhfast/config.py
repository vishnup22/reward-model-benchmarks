from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EngineConfig:
    backend_name: str = "mock_onnx"
    model_name: str = "OpenAssistant/reward-model-deberta-v3-large-v2"
    tokenizer_name: str = "OpenAssistant/reward-model-deberta-v3-large-v2"
    onnx_model_path: Path | None = None
    max_batch_size: int = 8
    enable_zero_copy: bool = False
    enable_native_tokenizer: bool = True
    precision: str = "fp32"
    device: str = "cpu"
    local_files_only: bool = True


@dataclass(slots=True)
class WorkloadConfig:
    dataset_path: Path
    batch_sizes: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    prompt_length_buckets: list[int] = field(default_factory=lambda: [32, 128, 512])
    concurrency_levels: list[int] = field(default_factory=lambda: [1])
    num_trials: int = 5
    warmup_steps: int = 10


@dataclass(slots=True)
class BenchmarkConfig:
    name: str
    engine: EngineConfig
    workload: WorkloadConfig
    output_dir: Path

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BenchmarkConfig":
        engine_dict = dict(payload["engine"])
        if engine_dict.get("onnx_model_path"):
            engine_dict["onnx_model_path"] = Path(engine_dict["onnx_model_path"])
        engine = EngineConfig(**engine_dict)
        workload_dict = dict(payload["workload"])
        workload_dict["dataset_path"] = Path(workload_dict["dataset_path"])
        workload = WorkloadConfig(**workload_dict)
        return cls(
            name=payload["name"],
            engine=engine,
            workload=workload,
            output_dir=Path(payload["output_dir"]),
        )
