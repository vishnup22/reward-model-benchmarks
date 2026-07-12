from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from benchmark_harness.dataset import load_requests
from rlhfast.config import EngineConfig
from rlhfast.engine import RewardEngine

MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"


def validate(dataset_path: Path, onnx_model_path: Path | None, output_path: Path) -> None:
    requests = load_requests(dataset_path)
    reference_engine = RewardEngine.create_default(
        EngineConfig(
            backend_name="hf_reference",
            model_name=MODEL_NAME,
            tokenizer_name=MODEL_NAME,
            device="cpu",
        )
    )
    reference_scores = [reference_engine.score(request) for request in requests]

    payload: dict[str, object] = {
        "dataset": str(dataset_path),
        "reference_backend": "hf_reference",
        "num_examples": len(requests),
        "reference_scores": [result.reward for result in reference_scores],
    }

    if onnx_model_path is not None:
        onnx_engine = RewardEngine.create_default(
            EngineConfig(
                backend_name="onnx_runtime",
                model_name=MODEL_NAME,
                tokenizer_name=MODEL_NAME,
                onnx_model_path=onnx_model_path,
                device="cpu",
            )
        )
        onnx_scores = [onnx_engine.score(request) for request in requests]
        deltas = [abs(lhs.reward - rhs.reward) for lhs, rhs in zip(reference_scores, onnx_scores, strict=True)]
        payload["onnx_model_path"] = str(onnx_model_path)
        payload["onnx_scores"] = [result.reward for result in onnx_scores]
        payload["parity"] = {
            "max_abs_error": max(deltas) if deltas else 0.0,
            "mean_abs_error": statistics.mean(deltas) if deltas else 0.0,
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("python/benchmark_harness/sample_dataset.csv"))
    parser.add_argument("--onnx-model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("experiments/processed/deberta_v3_validation.json"))
    args = parser.parse_args()
    validate(args.dataset, args.onnx_model, args.output)
