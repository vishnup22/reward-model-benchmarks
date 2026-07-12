from __future__ import annotations

import argparse
import json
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


def validate(output_path: Path, dataset_path: Path) -> None:
    engine = RewardEngine.create_default(
        EngineConfig(
            backend_name="hf_reference",
            model_name=MODEL_NAME,
            tokenizer_name=MODEL_NAME,
            device="cpu",
        )
    )
    requests = load_requests(dataset_path)
    results = [engine.score(request) for request in requests]
    payload = [
        {
            "prompt": request.prompt,
            "response": request.response,
            "reward": result.reward,
            "latency_ms": result.latency_ms,
            "token_count": result.token_count,
        }
        for request, result in zip(requests, results, strict=True)
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("experiments/processed/validation_outputs.json"))
    parser.add_argument("--dataset", type=Path, default=Path("python/benchmark_harness/sample_dataset.csv"))
    args = parser.parse_args()
    validate(args.output, args.dataset)
