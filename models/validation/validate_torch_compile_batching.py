"""Independently verify TorchCompileBaseline.score_batch() at batch>1 against
score() at batch=1 on the same rows, the same way hf_reference and onnx_runtime's
batching was validated (docs/batching_experiment.md) -- this system was the one
left un-checked in that pass due to recompilation-related timeouts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from baseline_wrappers import TorchCompileBaseline
from benchmark_harness.dataset import load_requests

MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"


def validate(dataset_path: Path, output_path: Path, batch_size: int, num_rows: int, device: str) -> None:
    requests = load_requests(dataset_path)[:num_rows]
    system = TorchCompileBaseline(model_name=MODEL_NAME, device=device)

    single_rewards = [system.score(request).reward for request in requests]

    batched_rewards: list[float] = []
    for start in range(0, len(requests), batch_size):
        chunk = requests[start : start + batch_size]
        batched_rewards.extend(result.reward for result in system.score_batch(chunk))

    deltas = [abs(a - b) for a, b in zip(single_rewards, batched_rewards, strict=True)]
    payload = {
        "model_name": MODEL_NAME,
        "device": device,
        "batch_size": batch_size,
        "num_rows": len(requests),
        "single_rewards": single_rewards,
        "batched_rewards": batched_rewards,
        "max_abs_error": max(deltas) if deltas else 0.0,
        "mean_abs_error": sum(deltas) / len(deltas) if deltas else 0.0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"batch_size={batch_size} max_abs_error={payload['max_abs_error']} mean_abs_error={payload['mean_abs_error']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("python/benchmark_harness/sample_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("experiments/processed/torch_compile_batching_validation.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-rows", type=int, default=16)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()
    validate(args.dataset, args.output, args.batch_size, args.num_rows, args.device)
