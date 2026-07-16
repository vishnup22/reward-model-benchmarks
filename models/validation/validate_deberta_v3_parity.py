from __future__ import annotations

import argparse
import csv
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
from rlhfast.engine import HuggingFacePairTokenizer, RewardEngine

MODEL_NAME = "OpenAssistant/reward-model-deberta-v3-large-v2"


def emit_tokens_csv(dataset_path: Path, reference_scores: list, output_path: Path, model_name: str = MODEL_NAME) -> None:
    """Dump real-tokenizer input_ids/attention_mask alongside the HF reference
    reward for each request, so non-Python backends (e.g. the C++ engine) can
    be scored on identical, real vocabulary inputs -- decoupling "does the
    inference session compute the right thing" from "does this backend's own
    tokenizer match the model's vocabulary".
    """
    requests = load_requests(dataset_path)
    tokenizer = HuggingFacePairTokenizer(model_name, local_files_only=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["input_ids", "attention_mask", "token_type_ids", "reference_reward"])
        for request, result in zip(requests, reference_scores, strict=True):
            encoded = tokenizer.tokenize(request)
            input_ids = encoded["input_ids"][0].tolist()
            attention_mask = encoded["attention_mask"][0].tolist()
            token_type_ids = encoded["token_type_ids"][0].tolist() if "token_type_ids" in encoded else [0] * len(input_ids)
            writer.writerow(
                [
                    ";".join(str(v) for v in input_ids),
                    ";".join(str(v) for v in attention_mask),
                    ";".join(str(v) for v in token_type_ids),
                    result.reward,
                ]
            )


def validate(
    dataset_path: Path,
    onnx_model_path: Path | None,
    output_path: Path,
    tokens_csv_path: Path | None = None,
    model_name: str = MODEL_NAME,
) -> None:
    requests = load_requests(dataset_path)
    reference_engine = RewardEngine.create_default(
        EngineConfig(
            backend_name="hf_reference",
            model_name=model_name,
            tokenizer_name=model_name,
            device="cpu",
        )
    )
    reference_scores = [reference_engine.score(request) for request in requests]

    payload: dict[str, object] = {
        "dataset": str(dataset_path),
        "model_name": model_name,
        "reference_backend": "hf_reference",
        "num_examples": len(requests),
        "reference_scores": [result.reward for result in reference_scores],
    }

    if onnx_model_path is not None:
        onnx_engine = RewardEngine.create_default(
            EngineConfig(
                backend_name="onnx_runtime",
                model_name=model_name,
                tokenizer_name=model_name,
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

    if tokens_csv_path is not None:
        emit_tokens_csv(dataset_path, reference_scores, tokens_csv_path, model_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("python/benchmark_harness/sample_dataset.csv"))
    parser.add_argument("--onnx-model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("experiments/processed/deberta_v3_validation.json"))
    parser.add_argument("--tokens-csv", type=Path, default=None, help="Also dump real tokenized inputs + reference reward for cross-language parity checks (e.g. the C++ engine)")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    args = parser.parse_args()
    validate(args.dataset, args.onnx_model, args.output, args.tokens_csv, args.model_name)
