"""Dumps HF's real WordPiece tokenization (input_ids/attention_mask/token_type_ids)
for every row of the dataset, so the C++ engine's WordPieceTokenizer port can be
checked token-for-token against the real tokenizer it's meant to reproduce -- not
just checked indirectly via final reward parity.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from transformers import AutoTokenizer

from benchmark_harness.dataset import load_requests

MODEL_NAME = "OpenAssistant/reward-model-electra-large-discriminator"


def dump(dataset_path: Path, output_path: Path, model_name: str = MODEL_NAME) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    requests = load_requests(dataset_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["input_ids", "attention_mask", "token_type_ids"])
        for request in requests:
            encoded = tokenizer(request.prompt, request.response, truncation=True)
            writer.writerow(
                [
                    ";".join(str(v) for v in encoded["input_ids"]),
                    ";".join(str(v) for v in encoded["attention_mask"]),
                    ";".join(str(v) for v in encoded["token_type_ids"]),
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("python/benchmark_harness/sample_dataset.csv"))
    parser.add_argument("--output", type=Path, default=Path("experiments/processed/electra_reference_tokens.csv"))
    parser.add_argument("--model-name", type=str, default=MODEL_NAME)
    args = parser.parse_args()
    dump(args.dataset, args.output, args.model_name)
