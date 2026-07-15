from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "OpenAssistant/reward-model-deberta-v3-large-v2"


class RewardWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits


def export_encoder_reward_model(
    output_dir: Path,
    model_id: str = MODEL_ID,
    opset: int = 17,
    local_files_only: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, local_files_only=local_files_only)
    model.eval()

    sample = tokenizer(
        "Explain RLHF reward modeling.",
        "Reward models score candidate responses to guide policy optimization.",
        return_tensors="pt",
        truncation=True,
    )

    wrapper = RewardWrapper(model)
    output_path = output_dir / "model.onnx"
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"]),
        output_path,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    # copy the SentencePiece vocab for the C++ engine's native tokenizer.
    # WordPiece tokenizers (Electra etc.) don't have vocab_file, so those
    # models stay Python-only for now.
    spm_dest: Path | None = None
    if hasattr(tokenizer, "vocab_file") and tokenizer.vocab_file:
        spm_source = Path(tokenizer.vocab_file)
        spm_dest = output_dir / "spm.model"
        shutil.copyfile(spm_source, spm_dest)

    metadata = {
        "model_id": model_id,
        "tokenizer_id": model_id,
        "onnx_path": str(output_path),
        "spm_path": str(spm_dest) if spm_dest else None,
        "opset": opset,
        "local_files_only": local_files_only,
        "special_tokens": {
            "cls_id": tokenizer.cls_token_id,
            "sep_id": tokenizer.sep_token_id,
            "pad_id": tokenizer.pad_token_id,
            "unk_id": tokenizer.unk_token_id,
        },
    }
    (output_dir / "export_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("models/artifacts/openassistant_deberta_v3_large_v2"))
    parser.add_argument("--model-id", type=str, default=MODEL_ID)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--allow-network", action="store_true")
    args = parser.parse_args()
    export_encoder_reward_model(args.output_dir, args.model_id, args.opset, local_files_only=not args.allow_network)
