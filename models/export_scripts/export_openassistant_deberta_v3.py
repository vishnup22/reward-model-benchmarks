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

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor
    ) -> torch.Tensor:
        logits = self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).logits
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
    # token_type_ids marks prompt (0) vs response (1) tokens for the pair encoding.
    # Models with type_vocab_size=0 (e.g. DeBERTa-v3) ignore this input entirely, but
    # BERT-style models with real segment embeddings (e.g. Electra, type_vocab_size=2)
    # silently default every token to segment 0 if it isn't passed in -- corrupting the
    # embedding for every response token. Always exporting it keeps both model families
    # correct instead of relying on it being a no-op.
    if "token_type_ids" not in sample:
        sample["token_type_ids"] = torch.zeros_like(sample["input_ids"])

    wrapper = RewardWrapper(model)
    output_path = output_dir / "model.onnx"
    torch.onnx.export(
        wrapper,
        (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"]),
        output_path,
        input_names=["input_ids", "attention_mask", "token_type_ids"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "attention_mask": {0: "batch", 1: "seq"},
            "token_type_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
        },
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
    )

    # copy a vocab file for the C++ engine's native tokenizer: SentencePiece
    # models (DeBERTa) expose vocab_file directly; WordPiece models (Electra
    # etc.) don't, but tokenizer.save_pretrained() always writes a plain
    # vocab.txt for them regardless of fast/slow tokenizer class.
    spm_dest: Path | None = None
    wordpiece_vocab_dest: Path | None = None
    tokenizer_type = "wordpiece"
    if hasattr(tokenizer, "vocab_file") and tokenizer.vocab_file:
        spm_source = Path(tokenizer.vocab_file)
        spm_dest = output_dir / "spm.model"
        shutil.copyfile(spm_source, spm_dest)
        tokenizer_type = "sentencepiece"
    else:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp_dir:
            tokenizer.save_pretrained(tmp_dir)
            vocab_source = Path(tmp_dir) / "vocab.txt"
            if vocab_source.exists():
                wordpiece_vocab_dest = output_dir / "vocab.txt"
                shutil.copyfile(vocab_source, wordpiece_vocab_dest)

    metadata = {
        "model_id": model_id,
        "tokenizer_id": model_id,
        "onnx_path": str(output_path),
        "tokenizer_type": tokenizer_type,
        "spm_path": str(spm_dest) if spm_dest else None,
        "wordpiece_vocab_path": str(wordpiece_vocab_dest) if wordpiece_vocab_dest else None,
        "do_lower_case": bool(getattr(tokenizer, "do_lower_case", True)),
        "onnx_inputs": ["input_ids", "attention_mask", "token_type_ids"],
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
