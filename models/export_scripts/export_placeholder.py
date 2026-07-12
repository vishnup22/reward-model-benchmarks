from __future__ import annotations

from pathlib import Path


def export_encoder_reward_model(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "README.txt").write_text(
        "Replace this placeholder with ONNX or TorchScript export logic for the chosen reward model.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    export_encoder_reward_model(Path("models/artifacts/encoder"))
