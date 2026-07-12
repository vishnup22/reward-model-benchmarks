from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    results_dir = Path("experiments/raw/encoder_mvp")
    metrics = {}
    for path in results_dir.glob("*_metrics.json"):
        metrics[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
