from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from baseline_wrappers import FastAPIBaseline, TorchCompileBaseline
from benchmark_harness.runner import BenchmarkRunner
from rlhfast.config import BenchmarkConfig


def parse_scalar(value: str):
    lowered = value.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    try:
        return int(value)
    except ValueError:
        return value


def load_simple_yaml(path: Path) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, _, raw_value = raw_line.strip().partition(":")
        value = raw_value.strip()

        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]

        if not value:
            current[key] = {}
            stack.append((indent, current[key]))
            continue

        if value.startswith("[") and value.endswith("]"):
            items = [parse_scalar(item.strip()) for item in value[1:-1].split(",") if item.strip()]
            current[key] = items
        else:
            current[key] = parse_scalar(value)
    return root


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument(
        "--baseline-device",
        default="cpu",
        help="Device the torch.compile/FastAPI baselines run on (e.g. cpu, cuda). "
        "Independent of the engine config's own device field.",
    )
    args = parser.parse_args()

    payload = load_simple_yaml(args.config)
    config = BenchmarkConfig.from_dict(payload)
    runner = BenchmarkRunner(config)

    print(config.engine.backend_name, runner.run_engine())
    if not args.skip_baselines:
        device_suffix = args.baseline_device
        print(
            f"torch_compile_{device_suffix}",
            runner.run_system(f"torch_compile_{device_suffix}", TorchCompileBaseline(device=args.baseline_device)),
        )

        fastapi_baseline = FastAPIBaseline(device=args.baseline_device)
        try:
            print(
                f"fastapi_{device_suffix}",
                runner.run_system(f"fastapi_{device_suffix}", fastapi_baseline),
            )
        finally:
            fastapi_baseline.shutdown()


if __name__ == "__main__":
    main()
