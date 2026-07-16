"""Python counterpart to the C++ engine's batching sweep, same
--batch-size/--bucket-batches flags, so the baselines are comparable.
"""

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
from rlhfast.config import BenchmarkConfig, EngineConfig, WorkloadConfig
from rlhfast.engine import RewardEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=["hf_reference", "onnx_runtime", "torch_compile", "fastapi"], required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dataset", type=Path, default=ROOT / "python/benchmark_harness/sample_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/raw/batching_python_cpu")
    parser.add_argument("--onnx-model-path", type=Path, default=ROOT / "models/artifacts/openassistant_deberta_v3_large_v2/model.onnx")
    parser.add_argument("--model-name", type=str, default="OpenAssistant/reward-model-deberta-v3-large-v2")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--bucket-batches", action="store_true")
    parser.add_argument("--num-trials", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=1)
    args = parser.parse_args()

    workload = WorkloadConfig(dataset_path=args.dataset, num_trials=args.num_trials, warmup_steps=args.warmup_steps)
    config = BenchmarkConfig(
        name="batching_python",
        engine=EngineConfig(backend_name=args.system, device=args.device),
        workload=workload,
        output_dir=args.output_dir,
    )
    runner = BenchmarkRunner(config)

    name = args.system
    if args.batch_size > 1:
        name += f"_batch{args.batch_size}"
        name += "_bucketed" if args.bucket_batches else "_naive"

    if args.system == "torch_compile":
        system = TorchCompileBaseline(model_name=args.model_name, device=args.device)
    elif args.system == "fastapi":
        system = FastAPIBaseline(model_name=args.model_name, device=args.device)
    elif args.system in ("hf_reference", "onnx_runtime"):
        engine_config = EngineConfig(
            backend_name=args.system,
            model_name=args.model_name,
            tokenizer_name=args.model_name,
            device=args.device,
            onnx_model_path=args.onnx_model_path if args.system == "onnx_runtime" else None,
        )
        system = RewardEngine.create_default(engine_config)
    else:
        raise ValueError(f"unknown system {args.system}")

    metrics = runner.run_system_batched(name, system, args.batch_size, args.bucket_batches)
    print(f"{name} batch_size={args.batch_size} {metrics}")


if __name__ == "__main__":
    main()
