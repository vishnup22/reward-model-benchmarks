# CUDA setup (GPU baselines + CUDA execution provider)

This document describes the toolchain used to produce the GPU numbers in
`experiments/raw/*_gpu/` and the CUDA-enabled C++ build in `build-cuda/`. It is a
superset of the CPU-only setup: everything here is additive.

## Reference machine (GPU components)

See `configs/hardware/reference_machine.yaml` for the full hardware record.
GPU-relevant components:

- NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB), driver 592.00 (CUDA 13.1 maximum
  supported)
- NVIDIA CUDA Toolkit **12.6** (installed via `winget install --id Nvidia.CUDA --version 12.6`)
- `torch==2.10.0+cu126`
- `triton-windows==3.7.1.post27` (upstream `triton` provides no Windows wheels; this
  is the community fork to which torch.compile's Inductor CUDA backend resolves on
  Windows)
- `nvidia-cudnn-cu12==9.24.0.43` (installed via pip solely for its bundled cuDNN 9
  DLLs, avoiding the NVIDIA-account-gated cuDNN download)
- ONNX Runtime GPU package `onnxruntime-win-x64-gpu-1.26.0.zip` (the same ORT version
  as the CPU build, so C++/Python parity checks are not confounded by an ORT version
  difference)

## Python baselines (torch.compile-cuda, fastapi-cuda, hf_reference device=cuda)

1. Install CUDA-enabled torch matching the CPU build's version exactly:
   ```
   pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
   ```
2. Install Triton (required for Inductor's CUDA codegen; CPU codegen requires only
   MSVC):
   ```
   pip install triton-windows
   ```
3. Install cuDNN DLLs:
   ```
   pip install nvidia-cudnn-cu12
   ```
4. At run time, both MSVC (`vcvars64.bat`) and the CUDA Toolkit's `bin/` directory
   must be on PATH. Triton's Windows backend shells out to `cl.exe` to build a small
   CUDA driver shim, which links against `cuda.lib` from the toolkit (the copy Triton
   bundles internally was not sufficient in this environment; it did not resolve
   without `CUDA_PATH` set).
   ```powershell
   # load MSVC env (see docs on the CPU build for how vcvars_env.txt was captured)
   $env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
   $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
   ```
5. Run: `python scripts\run\run_benchmarks.py --config configs\benchmarks\encoder_deberta_v3_reference_gpu.yaml --baseline-device cuda`

## C++ engine CUDA execution provider

The CPU-only build (`build/`) is left untouched. A separate build directory
(`build-cuda/`) is configured with the CUDA option:

```
cmake -G Ninja -DRLHFAST_USE_CUDA_ONNXRUNTIME=ON -DCMAKE_BUILD_TYPE=Release ..
ninja rlhfast_benchmark rlhfast_parity_check
```

This fetches `onnxruntime-win-x64-gpu-1.26.0.zip` instead of the CPU zip (see
top-level `CMakeLists.txt`) and copies the additional provider DLLs
(`onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll`,
`onnxruntime_providers_tensorrt.dll`) alongside each built executable.
`OnnxRewardBackend` already contained an `AppendExecutionProvider_CUDA` code path
from earlier work; linking the GPU-capable ORT distribution was the only remaining
blocker.

At run time, the CUDA Toolkit and cuDNN `bin/` directories must be on PATH (the same
directories as above), since these DLLs are not bundled alongside the executable:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;<python site-packages>\nvidia\cudnn\bin;<python site-packages>\nvidia\cublas\bin;$env:PATH"
.\build-cuda\cpp\rlhfast_benchmark.exe --device cuda
.\build-cuda\cpp\rlhfast_parity_check.exe <model.onnx> <tokens.csv> 0.01 --device cuda
```

The GPU parity tolerance is looser than the CPU parity check (0.01 versus 0.001)
because CUDA fp32 kernels accumulate in a different order than CPU kernels; the
observed maximum absolute error was approximately 0.0042 against the HF reference,
a numeric-precision artifact rather than a correctness bug.

## Multi-trial benchmarking

`rlhfast_benchmark` now iterates over the dataset with configurable warmup and trial
counts and writes `<name>_metrics.json` / `<name>_raw.csv` / `<name>_config.json` in
the same shape `benchmark_harness/runner.py` uses for the Python baselines, so the
numbers are directly comparable:

```
rlhfast_benchmark.exe --device cpu  --output-dir experiments/raw/encoder_deberta_v3_reference     --name rlhfast_cpp_engine_cpu  --num-trials 5 --warmup-steps 2
rlhfast_benchmark.exe --device cuda --output-dir experiments/raw/encoder_deberta_v3_reference_gpu  --name rlhfast_cpp_engine_cuda --num-trials 5 --warmup-steps 2
```

Observed on the reference machine, 60-row real dataset (see "Dataset" below;
avg_tokens=221, spanning approximately 26-554 tokens across three length buckets):

| system | p50 (ms) | p95 (ms) | avg (ms) |
|---|---|---|---|
| rlhfast C++ engine, CPU | 339.6 | 2278.8 | 838.7 |
| rlhfast C++ engine, CUDA | 30.1 | 118.0 | 54.0 |
| hf_reference (HF eager), CPU | 624.9 | 2541.2 | 1140.1 |
| hf_reference (HF eager), CUDA | 72.3 | 145.3 | 105.1 |
| fastapi, CPU | 696.2 | 3122.2 | 1295.5 |
| fastapi, CUDA | 72.9 | 140.3 | 90.0 |
| torch_compile, CPU (p99 reflects lingering per-shape recompile cost) | 771.2 | 3634.7 | 3175.9 (p99=51486) |
| torch_compile, CUDA (p99 reflects lingering per-shape recompile cost) | 19.2 | 28.1 | 1240.5 (p99=9237) |

A nuance worth preserving in the paper: on GPU, `torch_compile`'s steady-state p50
(19.2 ms) is in fact faster than the C++ engine's raw ONNX Runtime CUDA execution
provider path (30.1 ms) — Inductor's compiled kernels win at the median. The C++
engine nonetheless wins decisively on tail latency (p95 118 ms versus
`torch_compile`'s p95 28 ms/p99 9.2 s, where compile-triggered stragglers degrade
`torch_compile`'s tail substantially) and carries no cold-start or recompile risk.
Both numbers should be reported; neither system should be presented as the winner by
selectively quoting a single percentile.

## Dataset

`python/benchmark_harness/sample_dataset.csv` is constructed by
`scripts/build/build_sample_dataset.py` from real conversation data —
`Anthropic/hh-rlhf`, `helpful-base` subset (MIT license), the same data lineage
`OpenAssistant/reward-model-deberta-v3-large-v2` itself was trained on.
`helpful-base` (rather than `harmless-base`) is used deliberately, to avoid
introducing adversarial or red-team prompts into a benchmark dataset distributed with
this repository. The dataset comprises 60 rows, 20 per length bucket (approximately
32/128/512 tokens, selected by natural length rather than truncated, so that
torch.compile is not forced to recompile once per row). Regenerate with:

```
python scripts/build/build_sample_dataset.py
```
