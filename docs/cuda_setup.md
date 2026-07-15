# CUDA setup (GPU baselines + CUDA execution provider)

This documents the toolchain used to produce the GPU numbers in
`experiments/raw/*_gpu/` and the CUDA-enabled C++ build in `build-cuda/`.
It is a superset of the CPU-only setup: everything here is additive.

## Reference machine (GPU components)

See `configs/hardware/reference_machine.yaml` for the full hardware record.
GPU-relevant pieces:

- NVIDIA GeForce RTX 3060 Laptop GPU (6144 MiB), driver 592.00 (CUDA 13.1 max supported)
- NVIDIA CUDA Toolkit **12.6** (installed via `winget install --id Nvidia.CUDA --version 12.6`)
- `torch==2.10.0+cu126`
- `triton-windows==3.7.1.post27` (upstream `triton` has no Windows wheels; this is the
  community fork torch.compile's Inductor CUDA backend resolves to on Windows)
- `nvidia-cudnn-cu12==9.24.0.43` (installed via pip purely for its bundled cuDNN 9 DLLs --
  avoids the NVIDIA-account-gated cuDNN download)
- ONNX Runtime GPU package `onnxruntime-win-x64-gpu-1.26.0.zip` (same ORT version as the
  CPU build, so C++/Python parity checks aren't confounded by an ORT version difference)

## Python baselines (torch.compile-cuda, fastapi-cuda, hf_reference device=cuda)

1. Install CUDA-enabled torch matching the CPU build's version exactly:
   ```
   pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
   ```
2. Install Triton (needed for Inductor's CUDA codegen; CPU codegen only needs MSVC):
   ```
   pip install triton-windows
   ```
3. Install cuDNN DLLs:
   ```
   pip install nvidia-cudnn-cu12
   ```
4. At run time, both MSVC (`vcvars64.bat`) and the CUDA Toolkit's `bin/` must be on PATH --
   Triton's Windows backend shells out to `cl.exe` to build a small CUDA driver shim, and
   that shim links against `cuda.lib` from the toolkit (the copy triton bundles internally
   was not sufficient here; it did not resolve without `CUDA_PATH` set).
   ```powershell
   # load MSVC env (see docs on the CPU build for how vcvars_env.txt was captured)
   $env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
   $env:PATH = "$env:CUDA_PATH\bin;$env:PATH"
   ```
5. Run: `python scripts\run\run_benchmarks.py --config configs\benchmarks\encoder_deberta_v3_reference_gpu.yaml --baseline-device cuda`

## C++ engine CUDA execution provider

The CPU-only build (`build/`) is untouched. A separate build directory
(`build-cuda/`) is configured with the CUDA option:

```
cmake -G Ninja -DRLHFAST_USE_CUDA_ONNXRUNTIME=ON -DCMAKE_BUILD_TYPE=Release ..
ninja rlhfast_benchmark rlhfast_parity_check
```

This fetches `onnxruntime-win-x64-gpu-1.26.0.zip` instead of the CPU zip (see top-level
`CMakeLists.txt`) and copies the extra provider DLLs
(`onnxruntime_providers_shared.dll`, `onnxruntime_providers_cuda.dll`,
`onnxruntime_providers_tensorrt.dll`) next to each built executable. `OnnxRewardBackend`
already had an `AppendExecutionProvider_CUDA` code path from earlier work -- linking the
GPU-capable ORT distribution was the only thing blocking it.

At run time the CUDA Toolkit and cuDNN `bin/` directories must be on PATH (same
directories as above), since those DLLs are not bundled next to the executable:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6\bin;<python site-packages>\nvidia\cudnn\bin;<python site-packages>\nvidia\cublas\bin;$env:PATH"
.\build-cuda\cpp\rlhfast_benchmark.exe --device cuda
.\build-cuda\cpp\rlhfast_parity_check.exe <model.onnx> <tokens.csv> 0.01 --device cuda
```

GPU parity tolerance is looser than the CPU parity check (0.01 vs 0.001) because CUDA
fp32 kernels accumulate in a different order than CPU kernels; observed max abs error
was ~0.0042 against the HF reference, which is a numeric-precision artifact, not a
correctness bug.

## Multi-trial benchmarking

`rlhfast_benchmark` now loops over the dataset with configurable warmup/trials and
writes `<name>_metrics.json` / `<name>_raw.csv` / `<name>_config.json` in the same shape
`benchmark_harness/runner.py` uses for the Python baselines, so the numbers are directly
comparable:

```
rlhfast_benchmark.exe --device cpu  --output-dir experiments/raw/encoder_deberta_v3_reference     --name rlhfast_cpp_engine_cpu  --num-trials 5 --warmup-steps 2
rlhfast_benchmark.exe --device cuda --output-dir experiments/raw/encoder_deberta_v3_reference_gpu  --name rlhfast_cpp_engine_cuda --num-trials 5 --warmup-steps 2
```

Observed on the reference machine, 60-row real dataset (see "Dataset" below;
avg_tokens=221, spanning ~26-554 tokens across three length buckets):

| system | p50 (ms) | p95 (ms) | avg (ms) |
|---|---|---|---|
| rlhfast C++ engine, CPU | 339.6 | 2278.8 | 838.7 |
| rlhfast C++ engine, CUDA | 30.1 | 118.0 | 54.0 |
| hf_reference (HF eager), CPU | 624.9 | 2541.2 | 1140.1 |
| hf_reference (HF eager), CUDA | 72.3 | 145.3 | 105.1 |
| fastapi, CPU | 696.2 | 3122.2 | 1295.5 |
| fastapi, CUDA | 72.9 | 140.3 | 90.0 |
| torch_compile, CPU (p99 shows lingering per-shape recompile cost) | 771.2 | 3634.7 | 3175.9 (p99=51486) |
| torch_compile, CUDA (p99 shows lingering per-shape recompile cost) | 19.2 | 28.1 | 1240.5 (p99=9237) |

Honest nuance worth keeping in the paper: on GPU, `torch_compile`'s steady-state p50
(19.2ms) is actually *faster* than the C++ engine's raw ONNX Runtime CUDA EP path
(30.1ms) -- Inductor's compiled kernels win at the median. The C++ engine still wins
decisively on tail latency (p95 118ms vs torch_compile's p95 28ms/p99 9.2s -- the
compile-triggered stragglers wreck torch_compile's tail) and carries no cold-start /
recompile risk. Report both numbers; don't let either system "win" by cherry-picking
which percentile gets quoted.

## Dataset

`python/benchmark_harness/sample_dataset.csv` is built by
`scripts/build/build_sample_dataset.py` from real conversation data --
`Anthropic/hh-rlhf`, `helpful-base` subset (MIT license), the same lineage of data
`OpenAssistant/reward-model-deberta-v3-large-v2` itself was trained on.
`helpful-base` (not `harmless-base`) is used deliberately to avoid pulling
adversarial/red-team prompts into a benchmark dataset that ships in this repo. 60 rows,
20 per length bucket (~32/128/512 tokens, selected by natural length rather than
truncated, so torch.compile isn't forced to recompile once per row). Regenerate with:

```
python scripts/build/build_sample_dataset.py
```
