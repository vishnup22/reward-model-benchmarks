# Reproducing RLHFast's benchmark results from a fresh clone

This document provides a single walkthrough from an empty machine to every number
referenced elsewhere in `docs/` and `experiments/`. Steps are ordered so that each
step's output feeds the next. GPU-only steps (marked) may be skipped if only the
CPU-only results are needed.

Reference machine on which this was built and measured:
`configs/hardware/reference_machine.yaml` (AMD Ryzen 7 5800H, RTX 3060 Laptop 6GB,
Windows 11). Different hardware will produce different absolute numbers but should
reproduce the same qualitative findings (the C++ engine outperforms the Python
baselines, naive batching reduces throughput, native tokenization is a real but
secondary contributor, and so on); see `docs/statistical_rigor.md`'s multi-seed check
for evidence that the findings are not dataset-sample-specific either.

## 1. Toolchain prerequisites

**Always required:**
- Python >=3.10 (this repository was built and tested on Python 3.14)
- CMake >=3.20, Ninja, a C++17 MinGW-w64 GCC (this repository used Strawberry Perl's
  bundled toolchain; MSYS2 or winlibs are also suitable)

**GPU-only, additionally required** (see `docs/cuda_setup.md` for the rationale
behind each requirement and the failure modes that result from its absence):
- MSVC Build Tools ("Desktop development with C++" workload), needed even for the
  CUDA path, since Triton's Windows backend shells out to `cl.exe`
- NVIDIA CUDA Toolkit 12.6 (`winget install --id Nvidia.CUDA --version 12.6`, or the
  platform equivalent), providing `nvcc`, `cuda.lib`, and the runtime DLLs required
  by both `onnxruntime`'s CUDA execution provider and Triton

## 2. Python environment

```bash
pip install -e .            # CPU-only
pip install -e ".[gpu]"     # adds triton-windows + nvidia-cudnn-cu12
# GPU only, installed separately (not a normal extra -- a different wheel index):
pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```

Verify with: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## 3. Export the ONNX model

```bash
python models/export_scripts/export_openassistant_deberta_v3.py \
    --output-dir models/artifacts/openassistant_deberta_v3_large_v2
```

This produces `model.onnx` (with a dynamic batch axis already declared; see the
export script), `spm.model` (for the native C++ tokenizer), and
`export_metadata.json` (special token IDs, model/opset provenance).

## 4. Build the C++ engine

CPU-only:
```bash
cmake -S . -B build -G Ninja
cmake --build build
```

GPU-enabled (a separate build directory; `build/` remains CPU-only so the base build
never requires CUDA to be installed):
```bash
cmake -S . -B build-cuda -G Ninja -DRLHFAST_USE_CUDA_ONNXRUNTIME=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda
```

Both configurations fetch ONNX Runtime and sentencepiece via `FetchContent` on first
configure (the GPU variant fetches an approximately 300MB GPU-capable ORT package
rather than the approximately 75MB CPU package).

GPU runtime note: `onnxruntime`'s CUDA execution provider and the CUDA Toolkit/cuDNN
DLLs must be on PATH when *running* a `--device cuda` binary (they are required to
run, not to build):
```powershell
$env:CUDA_PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.6"
$env:PATH = "$env:CUDA_PATH\bin;<python site-packages>\nvidia\cudnn\bin;<python site-packages>\nvidia\cublas\bin;$env:PATH"
```

## 5. Verify correctness before trusting any speed number

```bash
python models/validation/validate_deberta_v3_parity.py \
    --onnx-model models/artifacts/openassistant_deberta_v3_large_v2/model.onnx \
    --tokens-csv experiments/processed/deberta_v3_tokens.csv

build/cpp/rlhfast_parity_check.exe \
    models/artifacts/openassistant_deberta_v3_large_v2/model.onnx \
    experiments/processed/deberta_v3_tokens.csv 1e-3 --device cpu

# GPU (looser tolerance -- fp32 CUDA kernels round differently, not a bug):
build-cuda/cpp/rlhfast_parity_check.exe \
    models/artifacts/openassistant_deberta_v3_large_v2/model.onnx \
    experiments/processed/deberta_v3_tokens.csv 0.01 --device cuda
```

Expect a maximum absolute error of approximately 5.7e-6 (CPU) and 0.004 (GPU) versus
the HF reference. A substantially larger error indicates a regression; benchmarking
should not proceed until this is resolved.

## 6. Generate the benchmark dataset

```bash
python scripts/build/build_sample_dataset.py
```

This draws 60 real rows from `Anthropic/hh-rlhf` (`helpful-base` subset), bucketed by
natural token length (approximately 32/128/512), into
`python/benchmark_harness/sample_dataset.csv`. See `docs/statistical_rigor.md` for
regenerating with a different `--seed` to spot-check the findings against a
different sample.

## 7. Run the main benchmark suite

```bash
# CPU: C++ engine + hf_reference/torch_compile/fastapi baselines
build/cpp/rlhfast_benchmark.exe --device cpu
python scripts/run/run_benchmarks.py --config configs/benchmarks/encoder_deberta_v3_reference.yaml --baseline-device cpu

# GPU (needs CUDA_PATH/PATH set as in step 4, and a build-cuda/ build)
build-cuda/cpp/rlhfast_benchmark.exe --device cuda --output-dir experiments/raw/encoder_deberta_v3_reference_gpu
python scripts/run/run_benchmarks.py --config configs/benchmarks/encoder_deberta_v3_reference_gpu.yaml --baseline-device cuda
```

Outputs are written to `experiments/raw/encoder_deberta_v3_reference{,_gpu}/` as
`<system>_metrics.json` / `<system>_raw.csv` / `<system>_config.json` triples, one
set per system, in a consistent shape across both languages.

## 8. Batching experiment (optional, docs/batching_experiment.md)

```bash
for bs in 1 2 4 8; do
  build-cuda/cpp/rlhfast_benchmark.exe --device cuda --output-dir experiments/raw/batching_gpu --name rlhfast_cpp_engine_cuda --num-trials 2 --warmup-steps 1 --batch-size $bs
  [ $bs -gt 1 ] && build-cuda/cpp/rlhfast_benchmark.exe --device cuda --output-dir experiments/raw/batching_gpu --name rlhfast_cpp_engine_cuda --num-trials 2 --warmup-steps 1 --batch-size $bs --bucket-batches
done
```
Substitute `--device cpu` for the CPU sweep. See `docs/batching_experiment.md` for
the complete naive-versus-bucketed, CPU-versus-GPU throughput table this produces.

## 9. Ablations (optional, docs/ablations_experiment.md)

```bash
build-cuda/cpp/rlhfast_benchmark.exe --device cpu --num-trials 1 --warmup-steps 0                  # baseline
build-cuda/cpp/rlhfast_benchmark.exe --device cpu --num-trials 1 --warmup-steps 0 --zero-copy
build-cuda/cpp/rlhfast_benchmark.exe --device cpu --num-trials 1 --warmup-steps 0 --preallocate
# then rerun the baseline 2-3 more times as a noise-floor control before trusting any difference

build-cuda/cpp/rlhfast_tokenizer_bench.exe
python scripts/profile/tokenizer_bench.py
```

## 10. Statistical rigor: confidence intervals (docs/statistical_rigor.md)

```bash
python scripts/run/repeated_trials.py --cpp-repeats 5 --python-cpu-repeats 3 --python-gpu-repeats 5
```

This reruns every system from step 7 as multiple independent process launches and
reports mean plus 95% confidence interval to
`experiments/tables/repeated_trials_summary.json`. It requires the same
CUDA_PATH/PATH environment as steps 4 and 7 for its GPU jobs, plus a captured MSVC
environment dump for `torch.compile` (see `docs/cuda_setup.md` for how
`vcvars_env.txt` was captured; both the CPU and CUDA `torch.compile` backends shell
out to `cl.exe`).

## Future work

- Figures and tables in `experiments/figures/`/`experiments/tables/` currently cover
  the primary DeBERTa/60-row results only. The newer findings (Electra's C++-path
  batching/ablation sweeps, the 150-row scale check, and multi-instance concurrency)
  have raw JSON/CSV output but no corresponding publication-format plots yet.
- Statistical-rigor reruns (step 10, 3-5 independent launches with confidence
  intervals) have not been extended to the newer findings above; those remain
  single-run measurements (see the "Future work" sections of
  `docs/batching_experiment.md`, `docs/ablations_experiment.md`, and
  `docs/concurrency_experiment.md`).
