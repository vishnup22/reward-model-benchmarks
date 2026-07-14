# RLHFast

RLHFast is a publication-oriented codebase for reward-model inference in RLHF loops. This repository now includes a real first-model path around `OpenAssistant/reward-model-deberta-v3-large-v2`:

- native C++ engine and ONNX artifact-aware backend interfaces,
- Python Hugging Face reference inference,
- ONNX export and parity validation scripts,
- benchmark and baseline harnesses,
- reproducible configs and scripts.

## Current scope

This codebase is intentionally staged:

- `hf_reference` is the first real inference path,
- `onnx_runtime` is supported in Python once `onnxruntime` is installed and an export exists,
- the C++ engine now runs real ONNX Runtime inference (`cpp/backends/onnx/onnx_reward_backend.cpp`) over a native SentencePiece tokenizer (`cpp/tokenization/sentencepiece_tokenizer.cpp`) built against the model's real vocabulary (`models/artifacts/.../spm.model`), cross-validated against the Hugging Face reference within numeric tolerance (see `cpp/tools/parity_check_main.cpp`).

## First real model

- Model: `OpenAssistant/reward-model-deberta-v3-large-v2`
- Backup: `OpenAssistant/reward-model-electra-large-discriminator`

## Quick start

### Export the frozen encoder reward model

```powershell
python models/export_scripts/export_openassistant_deberta_v3.py --output-dir models/artifacts/openassistant_deberta_v3_large_v2
```

### Run parity validation

```powershell
python models/validation/validate_deberta_v3_parity.py --onnx-model models/artifacts/openassistant_deberta_v3_large_v2/model.onnx
```

### Run the Hugging Face reference benchmark

```powershell
python scripts/run/run_benchmarks.py --config configs/benchmarks/encoder_deberta_v3_reference.yaml --skip-baselines
```

### Build native targets

```powershell
cmake -S . -B build
cmake --build build
```

This fetches ONNX Runtime and Google's sentencepiece library via CMake `FetchContent` on first configure. On Windows with multiple MinGW toolchains on `PATH` (e.g. Git for Windows' bundled `mingw64`), the build statically links `libstdc++`/`libgcc` (see `CMakeLists.txt`) to avoid loading a mismatched `libstdc++-6.dll` at runtime.

Cross-language parity check (C++ ONNX Runtime output vs. the Hugging Face reference, on identical real-tokenizer inputs):

```powershell
python models/validation/validate_deberta_v3_parity.py --onnx-model models/artifacts/openassistant_deberta_v3_large_v2/model.onnx --tokens-csv experiments/processed/deberta_v3_tokens.csv
build/cpp/rlhfast_parity_check.exe models/artifacts/openassistant_deberta_v3_large_v2/model.onnx experiments/processed/deberta_v3_tokens.csv 1e-3
```

See `experiments/SCOPE.md` for what this benchmark measures. Remaining work: a realistic workload and statistically rigorous methodology, ablations over the C++ engine's optimization flags, a fully reproducible pipeline, and the resulting analysis/writeup.
