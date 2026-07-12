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
- the C++ ONNX backend now models the real artifact boundary but still needs actual ONNX Runtime linking.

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

The remaining engineering step is to replace the placeholder C++ ONNX scoring path with real ONNX Runtime session execution.
