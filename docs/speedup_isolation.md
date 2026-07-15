# What actually explains the C++ engine's speedup?

`docs/ablations_experiment.md` ruled out two of the three named ablation levers
(zero-copy buffers, preallocation) and found native tokenization real but small
(~300μs saved per request). None of that explained the 1.7-1.8x CPU gap and larger GPU
gap between the C++ engine and `hf_reference`/`torch_compile`/`fastapi`. This closes
that gap with a direct experiment rather than an inference.

## The experiment

The codebase already had an unused Python ONNX Runtime backend
(`OnnxRuntimeRewardBackend` in `python/rlhfast/engine.py`) -- the same ONNX Runtime
library and the same exported `model.onnx` graph the C++ engine uses, called from
Python instead of C++. Wiring it into a benchmark config
(`configs/benchmarks/encoder_deberta_v3_reference_onnx_python.yaml`) isolates the
variable that actually matters: is the C++ engine fast because it's **not Python**, or
because it's **ONNX Runtime instead of PyTorch eager mode**?

```bash
python scripts/run/run_benchmarks.py --config configs/benchmarks/encoder_deberta_v3_reference_onnx_python.yaml --skip-baselines
```

## Result

CPU, 60 real rows, 3 independent runs:

| system | p50 (ms) |
|---|---|
| C++ engine (ONNX Runtime, C++) | 335.85 (95% CI [297.68, 374.02], n=5, `docs/statistical_rigor.md`) |
| **Python ONNX Runtime (same model, same library, Python)** | **341.9, 356.2, 349.1** (mean ~349) |
| hf_reference (PyTorch eager, Python) | 602.36 (95% CI [551.28, 653.43], n=3) |
| torch_compile (Python) | 628.83 |
| fastapi (Python, wraps hf_reference over HTTP) | 581.61 |

Python ONNX Runtime's numbers sit squarely inside the C++ engine's own confidence
interval -- calling the identical ONNX Runtime session from Python costs the same as
calling it from C++, within noise. Meanwhile every PyTorch-eager-mode system
(`hf_reference`, `torch_compile`'s steady state notwithstanding, `fastapi`) is
1.7-1.9x slower on CPU.

## Conclusion

**The C++ engine's CPU advantage over `hf_reference`/`fastapi` is not a "C++ vs
Python" effect.** It's an "ONNX Runtime graph execution vs PyTorch eager-mode
execution" effect -- PyTorch's per-op Python dispatch overhead and general-purpose
autograd-capable execution model cost real time that a pre-optimized, inference-only
ONNX Runtime graph doesn't pay, regardless of which language calls into it. The C++
implementation's own contribution is smaller and narrower than that: real but modest
native-tokenization savings (`docs/ablations_experiment.md`, ~300μs/request) and no
measurable contribution from zero-copy/preallocation buffer management.

This reframes the paper's core claim more precisely: the win is choosing ONNX Runtime
(or any comparable inference-only graph runtime) over PyTorch eager mode for serving
an already-trained reward model, not "rewrite it in C++." The C++ engine is one
faithful instance of that choice (and adds the tokenizer win on top), but a Python
service built directly on ONNX Runtime -- no C++ required -- gets most of the same
benefit, per this data. Whether that's a stronger or weaker story for the paper is a
framing choice, not an accuracy problem: the honest version is more precise than "C++
is fast," and arguably more interesting, since it identifies the runtime as the lever,
not the language.
