# What actually explains the C++ engine's speedup?

`docs/ablations_experiment.md` ruled out two of the three named ablation levers
(zero-copy buffers, preallocation) and found native tokenization to be a real but
small contributor (approximately 300μs saved per request). None of this explained
the 1.7-1.8x CPU gap, and the larger GPU gap, between the C++ engine and
`hf_reference`/`torch_compile`/`fastapi`. This document closes that gap with a direct
experiment rather than an inference.

## The experiment

The codebase already contained an unused Python ONNX Runtime backend
(`OnnxRuntimeRewardBackend` in `python/rlhfast/engine.py`): the same ONNX Runtime
library and the same exported `model.onnx` graph the C++ engine uses, called from
Python rather than C++. Wiring it into a benchmark configuration
(`configs/benchmarks/encoder_deberta_v3_reference_onnx_python.yaml`) isolates the
variable that actually matters: is the C++ engine fast because it is **not Python**,
or because it uses **ONNX Runtime instead of PyTorch eager mode**?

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

The Python ONNX Runtime numbers fall squarely within the C++ engine's own confidence
interval: calling the identical ONNX Runtime session from Python costs the same as
calling it from C++, within noise. By contrast, every PyTorch-eager-mode system
(`hf_reference`, `fastapi`, and `torch_compile` notwithstanding its steady-state
behavior) is 1.7-1.9x slower on CPU.

## Conclusion

**The C++ engine's CPU advantage over `hf_reference`/`fastapi` is not a C++-versus-
Python effect.** It is an ONNX-Runtime-graph-execution-versus-PyTorch-eager-mode-
execution effect: PyTorch's per-operation Python dispatch overhead and
general-purpose, autograd-capable execution model incur real cost that a
pre-optimized, inference-only ONNX Runtime graph does not, regardless of which
language calls into it. The C++ implementation's own contribution is smaller and
narrower than this: real but modest native-tokenization savings
(`docs/ablations_experiment.md`, approximately 300μs/request) and no measurable
contribution from zero-copy or preallocation buffer management.

This reframes the paper's core claim more precisely: the benefit derives from
choosing ONNX Runtime (or any comparable inference-only graph runtime) over PyTorch
eager mode for serving an already-trained reward model, not from rewriting the
serving path in C++. The C++ engine is one faithful instance of that choice (and
additionally captures the tokenizer benefit), but a Python service built directly on
ONNX Runtime, with no C++ required, obtains most of the same benefit according to
this data. Whether that constitutes a stronger or weaker narrative for the paper is a
framing choice rather than an accuracy question: the more precise account is also
arguably the more interesting one, since it identifies the runtime as the determining
factor rather than the language.
