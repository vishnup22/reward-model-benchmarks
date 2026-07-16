# Backup model generalization check: OpenAssistant/reward-model-electra-large-discriminator

`experiments/SCOPE.md` named this model as a Phase 3 generalization check: do the
study's findings hold for a second reward model, not only DeBERTa-v3-large? This
document describes what was checked, what generalizes cleanly, and one numerical
issue that was identified and resolved.

## Initial scope: Python-only, not the C++ engine

The tokenizer architecture was checked first, since the C++ engine's native
tokenizer (`cpp/tokenization/sentencepiece_tokenizer.cpp`) wraps Google's
SentencePiece library specifically:

```
ElectraTokenizerFast (WordPiece/BERT-style vocab.txt, not SentencePiece)
```

This was confirmed by the export script itself: it copies `tokenizer.vocab_file` for
the C++ engine's native tokenizer, and that attribute does not exist on
`ElectraTokenizerFast` (`export_openassistant_deberta_v3.py` was updated to skip this
step gracefully rather than assuming every model has a SentencePiece vocabulary).
Building a native C++ WordPiece tokenizer was, at the time, a separate undertaking of
comparable scope to the original SentencePiece implementation (Phase 1) and was
initially considered out of scope for a secondary generalization check. This check
accordingly covered `hf_reference`, `onnx_runtime` (Python), and `torch_compile`
only, before the WordPiece tokenizer was later implemented (see "Update" below).

## Export

```bash
python models/export_scripts/export_openassistant_deberta_v3.py \
    --model-id OpenAssistant/reward-model-electra-large-discriminator \
    --output-dir models/artifacts/openassistant_electra_large_discriminator \
    --allow-network
```

This produces `model.onnx` (dynamic batch axis, matching DeBERTa) and
`export_metadata.json` with `spm_path: null`, since this tokenizer type has no
SentencePiece vocabulary.

## Resolved: the parity gap was a missing `token_type_ids` export input, not numerical noise

Running the same parity check used for DeBERTa
(`models/validation/validate_deberta_v3_parity.py --model-name
OpenAssistant/reward-model-electra-large-discriminator ...`) originally produced:

```
max_abs_error: 0.0989
mean_abs_error: 0.0119
```

three orders of magnitude larger than DeBERTa's 5.7e-6. This was root-caused rather
than accepted as unexplained noise:

1. **The benchmark harness was ruled out**: PyTorch and the ONNX session were given
   the identical tokenized tensor directly, rather than two independent tokenizer
   calls, and a real discrepancy remained (2.2260 versus 2.2225 logits, a difference
   of 0.0034 on that example). This indicated an export/numerical issue rather than a
   harness bug.
2. **The most common cause was ruled out**: `hidden_act`/`summary_activation` in the
   model configuration were both `"gelu"` (exact, erf-based), not an approximation
   such as `"gelu_new"`, which is the usual source of small-but-real
   PyTorch-versus-ONNX GELU mismatches.
3. **The root cause was found by bisecting layer-by-layer**: every
   `LayerNormalization` node's output was dumped from the ONNX graph (via
   `onnx.helper.make_tensor_value_info` and re-running the session) and compared
   against PyTorch's `output_hidden_states`, beginning at the embedding layer. The
   *embedding* output already diverged by 0.033 absolute, before any transformer
   layer had executed, ruling out fp32 accumulation drift entirely. The divergence
   was isolated to token positions in the *second* segment (the response text), which
   was the identifying clue: `export_openassistant_deberta_v3.py`'s
   `RewardWrapper.forward()` accepted only `(input_ids, attention_mask)`, so the
   traced ONNX graph always used the model's default all-zero `token_type_ids`.
   DeBERTa-v3 has `type_vocab_size=0`, so this is silently a no-op there, but Electra
   is a standard BERT-style model with `type_vocab_size=2` and real segment
   embeddings, so every response-side token received the incorrect segment embedding
   (segment 0 instead of 1).
4. **Fix**: `RewardWrapper.forward()` now takes `token_type_ids` as a required third
   input, and the export always supplies the tokenizer's real `token_type_ids`
   (falling back to all-zero only if the tokenizer does not produce them at all).
   Re-exporting both models and re-running the parity check gives:

   | model | max_abs_error (before) | max_abs_error (after) |
   |---|---|---|
   | DeBERTa-v3 (unaffected, `type_vocab_size=0`) | 5.7e-6 | 1.1e-5 |
   | Electra-large | 0.0989 | 2.9e-5 |

   Electra's error is now within the same noise-floor range as DeBERTa's, confirming
   this was the complete explanation for the gap rather than a partial one. The C++
   engine's `OnnxRewardBackend`, `SentencePieceTokenizer`, and
   `TokenizedInput`/`BatchedTokenizedInput` were updated to construct and supply real
   `token_type_ids` as well (0 for `[CLS]`+prompt+`[SEP]`, 1 for response+`[SEP]`,
   matching the `DebertaV2Tokenizer`/`BertTokenizer` convention), so this fix applies
   uniformly to the native C++ path as well as both Python paths.

**Practical impact**: Electra's ONNX-exported reward values were previously
unreliable for precision-sensitive use; they are now parity-validated to the same
standard as DeBERTa's. The latency/throughput generalization numbers below are
unaffected either way, since ONNX Runtime performs the same amount of real compute
regardless of which segment IDs it is given.

## Latency generalization: the core finding holds, more dramatically

CPU, 60 real rows, single runs:

| system | DeBERTa-v3-large p50 (ms) | Electra-large p50 (ms) |
|---|---|---|
| hf_reference (PyTorch eager) | 602.4 (5-run CI mean) | 1350.98 |
| onnx_runtime (Python) | ~349 (3-run mean, `docs/speedup_isolation.md`) | 290.28 |
| torch_compile | 628.8 (3-run CI mean) | 334.14 |

Ratio (hf_reference / onnx_runtime): **approximately 1.7x for DeBERTa, 4.7x for
Electra**. The "ONNX Runtime outperforms PyTorch eager mode" finding
(`docs/speedup_isolation.md`) not only generalizes to a second model architecture,
the effect is larger here. `torch_compile` also shows a substantial improvement over
eager mode for this model (1351 ms to 334 ms).

## Update: the C++ engine now supports this model too

A native C++ WordPiece tokenizer was added (`docs/wordpiece_tokenizer.md`), so this
model is no longer Python-only: `./build/cpp/rlhfast_benchmark.exe --model electra`
runs the complete C++ engine end-to-end, validated to 2.89e-5 max absolute error
against the HF reference, within the same noise floor as every other parity check in
this repository. Batching and ablation sweeps have since been rerun on this path as
well, with the same conclusions as DeBERTa in both cases (see the "Rerun on Electra's
C++ path" sections of `docs/batching_experiment.md` and
`docs/ablations_experiment.md`).

## Future work

- Batching and ablation sweeps at 150-row dataset scale remain DeBERTa-only; Electra
  has been swept only at the primary 60-row scale.
- Concurrent-load and multi-instance benchmarking (`docs/concurrency_experiment.md`)
  have been run for Electra as well as DeBERTa, but only as single-run measurements,
  not the 3-5 independent launches with confidence intervals used for the primary
  latency comparison.
