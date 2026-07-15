# Backup model generalization check: OpenAssistant/reward-model-electra-large-discriminator

`experiments/SCOPE.md` named this model as a Phase 3 generalization check: do the
paper's findings hold for a second reward model, not just DeBERTa-v3-large? This
covers what was checked, what generalizes cleanly, and one real numerical issue that's
still open.

## Scope: Python-only, not the C++ engine

Checked the tokenizer architecture first, since the C++ engine's native tokenizer
(`cpp/tokenization/sentencepiece_tokenizer.cpp`) wraps Google's SentencePiece library
specifically:

```
ElectraTokenizerFast (WordPiece/BERT-style vocab.txt, not SentencePiece)
```

Confirmed by the export script itself: it copies `tokenizer.vocab_file` for the C++
engine's native tokenizer, and that attribute doesn't exist on `ElectraTokenizerFast`
(`export_openassistant_deberta_v3.py` was updated to skip this step gracefully instead
of crashing, rather than assuming every model has a SentencePiece vocab). Building a
native C++ WordPiece tokenizer is a separate, comparably-sized undertaking to the
original SentencePiece implementation (Phase 1) -- out of scope for a secondary
generalization check. This check covers `hf_reference`, `onnx_runtime` (Python), and
`torch_compile` only.

## Export

```bash
python models/export_scripts/export_openassistant_deberta_v3.py \
    --model-id OpenAssistant/reward-model-electra-large-discriminator \
    --output-dir models/artifacts/openassistant_electra_large_discriminator \
    --allow-network
```

Produces `model.onnx` (dynamic batch axis, same as DeBERTa) and `export_metadata.json`
with `spm_path: null` (no SentencePiece vocab for this tokenizer type).

## Open issue: real (not noise-level) parity gap

Running the same parity check used for DeBERTa
(`models/validation/validate_deberta_v3_parity.py --model-name
OpenAssistant/reward-model-electra-large-discriminator ...`) gave:

```
max_abs_error: 0.0989
mean_abs_error: 0.0119
```

Three orders of magnitude larger than DeBERTa's 5.7e-6. Investigated before accepting
this:

1. **Ruled out the benchmark harness**: fed PyTorch and the ONNX session the exact
   same tokenized tensor directly (not two independent tokenizer calls) -- still saw a
   real discrepancy (2.2260 vs 2.2225 logits, diff 0.0034 on that one example). This is
   an export/numerical issue, not a harness bug.
2. **Ruled out the most common cause**: checked `hidden_act`/`summary_activation` in
   the model config -- both `"gelu"` (exact erf-based), not an approximation like
   `"gelu_new"`, which is the usual source of small-but-real PyTorch-vs-ONNX GELU
   mismatches.
3. **Not further root-caused** within this check's scope. Remaining candidates (not
   investigated): accumulated fp32 divergence across 24 transformer layers, or a
   TorchScript-tracer quirk specific to `ElectraForSequenceClassification`'s
   classification head (`summary_type: "first"` pooling + projection).

**Practical impact**: this does not block the latency/throughput generalization check
below (ONNX Runtime does the same real computation regardless of this precision gap).
It does mean Electra's ONNX-exported reward *values* should not be trusted for
anything precision-sensitive (e.g. actually driving an RLHF training loop) until this
is root-caused -- flagged here rather than silently exported and reused.

## Latency generalization: the core finding holds, more dramatically

CPU, 60 real rows, single runs:

| system | DeBERTa-v3-large p50 (ms) | Electra-large p50 (ms) |
|---|---|---|
| hf_reference (PyTorch eager) | 602.4 (5-run CI mean) | 1350.98 |
| onnx_runtime (Python) | ~349 (3-run mean, `docs/speedup_isolation.md`) | 290.28 |
| torch_compile | 628.8 (3-run CI mean) | 334.14 |

Ratio (hf_reference / onnx_runtime): **~1.7x for DeBERTa, ~4.7x for Electra** -- the
"ONNX Runtime beats PyTorch eager mode" finding (`docs/speedup_isolation.md`) not only
generalizes to a second model architecture, the effect is *larger* here. `torch_compile`
also shows a large win over eager mode for this model (1351ms -> 334ms).

## What's still open

- WordPiece C++ tokenizer (would unlock the C++ engine + full ablation/batching suite
  for this model) -- separate, comparably-sized project to Phase 1's SentencePiece work.
- Root-causing the 0.0034-0.099 PyTorch-vs-ONNX parity gap.
- Batching/ablation experiments weren't rerun for this model -- the latency
  generalization check above only covers the single-request baseline comparison.
