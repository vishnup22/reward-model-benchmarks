# Native C++ WordPiece tokenizer (unlocking Electra on the C++ engine)

`docs/backup_model_check.md` originally scoped Electra to the Python backends only,
since the C++ engine's native tokenizer (`SentencePieceTokenizer`) wraps Google's
SentencePiece library specifically, and Electra uses a BERT-style WordPiece
tokenizer (`vocab.txt` + greedy longest-match subword splitting), a different
algorithm entirely. This closes that gap: `cpp/tokenization/wordpiece_tokenizer.{h,cpp}`
implements WordPiece natively, so the C++ engine now runs Electra directly instead of
being Python-only.

## What was built

- `BasicTokenizer`-equivalent: cleans control characters, splits on whitespace,
  lowercases + strips accents (`do_lower_case=True`, matching Electra's tokenizer
  config), and splits punctuation into standalone tokens.
- Greedy longest-match-first WordPiece splitting against `vocab.txt` (one token per
  line, line number = id), with `##`-prefixed continuation pieces and `[UNK]`
  fallback -- the standard BERT/Electra algorithm.
- Same pair-encoding convention as `SentencePieceTokenizer`: `[CLS] prompt [SEP]
  response [SEP]`, with real `token_type_ids` (0 for the first segment including its
  `[SEP]`, 1 for the second).
- `models/export_scripts/export_openassistant_deberta_v3.py` now exports a real
  `vocab.txt` for WordPiece tokenizers too, via `tokenizer.save_pretrained()` (fast
  tokenizers like `ElectraTokenizerFast` don't expose a `vocab_file` attribute
  directly, but `save_pretrained` always writes a plain `vocab.txt` regardless).
- `cpp/benchmarks/benchmark_main.cpp` gained a `--model deberta|electra` flag so the
  same benchmark binary can run either model's full C++ pipeline.

## Documented scope limitations

Rather than claim full Unicode fidelity: accent-stripping only covers a hand-rolled
table of common precomposed Latin-1 Supplement / Latin Extended-A characters (e.g.
`é`→`e`, `ñ`→`n`), not full NFD decomposition; there's no CJK-character spacing step.
This dataset is English text (Anthropic/hh-rlhf), which the validation below confirms
this scope covers correctly. Text with Chinese/Japanese/Korean characters or rarer
accented scripts may tokenize differently than HF's tokenizer.

## Validation: found and fixed a real truncation bug, not just subword-splitting bugs

**Token-for-token check** (`cpp/tools/wordpiece_check_main.cpp` +
`models/validation/dump_wordpiece_reference_tokens.py`): tokenize every row of the
60-row dataset with both the C++ `WordPieceTokenizer` and HF's real
`ElectraTokenizerFast`, and diff the exact `input_ids`/`attention_mask`/`token_type_ids`
arrays.

First run: **12/60 rows mismatched**. Diagnosed by finding the first differing index
per row rather than assuming a subword-splitting bug: the C++ side was consistently
*longer* than HF's, and HF's output for long rows ended in a `[SEP]` (102) appearing
mid-array-length rather than at the true end -- the tell for truncation. Root cause:
Electra's tokenizer has `model_max_length=512` (DeBERTa's does not, which is why this
never came up in Phase 1), and HF's default pair-truncation strategy (`"longest_first"`)
repeatedly drops the last token of whichever of prompt/response is currently longer
until `len(prompt) + len(response) + 3 <= 512`. The C++ tokenizer had no truncation at
all. Implemented the same algorithm (`WordPieceTokenizerConfig::max_length`, default
512) and re-ran: **60/60 rows match exactly**, including every previously-failing
long-row case.

**End-to-end reward check**: ran the real C++ engine (native WordPiece tokenizer +
`OnnxRewardBackend`, no shortcuts) against the actual exported Electra ONNX model on
all 60 dataset rows, compared to the HF reference reward:

```
max_abs_error: 2.89e-05
mean_abs_error: 7.40e-06
```

Same noise floor as every other parity check in this repo (DeBERTa C++: 1.1e-5,
Electra Python ONNX Runtime: 2.9e-5) -- this is a fully validated, independent
confirmation that both halves (tokenizer correctness and ONNX Runtime numerics)
compose correctly, not just each half checked in isolation.

## Reproducing

```bash
# 1. export Electra with a vocab.txt for the C++ tokenizer
python models/export_scripts/export_openassistant_deberta_v3.py \
    --model-id OpenAssistant/reward-model-electra-large-discriminator \
    --output-dir models/artifacts/openassistant_electra_large_discriminator --allow-network

# 2. token-for-token check
python models/validation/dump_wordpiece_reference_tokens.py \
    --output experiments/processed/electra_reference_tokens.csv
./build/cpp/rlhfast_wordpiece_check.exe \
    python/benchmark_harness/sample_dataset.csv \
    experiments/processed/electra_reference_tokens.csv \
    models/artifacts/openassistant_electra_large_discriminator/vocab.txt

# 3. real C++ engine benchmark (latency/throughput, same format as the DeBERTa sweep)
./build/cpp/rlhfast_benchmark.exe --model electra --output-dir experiments/raw/encoder_electra_cpp
```

## What this unlocks (and what's still not rerun)

Electra can now run the full C++ ablation/batching suite that was previously
DeBERTa-only. That sweep (native-tokenizer ablation, zero-copy/preallocation,
naive-vs-bucketed batching) hasn't been *rerun* on Electra as part of this change --
the deliverable here is that the C++ path now works correctly end-to-end, not a second
full experimental sweep on top of `docs/ablations_experiment.md`/`docs/batching_experiment.md`.
