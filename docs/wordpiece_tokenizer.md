# Native C++ WordPiece tokenizer (unlocking Electra on the C++ engine)

`docs/backup_model_check.md` originally scoped Electra to the Python backends only,
since the C++ engine's native tokenizer (`SentencePieceTokenizer`) wraps Google's
SentencePiece library specifically, whereas Electra uses a BERT-style WordPiece
tokenizer (`vocab.txt` plus greedy longest-match subword splitting), a different
algorithm entirely. This document describes closing that gap:
`cpp/tokenization/wordpiece_tokenizer.{h,cpp}` implements WordPiece natively, so the
C++ engine now runs Electra directly rather than remaining Python-only.

## What was built

- A `BasicTokenizer`-equivalent component: cleans control characters, splits on
  whitespace, lowercases and strips accents (`do_lower_case=True`, matching Electra's
  tokenizer configuration), and splits punctuation into standalone tokens.
- Greedy longest-match-first WordPiece splitting against `vocab.txt` (one token per
  line, with line number as ID), with `##`-prefixed continuation pieces and
  `[UNK]` fallback — the standard BERT/Electra algorithm.
- The same pair-encoding convention as `SentencePieceTokenizer`: `[CLS] prompt [SEP]
  response [SEP]`, with real `token_type_ids` (0 for the first segment including its
  `[SEP]`, 1 for the second).
- `models/export_scripts/export_openassistant_deberta_v3.py` now exports a real
  `vocab.txt` for WordPiece tokenizers as well, via `tokenizer.save_pretrained()`
  (fast tokenizers such as `ElectraTokenizerFast` do not expose a `vocab_file`
  attribute directly, but `save_pretrained` always writes a plain `vocab.txt`
  regardless).
- `cpp/benchmarks/benchmark_main.cpp` gained a `--model deberta|electra` flag so the
  same benchmark binary can run either model's full C++ pipeline.

## Documented scope limitations

Rather than claim full Unicode fidelity: accent-stripping covers only a hand-rolled
table of common precomposed Latin-1 Supplement / Latin Extended-A characters (for
example, `é`→`e`, `ñ`→`n`), not full NFD decomposition, and there is no
CJK-character spacing step. The dataset used here is English text
(Anthropic/hh-rlhf), which the validation below confirms this scope covers
correctly. Text containing Chinese, Japanese, or Korean characters, or rarer accented
scripts, may tokenize differently than HF's tokenizer.

## Validation: identified and fixed a real truncation bug, not only subword-splitting bugs

**Token-for-token check** (`cpp/tools/wordpiece_check_main.cpp` and
`models/validation/dump_wordpiece_reference_tokens.py`): every row of the 60-row
dataset is tokenized with both the C++ `WordPieceTokenizer` and HF's reference
`ElectraTokenizerFast`, and the exact `input_ids`/`attention_mask`/`token_type_ids`
arrays are diffed.

The first run produced **12/60 mismatched rows**. This was diagnosed by locating the
first differing index per row rather than assuming a subword-splitting bug: the C++
side was consistently *longer* than HF's, and HF's output for long rows ended in a
`[SEP]` (102) appearing mid-array-length rather than at the true end, the
characteristic signature of truncation. The root cause: Electra's tokenizer has
`model_max_length=512` (DeBERTa's does not, which is why this had not arisen in
Phase 1), and HF's default pair-truncation strategy (`"longest_first"`) repeatedly
drops the last token of whichever of prompt/response is currently longer until
`len(prompt) + len(response) + 3 <= 512`. The C++ tokenizer implemented no truncation
at all. The same algorithm was implemented (`WordPieceTokenizerConfig::max_length`,
default 512), and on rerun **all 60/60 rows matched exactly**, including every
previously failing long-row case.

**End-to-end reward check**: the real C++ engine (native WordPiece tokenizer plus
`OnnxRewardBackend`, with no shortcuts) was run against the actual exported Electra
ONNX model on all 60 dataset rows and compared to the HF reference reward:

```
max_abs_error: 2.89e-05
mean_abs_error: 7.40e-06
```

This is within the same noise floor as every other parity check in this repository
(DeBERTa C++: 1.1e-5; Electra Python ONNX Runtime: 2.9e-5), providing a fully
validated, independent confirmation that both components (tokenizer correctness and
ONNX Runtime numerics) compose correctly, rather than each being checked only in
isolation.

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

## What this unlocks

Electra can now run the full C++ ablation/batching suite that was previously
DeBERTa-only. That sweep (zero-copy/preallocation ablation, naive-versus-bucketed
batching) has since been rerun on Electra and produced the same conclusions as
DeBERTa in both cases; see the "Rerun on Electra's C++ path" sections in
`docs/ablations_experiment.md` and `docs/batching_experiment.md`.
