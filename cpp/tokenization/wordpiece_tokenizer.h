#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "core/engine.h"

namespace rlhfast {

struct WordPieceTokenizerConfig {
    std::string vocab_path;  // BERT-style vocab.txt, one token per line, line number = id
    bool do_lower_case = true;
    int32_t cls_id = 101;
    int32_t sep_id = 102;
    int32_t unk_id = 100;
    int32_t pad_id = 0;
    std::size_t max_input_chars_per_word = 100;
    // matches the tokenizer's model_max_length (Electra: 512). 0 disables truncation.
    // Truncation strategy mirrors HF's default "longest_first": repeatedly drop the
    // last token of whichever of prompt/response is currently longer (response on ties).
    std::size_t max_length = 512;
};

// Reproduces BertTokenizer/ElectraTokenizerFast's pair encoding for
// do_lower_case=True models: [CLS] prompt [SEP] response [SEP], greedy
// longest-match-first WordPiece subword splitting.
//
// Scope, documented rather than silently assumed: BasicTokenizer's accent
// stripping only covers the common precomposed Latin-1/Latin-Extended-A
// accented letters (a hand-rolled table, not full Unicode NFD decomposition),
// and there's no CJK-character spacing step. This dataset is English text
// (Anthropic/hh-rlhf), so this covers it; text with Chinese/Japanese/Korean
// characters or rarer accented scripts may tokenize differently than HF's
// tokenizer. See docs/wordpiece_tokenizer.md for the parity check against the
// real dataset that this scope decision was validated against.
class WordPieceTokenizer final : public Tokenizer {
public:
    explicit WordPieceTokenizer(WordPieceTokenizerConfig config);
    ~WordPieceTokenizer() override;

    WordPieceTokenizer(const WordPieceTokenizer&) = delete;
    WordPieceTokenizer& operator=(const WordPieceTokenizer&) = delete;

    TokenizedInput Tokenize(const RewardRequest& request) const override;
    int32_t PadId() const override { return config_.pad_id; }

private:
    struct Impl;
    WordPieceTokenizerConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rlhfast
