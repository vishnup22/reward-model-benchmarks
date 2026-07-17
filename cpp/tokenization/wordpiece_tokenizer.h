#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "core/engine.h"

namespace rlhfast {

struct WordPieceTokenizerConfig {
    std::string vocab_path;  // vocab file
    bool do_lower_case = true;
    int32_t cls_id = 101;
    int32_t sep_id = 102;
    int32_t unk_id = 100;
    int32_t pad_id = 0;
    std::size_t max_input_chars_per_word = 100;
    // max length
    std::size_t max_length = 512;
};

// pair encoding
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
