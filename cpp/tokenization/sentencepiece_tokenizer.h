#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "core/engine.h"

namespace rlhfast {

struct SentencePieceTokenizerConfig {
    std::string spm_model_path;
    int32_t cls_id = 1;
    int32_t sep_id = 2;
};

// Native C++ tokenizer reproducing DebertaV2Tokenizer's pair encoding
// ([CLS] prompt [SEP] response [SEP]) over the model's real SentencePiece
// vocabulary, so the C++ engine scores the same tokens the ONNX graph was
// traced against.
class SentencePieceTokenizer final : public Tokenizer {
public:
    explicit SentencePieceTokenizer(SentencePieceTokenizerConfig config);
    ~SentencePieceTokenizer() override;

    SentencePieceTokenizer(const SentencePieceTokenizer&) = delete;
    SentencePieceTokenizer& operator=(const SentencePieceTokenizer&) = delete;

    TokenizedInput Tokenize(const RewardRequest& request) const override;

private:
    struct Impl;
    SentencePieceTokenizerConfig config_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rlhfast
