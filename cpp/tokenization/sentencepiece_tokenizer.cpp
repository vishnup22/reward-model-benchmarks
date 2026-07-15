#include "tokenization/sentencepiece_tokenizer.h"

#include <stdexcept>
#include <utility>
#include <vector>

#include <sentencepiece_processor.h>

namespace rlhfast {

struct SentencePieceTokenizer::Impl {
    sentencepiece::SentencePieceProcessor processor;

    explicit Impl(const std::string& model_path) {
        const auto status = processor.Load(model_path);
        if (!status.ok()) {
            throw std::runtime_error("SentencePieceTokenizer failed to load '" + model_path +
                                      "': " + status.ToString());
        }
    }
};

SentencePieceTokenizer::SentencePieceTokenizer(SentencePieceTokenizerConfig config) : config_(std::move(config)) {
    if (config_.spm_model_path.empty()) {
        throw std::invalid_argument("SentencePieceTokenizer requires a non-empty spm_model_path");
    }
    impl_ = std::make_unique<Impl>(config_.spm_model_path);
}

SentencePieceTokenizer::~SentencePieceTokenizer() = default;

TokenizedInput SentencePieceTokenizer::Tokenize(const RewardRequest& request) const {
    std::vector<int> prompt_ids;
    std::vector<int> response_ids;
    impl_->processor.Encode(request.prompt, &prompt_ids);
    impl_->processor.Encode(request.response, &response_ids);

    TokenizedInput input;
    input.input_ids.reserve(prompt_ids.size() + response_ids.size() + 3);
    input.input_ids.push_back(config_.cls_id);
    for (int id : prompt_ids) {
        input.input_ids.push_back(id);
    }
    input.input_ids.push_back(config_.sep_id);
    for (int id : response_ids) {
        input.input_ids.push_back(id);
    }
    input.input_ids.push_back(config_.sep_id);

    input.attention_mask.assign(input.input_ids.size(), 1);
    input.input_ids_i64.assign(input.input_ids.begin(), input.input_ids.end());
    input.attention_mask_i64.assign(input.attention_mask.begin(), input.attention_mask.end());
    return input;
}

}  // namespace rlhfast
