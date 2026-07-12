#include "tokenization/simple_tokenizer.h"

#include <sstream>
#include <string>
#include <vector>

namespace rlhfast {

namespace {

std::vector<std::string> Split(const std::string& text) {
    std::vector<std::string> pieces;
    std::istringstream stream(text);
    std::string token;
    while (stream >> token) {
        pieces.push_back(token);
    }
    return pieces;
}

}  // namespace

TokenizedInput SimpleWhitespaceTokenizer::Tokenize(const RewardRequest& request) const {
    const auto prompt_tokens = Split(request.prompt);
    const auto response_tokens = Split(request.response);

    TokenizedInput input;
    input.input_ids.reserve(prompt_tokens.size() + response_tokens.size());
    input.attention_mask.reserve(prompt_tokens.size() + response_tokens.size());

    int32_t next_id = 1;
    for (const auto& token : prompt_tokens) {
        input.input_ids.push_back(next_id++ + static_cast<int32_t>(token.size()));
        input.attention_mask.push_back(1);
    }
    for (const auto& token : response_tokens) {
        input.input_ids.push_back(next_id++ + static_cast<int32_t>(token.size()));
        input.attention_mask.push_back(1);
    }
    return input;
}

}  // namespace rlhfast
