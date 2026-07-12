#include "core/engine.h"

#include <chrono>
#include <stdexcept>

namespace rlhfast {

RewardEngine::RewardEngine(EngineConfig config,
                           std::unique_ptr<Tokenizer> tokenizer,
                           std::unique_ptr<RewardBackend> backend)
    : config_(std::move(config)), tokenizer_(std::move(tokenizer)), backend_(std::move(backend)) {
    if (!tokenizer_) {
        throw std::invalid_argument("RewardEngine requires a tokenizer");
    }
    if (!backend_) {
        throw std::invalid_argument("RewardEngine requires a backend");
    }
}

RewardResult RewardEngine::Score(const RewardRequest& request) {
    const auto start = std::chrono::steady_clock::now();
    const TokenizedInput input = tokenizer_->Tokenize(request);
    RewardResult result;
    result.reward = backend_->Score(input);
    result.token_count = input.input_ids.size();
    result.used_zero_copy = config_.enable_zero_copy;
    result.latency_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);
    result.debug["backend"] = backend_->Name();
    result.debug["tokenizer"] = config_.enable_native_tokenizer ? "native" : "external";
    return result;
}

std::vector<RewardResult> RewardEngine::ScoreBatch(const std::vector<RewardRequest>& requests) {
    std::vector<RewardResult> results;
    results.reserve(requests.size());
    for (const auto& request : requests) {
        results.push_back(Score(request));
    }
    return results;
}

const EngineConfig& RewardEngine::Config() const {
    return config_;
}

}  // namespace rlhfast
