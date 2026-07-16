#include "core/engine.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace rlhfast {

BatchedTokenizedInput Tokenizer::TokenizeBatch(const std::vector<RewardRequest>& requests) const {
    std::vector<TokenizedInput> per_row;
    per_row.reserve(requests.size());
    std::size_t max_len = 0;
    for (const auto& request : requests) {
        per_row.push_back(Tokenize(request));
        max_len = std::max(max_len, per_row.back().input_ids.size());
    }

    BatchedTokenizedInput batch;
    batch.batch_size = requests.size();
    batch.seq_len = max_len;
    batch.input_ids.assign(batch.batch_size * batch.seq_len, static_cast<int64_t>(PadId()));
    batch.attention_mask.assign(batch.batch_size * batch.seq_len, 0);
    // padded slots stay segment 0 -- irrelevant since attention_mask=0 masks them out.
    batch.token_type_ids.assign(batch.batch_size * batch.seq_len, 0);
    batch.real_lengths.resize(batch.batch_size);

    for (std::size_t b = 0; b < batch.batch_size; ++b) {
        const auto& row = per_row[b];
        batch.real_lengths[b] = row.input_ids.size();
        for (std::size_t s = 0; s < row.input_ids.size(); ++s) {
            batch.input_ids[b * batch.seq_len + s] = row.input_ids[s];
            batch.attention_mask[b * batch.seq_len + s] =
                s < row.attention_mask.size() ? row.attention_mask[s] : 1;
            batch.token_type_ids[b * batch.seq_len + s] =
                s < row.token_type_ids.size() ? row.token_type_ids[s] : 0;
        }
    }
    return batch;
}

std::vector<float> RewardBackend::ScoreBatch(const BatchedTokenizedInput& batch) {
    std::vector<float> rewards;
    rewards.reserve(batch.batch_size);
    for (std::size_t b = 0; b < batch.batch_size; ++b) {
        TokenizedInput row;
        row.input_ids.assign(batch.input_ids.begin() + static_cast<long>(b * batch.seq_len),
                              batch.input_ids.begin() + static_cast<long>(b * batch.seq_len + batch.real_lengths[b]));
        row.attention_mask.assign(row.input_ids.size(), 1);
        row.token_type_ids.assign(
            batch.token_type_ids.begin() + static_cast<long>(b * batch.seq_len),
            batch.token_type_ids.begin() + static_cast<long>(b * batch.seq_len + batch.real_lengths[b]));
        rewards.push_back(Score(row));
    }
    return rewards;
}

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
    if (requests.empty()) {
        return {};
    }

    const auto start = std::chrono::steady_clock::now();
    const BatchedTokenizedInput batch = tokenizer_->TokenizeBatch(requests);
    const std::vector<float> rewards = backend_->ScoreBatch(batch);
    const auto batch_latency = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);

    std::vector<RewardResult> results;
    results.reserve(requests.size());
    for (std::size_t b = 0; b < requests.size(); ++b) {
        RewardResult result;
        result.reward = rewards[b];
        // everyone in the batch waits for the whole batch, not a fraction of it
        result.latency_us = batch_latency;
        result.token_count = batch.real_lengths[b];
        result.used_zero_copy = config_.enable_zero_copy;
        result.debug["backend"] = backend_->Name();
        result.debug["tokenizer"] = config_.enable_native_tokenizer ? "native" : "external";
        result.debug["batch_size"] = std::to_string(requests.size());
        results.push_back(std::move(result));
    }
    return results;
}

const EngineConfig& RewardEngine::Config() const {
    return config_;
}

}  // namespace rlhfast
