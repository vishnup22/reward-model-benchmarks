#pragma once

#include <memory>
#include <string>
#include <vector>

#include "core/types.h"

namespace rlhfast {

class Tokenizer {
public:
    virtual ~Tokenizer() = default;
    virtual TokenizedInput Tokenize(const RewardRequest& request) const = 0;
    virtual int32_t PadId() const { return 0; }

    // Default: tokenize each request via Tokenize() and pad to the batch max.
    // Override if a subclass can do better.
    virtual BatchedTokenizedInput TokenizeBatch(const std::vector<RewardRequest>& requests) const;
};

class RewardBackend {
public:
    virtual ~RewardBackend() = default;
    virtual std::string Name() const = 0;
    virtual float Score(const TokenizedInput& input) = 0;

    // Default: loops Score() per row. OnnxRewardBackend overrides this with
    // a real batched forward pass.
    virtual std::vector<float> ScoreBatch(const BatchedTokenizedInput& batch);
};

class RewardEngine {
public:
    RewardEngine(EngineConfig config,
                 std::unique_ptr<Tokenizer> tokenizer,
                 std::unique_ptr<RewardBackend> backend);

    RewardResult Score(const RewardRequest& request);
    std::vector<RewardResult> ScoreBatch(const std::vector<RewardRequest>& requests);
    const EngineConfig& Config() const;

private:
    EngineConfig config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unique_ptr<RewardBackend> backend_;
};

}  // namespace rlhfast
