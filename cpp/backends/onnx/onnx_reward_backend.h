#pragma once

#include <memory>
#include <optional>
#include <string>

#include "core/engine.h"

namespace rlhfast {

struct OnnxBackendConfig {
    std::string model_path;
    std::string model_name = "OpenAssistant/reward-model-deberta-v3-large-v2";
    bool use_cuda = false;
    // ablation flags, see docs/ablations_experiment.md
    bool enable_zero_copy = false;
    bool enable_preallocation = false;
};

class OnnxRewardBackend final : public RewardBackend {
public:
    explicit OnnxRewardBackend(OnnxBackendConfig config);
    ~OnnxRewardBackend() override;

    OnnxRewardBackend(const OnnxRewardBackend&) = delete;
    OnnxRewardBackend& operator=(const OnnxRewardBackend&) = delete;

    std::string Name() const override;
    float Score(const TokenizedInput& input) override;
    std::vector<float> ScoreBatch(const BatchedTokenizedInput& batch) override;
    const OnnxBackendConfig& Config() const;

private:
    struct Impl;
    OnnxBackendConfig config_;
    std::unique_ptr<Impl> impl_;
};

std::optional<OnnxBackendConfig> LoadOnnxBackendConfig(const std::string& model_path,
                                                       const std::string& model_name,
                                                       bool use_cuda);

// Dependency-free arithmetic stand-in (mean(input_ids) / 100) for smoke
// tests and quick wiring checks. Never used for benchmark numbers.
class MockOnnxRewardBackend final : public RewardBackend {
public:
    std::string Name() const override;
    float Score(const TokenizedInput& input) override;
};

}  // namespace rlhfast
