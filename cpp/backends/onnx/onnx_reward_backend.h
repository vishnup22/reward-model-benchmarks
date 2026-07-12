#pragma once

#include <optional>
#include <string>

#include "core/engine.h"

namespace rlhfast {

struct OnnxBackendConfig {
    std::string model_path;
    std::string model_name = "OpenAssistant/reward-model-deberta-v3-large-v2";
    bool use_cuda = false;
};

class OnnxRewardBackend final : public RewardBackend {
public:
    explicit OnnxRewardBackend(OnnxBackendConfig config);

    std::string Name() const override;
    float Score(const TokenizedInput& input) override;
    const OnnxBackendConfig& Config() const;

private:
    OnnxBackendConfig config_;
};

std::optional<OnnxBackendConfig> LoadOnnxBackendConfig(const std::string& model_path,
                                                       const std::string& model_name,
                                                       bool use_cuda);

}  // namespace rlhfast
