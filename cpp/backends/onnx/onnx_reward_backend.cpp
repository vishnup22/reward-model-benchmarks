#include "backends/onnx/onnx_reward_backend.h"

#include <numeric>
#include <stdexcept>
#include <utility>

namespace rlhfast {

OnnxRewardBackend::OnnxRewardBackend(OnnxBackendConfig config) : config_(std::move(config)) {
    if (config_.model_path.empty()) {
        throw std::invalid_argument("OnnxRewardBackend requires a non-empty model_path");
    }
}

std::string OnnxRewardBackend::Name() const {
    return "onnx_runtime";
}

float OnnxRewardBackend::Score(const TokenizedInput& input) {
    if (input.input_ids.empty()) {
        return 0.0F;
    }
    // Placeholder scoring path until ONNX Runtime is linked. This preserves the real artifact boundary.
    const auto sum = std::accumulate(input.input_ids.begin(), input.input_ids.end(), 0.0F);
    return sum / static_cast<float>(input.input_ids.size() * 100.0F);
}

const OnnxBackendConfig& OnnxRewardBackend::Config() const {
    return config_;
}

std::optional<OnnxBackendConfig> LoadOnnxBackendConfig(const std::string& model_path,
                                                       const std::string& model_name,
                                                       bool use_cuda) {
    if (model_path.empty()) {
        return std::nullopt;
    }
    return OnnxBackendConfig{model_path, model_name, use_cuda};
}

}  // namespace rlhfast
