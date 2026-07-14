#include "backends/onnx/onnx_reward_backend.h"

#include <array>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace rlhfast {

namespace {

Ort::Env& GlobalOrtEnv() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "rlhfast");
    return env;
}

}  // namespace

struct OnnxRewardBackend::Impl {
    Ort::Session session{nullptr};
    Ort::MemoryInfo memory_info{Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)};
    std::string input_ids_name;
    std::string attention_mask_name;
    std::string output_name;

    explicit Impl(const OnnxBackendConfig& config) {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (config.use_cuda) {
            // The FetchContent-downloaded ONNX Runtime distribution is the CPU-only
            // package; this throws at session creation if no CUDA EP is linked in.
            OrtCUDAProviderOptions cuda_options{};
            session_options.AppendExecutionProvider_CUDA(cuda_options);
        }

#ifdef _WIN32
        const std::wstring wide_path(config.model_path.begin(), config.model_path.end());
        session = Ort::Session(GlobalOrtEnv(), wide_path.c_str(), session_options);
#else
        session = Ort::Session(GlobalOrtEnv(), config.model_path.c_str(), session_options);
#endif

        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < session.GetInputCount(); ++i) {
            std::string name = session.GetInputNameAllocated(i, allocator).get();
            if (name == "input_ids") {
                input_ids_name = std::move(name);
            } else if (name == "attention_mask") {
                attention_mask_name = std::move(name);
            }
        }
        if (input_ids_name.empty() || attention_mask_name.empty()) {
            throw std::runtime_error(
                "OnnxRewardBackend: exported model must expose 'input_ids' and 'attention_mask' inputs");
        }
        output_name = session.GetOutputNameAllocated(0, allocator).get();
    }
};

OnnxRewardBackend::OnnxRewardBackend(OnnxBackendConfig config) : config_(std::move(config)) {
    if (config_.model_path.empty()) {
        throw std::invalid_argument("OnnxRewardBackend requires a non-empty model_path");
    }
    impl_ = std::make_unique<Impl>(config_);
}

OnnxRewardBackend::~OnnxRewardBackend() = default;

std::string OnnxRewardBackend::Name() const {
    return "onnx_runtime";
}

float OnnxRewardBackend::Score(const TokenizedInput& input) {
    if (input.input_ids.empty()) {
        return 0.0F;
    }

    std::vector<int64_t> input_ids(input.input_ids.begin(), input.input_ids.end());
    std::vector<int64_t> attention_mask;
    if (input.attention_mask.size() == input.input_ids.size()) {
        attention_mask.assign(input.attention_mask.begin(), input.attention_mask.end());
    } else {
        attention_mask.assign(input.input_ids.size(), 1);
    }

    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(input.input_ids.size())};

    Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
        impl_->memory_info, input_ids.data(), input_ids.size(), shape.data(), shape.size());
    Ort::Value attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
        impl_->memory_info, attention_mask.data(), attention_mask.size(), shape.data(), shape.size());

    const std::array<const char*, 2> input_names{impl_->input_ids_name.c_str(),
                                                  impl_->attention_mask_name.c_str()};
    const std::array<const char*, 1> output_names{impl_->output_name.c_str()};
    std::array<Ort::Value, 2> inputs{std::move(input_ids_tensor), std::move(attention_mask_tensor)};

    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                                       output_names.data(), output_names.size());

    return outputs.front().GetTensorData<float>()[0];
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

std::string MockOnnxRewardBackend::Name() const {
    return "mock_onnx";
}

float MockOnnxRewardBackend::Score(const TokenizedInput& input) {
    if (input.input_ids.empty()) {
        return 0.0F;
    }
    const auto sum = std::accumulate(input.input_ids.begin(), input.input_ids.end(), 0.0F);
    return sum / static_cast<float>(input.input_ids.size() * 100.0F);
}

}  // namespace rlhfast
