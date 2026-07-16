#include "backends/onnx/onnx_reward_backend.h"

#include <algorithm>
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
    // empty if the exported graph doesn't declare this input (older exports).
    std::string token_type_ids_name;
    std::string output_name;

    // reused across calls when enable_preallocation is on, grown but never shrunk
    std::vector<int64_t> scratch_input_ids;
    std::vector<int64_t> scratch_attention_mask;
    std::vector<int64_t> scratch_token_type_ids;

    explicit Impl(const OnnxBackendConfig& config) {
        Ort::SessionOptions session_options;
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        if (config.use_cuda) {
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
            } else if (name == "token_type_ids") {
                token_type_ids_name = std::move(name);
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

    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(input.input_ids.size())};
    const bool needs_token_type_ids = !impl_->token_type_ids_name.empty();
    const int64_t* input_ids_ptr = nullptr;
    const int64_t* attention_mask_ptr = nullptr;
    const int64_t* token_type_ids_ptr = nullptr;

    // zero_copy: use the tokenizer's int64 buffers directly, no copy.
    // preallocation: copy into a reused scratch buffer.
    // default: fresh vector every call. See docs/ablations_experiment.md.
    std::vector<int64_t> local_input_ids;
    std::vector<int64_t> local_attention_mask;
    std::vector<int64_t> local_token_type_ids;

    if (config_.enable_zero_copy) {
        input_ids_ptr = input.input_ids_i64.data();
        attention_mask_ptr = input.attention_mask_i64.size() == input.input_ids_i64.size()
                                 ? input.attention_mask_i64.data()
                                 : nullptr;
        if (attention_mask_ptr == nullptr) {
            // shouldn't happen with our tokenizers, but fall back to all-ones
            local_attention_mask.assign(input.input_ids_i64.size(), 1);
            attention_mask_ptr = local_attention_mask.data();
        }
        if (needs_token_type_ids) {
            token_type_ids_ptr = input.token_type_ids_i64.size() == input.input_ids_i64.size()
                                      ? input.token_type_ids_i64.data()
                                      : nullptr;
            if (token_type_ids_ptr == nullptr) {
                local_token_type_ids.assign(input.input_ids_i64.size(), 0);
                token_type_ids_ptr = local_token_type_ids.data();
            }
        }
    } else if (config_.enable_preallocation) {
        auto& scratch_ids = impl_->scratch_input_ids;
        auto& scratch_mask = impl_->scratch_attention_mask;
        if (scratch_ids.size() < input.input_ids.size()) {
            scratch_ids.resize(input.input_ids.size());
        }
        if (scratch_mask.size() < input.input_ids.size()) {
            scratch_mask.resize(input.input_ids.size());
        }
        std::copy(input.input_ids.begin(), input.input_ids.end(), scratch_ids.begin());
        if (input.attention_mask.size() == input.input_ids.size()) {
            std::copy(input.attention_mask.begin(), input.attention_mask.end(), scratch_mask.begin());
        } else {
            std::fill_n(scratch_mask.begin(), input.input_ids.size(), 1);
        }
        input_ids_ptr = scratch_ids.data();
        attention_mask_ptr = scratch_mask.data();
        if (needs_token_type_ids) {
            auto& scratch_types = impl_->scratch_token_type_ids;
            if (scratch_types.size() < input.input_ids.size()) {
                scratch_types.resize(input.input_ids.size());
            }
            if (input.token_type_ids.size() == input.input_ids.size()) {
                std::copy(input.token_type_ids.begin(), input.token_type_ids.end(), scratch_types.begin());
            } else {
                std::fill_n(scratch_types.begin(), input.input_ids.size(), 0);
            }
            token_type_ids_ptr = scratch_types.data();
        }
    } else {
        local_input_ids.assign(input.input_ids.begin(), input.input_ids.end());
        if (input.attention_mask.size() == input.input_ids.size()) {
            local_attention_mask.assign(input.attention_mask.begin(), input.attention_mask.end());
        } else {
            local_attention_mask.assign(input.input_ids.size(), 1);
        }
        input_ids_ptr = local_input_ids.data();
        attention_mask_ptr = local_attention_mask.data();
        if (needs_token_type_ids) {
            if (input.token_type_ids.size() == input.input_ids.size()) {
                local_token_type_ids.assign(input.token_type_ids.begin(), input.token_type_ids.end());
            } else {
                local_token_type_ids.assign(input.input_ids.size(), 0);
            }
            token_type_ids_ptr = local_token_type_ids.data();
        }
    }

    Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
        impl_->memory_info, const_cast<int64_t*>(input_ids_ptr), input.input_ids.size(), shape.data(), shape.size());
    Ort::Value attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
        impl_->memory_info, const_cast<int64_t*>(attention_mask_ptr), input.input_ids.size(), shape.data(),
        shape.size());

    std::vector<const char*> input_names{impl_->input_ids_name.c_str(), impl_->attention_mask_name.c_str()};
    std::vector<Ort::Value> inputs;
    inputs.push_back(std::move(input_ids_tensor));
    inputs.push_back(std::move(attention_mask_tensor));
    if (needs_token_type_ids) {
        input_names.push_back(impl_->token_type_ids_name.c_str());
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(impl_->memory_info,
                                                             const_cast<int64_t*>(token_type_ids_ptr),
                                                             input.input_ids.size(), shape.data(), shape.size()));
    }
    const std::array<const char*, 1> output_names{impl_->output_name.c_str()};

    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                                       output_names.data(), output_names.size());

    return outputs.front().GetTensorData<float>()[0];
}

std::vector<float> OnnxRewardBackend::ScoreBatch(const BatchedTokenizedInput& batch) {
    if (batch.batch_size == 0) {
        return {};
    }

    // padded slots have attention_mask=0 so they don't affect the result
    const std::array<int64_t, 2> shape{static_cast<int64_t>(batch.batch_size), static_cast<int64_t>(batch.seq_len)};

    Ort::Value input_ids_tensor = Ort::Value::CreateTensor<int64_t>(
        impl_->memory_info, const_cast<int64_t*>(batch.input_ids.data()), batch.input_ids.size(), shape.data(),
        shape.size());
    Ort::Value attention_mask_tensor = Ort::Value::CreateTensor<int64_t>(
        impl_->memory_info, const_cast<int64_t*>(batch.attention_mask.data()), batch.attention_mask.size(),
        shape.data(), shape.size());

    std::vector<const char*> input_names{impl_->input_ids_name.c_str(), impl_->attention_mask_name.c_str()};
    std::vector<Ort::Value> inputs;
    inputs.push_back(std::move(input_ids_tensor));
    inputs.push_back(std::move(attention_mask_tensor));
    const bool needs_token_type_ids = !impl_->token_type_ids_name.empty();
    // populated for every tokenizer via Tokenizer::TokenizeBatch's default padding, so this
    // is always batch_size*seq_len-sized already -- see core/engine.cpp.
    std::vector<int64_t> zero_token_type_ids;
    if (needs_token_type_ids) {
        const int64_t* token_type_ids_data = batch.token_type_ids.data();
        if (batch.token_type_ids.size() != batch.input_ids.size()) {
            zero_token_type_ids.assign(batch.input_ids.size(), 0);
            token_type_ids_data = zero_token_type_ids.data();
        }
        input_names.push_back(impl_->token_type_ids_name.c_str());
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(impl_->memory_info,
                                                             const_cast<int64_t*>(token_type_ids_data),
                                                             batch.input_ids.size(), shape.data(), shape.size()));
    }
    const std::array<const char*, 1> output_names{impl_->output_name.c_str()};

    auto outputs = impl_->session.Run(Ort::RunOptions{nullptr}, input_names.data(), inputs.data(), inputs.size(),
                                       output_names.data(), output_names.size());

    const float* logits = outputs.front().GetTensorData<float>();
    const auto output_shape = outputs.front().GetTensorTypeAndShapeInfo().GetShape();
    const int64_t num_labels = output_shape.size() > 1 ? output_shape[1] : 1;

    std::vector<float> rewards(batch.batch_size);
    for (std::size_t b = 0; b < batch.batch_size; ++b) {
        rewards[b] = logits[static_cast<std::size_t>(static_cast<int64_t>(b) * num_labels)];
    }
    return rewards;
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
