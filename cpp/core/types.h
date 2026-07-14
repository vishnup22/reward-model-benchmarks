#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace rlhfast {

struct RewardRequest {
    std::string prompt;
    std::string response;
    std::map<std::string, std::string> metadata;
};

struct TokenizedInput {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> attention_mask;
};

struct RewardResult {
    float reward = 0.0F;
    std::chrono::microseconds latency_us{0};
    std::size_t token_count = 0;
    bool used_zero_copy = false;
    std::map<std::string, std::string> debug;
};

struct EngineConfig {
    std::string backend_name = "mock_onnx";
    std::string model_name = "OpenAssistant/reward-model-deberta-v3-large-v2";
    std::optional<std::string> onnx_model_path;
    std::optional<std::string> spm_model_path;
    std::size_t max_batch_size = 8;
    bool enable_zero_copy = false;
    bool enable_native_tokenizer = true;
    bool enable_preallocation = true;
};

}  // namespace rlhfast
