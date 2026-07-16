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
    // 0 for [CLS]+prompt+[SEP], 1 for response+[SEP] -- see SentencePieceTokenizer::Tokenize.
    // Models with no real segment embeddings (e.g. DeBERTa-v3, type_vocab_size=0) ignore
    // this; BERT-style models with real segment embeddings (e.g. Electra) need it, since
    // silently defaulting every token to segment 0 corrupts the response-token embeddings.
    std::vector<int32_t> token_type_ids;
    // int64 copies for the zero-copy backend path (ONNX wants int64 anyway).
    std::vector<int64_t> input_ids_i64;
    std::vector<int64_t> attention_mask_i64;
    std::vector<int64_t> token_type_ids_i64;
};

// Flattened batch_size * seq_len, row b at [b*seq_len, (b+1)*seq_len).
// real_lengths tracks each row's unpadded length for reporting.
struct BatchedTokenizedInput {
    std::vector<int64_t> input_ids;
    std::vector<int64_t> attention_mask;
    std::vector<int64_t> token_type_ids;
    std::vector<std::size_t> real_lengths;
    std::size_t batch_size = 0;
    std::size_t seq_len = 0;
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
