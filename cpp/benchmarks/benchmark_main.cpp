#include <iostream>
#include <memory>
#include <string>

#include "backends/onnx/onnx_reward_backend.h"
#include "core/engine.h"
#include "tokenization/sentencepiece_tokenizer.h"

int main() {
    rlhfast::EngineConfig config;
    config.enable_zero_copy = true;
    config.backend_name = "onnx_runtime";
    config.model_name = "OpenAssistant/reward-model-deberta-v3-large-v2";
    config.onnx_model_path = std::string{"models/artifacts/openassistant_deberta_v3_large_v2/model.onnx"};
    config.spm_model_path = std::string{"models/artifacts/openassistant_deberta_v3_large_v2/spm.model"};

    auto engine = rlhfast::RewardEngine(
        config,
        std::make_unique<rlhfast::SentencePieceTokenizer>(
            rlhfast::SentencePieceTokenizerConfig{config.spm_model_path.value()}),
        std::make_unique<rlhfast::OnnxRewardBackend>(
            rlhfast::OnnxBackendConfig{config.onnx_model_path.value(), config.model_name, false}));

    rlhfast::RewardRequest request{
        "Evaluate this answer for helpfulness",
        "The answer is concise and addresses the question.",
        {}};

    const auto result = engine.Score(request);
    const auto backend_it = result.debug.find("backend");
    const std::string backend_name = backend_it != result.debug.end() ? backend_it->second : "unknown";

    std::cout << "backend=" << backend_name
              << " reward=" << result.reward
              << " tokens=" << result.token_count
              << " latency_us=" << result.latency_us.count()
              << '\n';
    return 0;
}
