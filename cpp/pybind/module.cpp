#include "backends/onnx/onnx_reward_backend.h"
#include "core/engine.h"
#include "tokenization/simple_tokenizer.h"

namespace rlhfast {

std::unique_ptr<RewardEngine> CreateDefaultEngine() {
    EngineConfig config;
    config.backend_name = "mock_onnx";
    return std::make_unique<RewardEngine>(
        config,
        std::make_unique<SimpleWhitespaceTokenizer>(),
        std::make_unique<MockOnnxRewardBackend>());
}

}  // namespace rlhfast
