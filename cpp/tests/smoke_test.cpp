#include <cassert>
#include <memory>

#include "backends/onnx/onnx_reward_backend.h"
#include "core/engine.h"
#include "tokenization/simple_tokenizer.h"

int main() {
    rlhfast::RewardEngine engine(
        {},
        std::make_unique<rlhfast::SimpleWhitespaceTokenizer>(),
        std::make_unique<rlhfast::MockOnnxRewardBackend>());

    const auto result = engine.Score({"a short prompt", "a short response", {}});
    assert(result.token_count > 0);
    assert(result.reward > 0.0F);
    return 0;
}
