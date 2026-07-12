#pragma once

#include "core/engine.h"

namespace rlhfast {

class SimpleWhitespaceTokenizer final : public Tokenizer {
public:
    TokenizedInput Tokenize(const RewardRequest& request) const override;
};

}  // namespace rlhfast
