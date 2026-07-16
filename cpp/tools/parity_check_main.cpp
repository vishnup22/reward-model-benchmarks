// Checks OnnxRewardBackend reproduces the HF reference reward on the same
// tokenized inputs (CSV from validate_deberta_v3_parity.py --tokens-csv).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "backends/onnx/onnx_reward_backend.h"
#include "core/types.h"

namespace {

std::vector<std::string> SplitOn(const std::string& text, char delimiter) {
    std::vector<std::string> pieces;
    std::string piece;
    std::istringstream stream(text);
    while (std::getline(stream, piece, delimiter)) {
        pieces.push_back(piece);
    }
    return pieces;
}

std::vector<int32_t> ParseIntList(const std::string& field) {
    std::vector<int32_t> values;
    for (const auto& token : SplitOn(field, ';')) {
        if (!token.empty()) {
            values.push_back(static_cast<int32_t>(std::stol(token)));
        }
    }
    return values;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: rlhfast_parity_check <onnx_model_path> <tokens_csv_path> [abs_tolerance] [--device cpu|cuda]\n";
        return 2;
    }
    const std::string model_path = argv[1];
    const std::string csv_path = argv[2];
    double tolerance = 1e-3;
    bool use_cuda = false;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--device" && i + 1 < argc) {
            use_cuda = (std::string(argv[i + 1]) == "cuda");
            ++i;
        } else {
            tolerance = std::stod(arg);
        }
    }

    std::ifstream file(csv_path);
    if (!file) {
        std::cerr << "failed to open " << csv_path << '\n';
        return 2;
    }

    rlhfast::OnnxRewardBackend backend(rlhfast::OnnxBackendConfig{model_path, "OpenAssistant/reward-model-deberta-v3-large-v2", use_cuda});

    std::string line;
    std::getline(file, line);  // header

    std::size_t count = 0;
    double max_abs_error = 0.0;
    double sum_abs_error = 0.0;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }
        const auto fields = SplitOn(line, ',');
        if (fields.size() != 4) {
            std::cerr << "skipping malformed row: " << line << '\n';
            continue;
        }

        rlhfast::TokenizedInput input;
        input.input_ids = ParseIntList(fields[0]);
        input.attention_mask = ParseIntList(fields[1]);
        input.token_type_ids = ParseIntList(fields[2]);
        const double reference_reward = std::stod(fields[3]);

        const double cpp_reward = backend.Score(input);
        const double abs_error = std::abs(cpp_reward - reference_reward);

        std::cout << "reference=" << reference_reward << " cpp=" << cpp_reward << " abs_error=" << abs_error
                  << '\n';

        max_abs_error = std::max(max_abs_error, abs_error);
        sum_abs_error += abs_error;
        ++count;
    }

    if (count == 0) {
        std::cerr << "no rows parsed from " << csv_path << '\n';
        return 2;
    }

    const double mean_abs_error = sum_abs_error / static_cast<double>(count);
    std::cout << "count=" << count << " max_abs_error=" << max_abs_error << " mean_abs_error=" << mean_abs_error
              << '\n';

    if (max_abs_error > tolerance) {
        std::cout << "PARITY FAIL (tolerance=" << tolerance << ")\n";
        return 1;
    }
    std::cout << "PARITY OK (tolerance=" << tolerance << ")\n";
    return 0;
}
