// Checks WordPieceTokenizer reproduces HF's real Electra tokenization
// token-for-token on every row of the dataset (not just final reward parity).
// Reference CSV comes from models/validation/dump_wordpiece_reference_tokens.py.
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "benchmarks/dataset_csv.h"
#include "core/engine.h"
#include "tokenization/wordpiece_tokenizer.h"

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

bool VecEquals(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a == b;
}

void PrintVec(const std::vector<int32_t>& v) {
    std::cout << "[";
    for (std::size_t i = 0; i < v.size(); ++i) {
        std::cout << v[i];
        if (i + 1 < v.size()) {
            std::cout << ",";
        }
    }
    std::cout << "]";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: rlhfast_wordpiece_check <dataset_csv> <reference_tokens_csv> <vocab_txt>\n";
        return 2;
    }
    const std::string dataset_path = argv[1];
    const std::string reference_csv_path = argv[2];
    const std::string vocab_path = argv[3];

    auto dataset = rlhfast::bench::LoadDataset(dataset_path);

    std::ifstream ref_file(reference_csv_path);
    if (!ref_file) {
        std::cerr << "failed to open " << reference_csv_path << '\n';
        return 2;
    }
    std::string line;
    std::getline(ref_file, line);  // header

    rlhfast::WordPieceTokenizerConfig config;
    config.vocab_path = vocab_path;
    config.do_lower_case = true;
    rlhfast::WordPieceTokenizer tokenizer(config);

    std::size_t count = 0;
    std::size_t mismatches = 0;
    std::size_t row_index = 0;
    while (std::getline(ref_file, line)) {
        if (line.empty()) {
            continue;
        }
        if (row_index >= dataset.size()) {
            std::cerr << "reference CSV has more rows than dataset\n";
            break;
        }
        const auto fields = SplitOn(line, ',');
        if (fields.size() != 3) {
            std::cerr << "skipping malformed reference row: " << line << '\n';
            ++row_index;
            continue;
        }
        const auto expected_input_ids = ParseIntList(fields[0]);
        const auto expected_attention_mask = ParseIntList(fields[1]);
        const auto expected_token_type_ids = ParseIntList(fields[2]);

        const auto& row = dataset[row_index];
        const auto actual = tokenizer.Tokenize(rlhfast::RewardRequest{row.prompt, row.response, {}});

        ++count;
        const bool ok = VecEquals(actual.input_ids, expected_input_ids) &&
                        VecEquals(actual.attention_mask, expected_attention_mask) &&
                        VecEquals(actual.token_type_ids, expected_token_type_ids);
        if (!ok) {
            ++mismatches;
            std::cout << "MISMATCH row " << row_index << ":\n  expected input_ids=";
            PrintVec(expected_input_ids);
            std::cout << "\n  actual   input_ids=";
            PrintVec(actual.input_ids);
            std::cout << '\n';
        }
        ++row_index;
    }

    std::cout << "count=" << count << " mismatches=" << mismatches << '\n';
    if (mismatches > 0) {
        std::cout << "WORDPIECE CHECK FAIL\n";
        return 1;
    }
    std::cout << "WORDPIECE CHECK OK\n";
    return 0;
}
