#pragma once

// Shared CSV loading, used by rlhfast_benchmark and rlhfast_tokenizer_bench.

#include <fstream>
#include <istream>
#include <stdexcept>
#include <string>
#include <vector>

namespace rlhfast::bench {

struct DatasetRow {
    std::string prompt;
    std::string response;
    std::string source;
    long long token_count = -1;  // from the CSV's own token_count column, if present
};

// Parses the whole stream as one character run rather than line-by-line,
// since quoted fields can contain embedded newlines (multi-turn conversation
// text does) and getline-per-row would split those into bogus extra rows.
inline std::vector<std::vector<std::string>> ParseCsvRows(std::istream& stream) {
    std::vector<std::vector<std::string>> rows;
    std::vector<std::string> current_row;
    std::string field;
    bool in_quotes = false;
    bool row_has_content = false;
    char c;
    while (stream.get(c)) {
        if (in_quotes) {
            if (c == '"') {
                if (stream.peek() == '"') {
                    stream.get(c);
                    field.push_back('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push_back(c);
            }
            continue;
        }
        if (c == '"') {
            in_quotes = true;
            row_has_content = true;
        } else if (c == ',') {
            current_row.push_back(field);
            field.clear();
            row_has_content = true;
        } else if (c == '\r') {
            continue;
        } else if (c == '\n') {
            if (!row_has_content && field.empty() && current_row.empty()) {
                continue;  // skip blank lines between records
            }
            current_row.push_back(field);
            rows.push_back(std::move(current_row));
            current_row = std::vector<std::string>();
            field.clear();
            row_has_content = false;
        } else {
            field.push_back(c);
            row_has_content = true;
        }
    }
    if (row_has_content || !field.empty() || !current_row.empty()) {
        current_row.push_back(field);
        rows.push_back(std::move(current_row));
    }
    return rows;
}

inline std::vector<DatasetRow> LoadDataset(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw std::runtime_error("failed to open dataset: " + path);
    }
    std::vector<DatasetRow> rows;
    auto all_rows = ParseCsvRows(file);
    if (all_rows.empty()) {
        return rows;
    }

    const auto& header = all_rows[0];
    long long token_count_col = -1;
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (header[i] == "token_count") {
            token_count_col = static_cast<long long>(i);
            break;
        }
    }

    for (std::size_t r = 1; r < all_rows.size(); ++r) {  // skip header
        const auto& fields = all_rows[r];
        DatasetRow row;
        row.prompt = fields.size() > 0 ? fields[0] : "";
        row.response = fields.size() > 1 ? fields[1] : "";
        row.source = fields.size() > 2 ? fields[2] : "unknown";
        if (token_count_col >= 0 && fields.size() > static_cast<std::size_t>(token_count_col)) {
            row.token_count = std::stoll(fields[static_cast<std::size_t>(token_count_col)]);
        }
        rows.push_back(std::move(row));
    }
    return rows;
}

}  // namespace rlhfast::bench
