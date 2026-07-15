// Times SentencePieceTokenizer::Tokenize alone, no model inference, for
// comparison against scripts/profile/tokenizer_bench.py.
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmarks/dataset_csv.h"
#include "benchmarks/stats.h"
#include "core/types.h"
#include "tokenization/sentencepiece_tokenizer.h"

int main(int argc, char** argv) {
    std::string dataset_path = "python/benchmark_harness/sample_dataset.csv";
    std::string spm_path = "models/artifacts/openassistant_deberta_v3_large_v2/spm.model";
    std::string output_path;
    int num_trials = 10;
    int warmup_steps = 5;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + flag);
            }
            return argv[++i];
        };
        if (arg == "--dataset") {
            dataset_path = next("--dataset");
        } else if (arg == "--spm") {
            spm_path = next("--spm");
        } else if (arg == "--output") {
            output_path = next("--output");
        } else if (arg == "--num-trials") {
            num_trials = std::stoi(next("--num-trials"));
        } else if (arg == "--warmup-steps") {
            warmup_steps = std::stoi(next("--warmup-steps"));
        }
    }

    const auto dataset = rlhfast::bench::LoadDataset(dataset_path);
    if (dataset.empty()) {
        std::cerr << "no rows loaded from " << dataset_path << '\n';
        return 2;
    }

    std::vector<rlhfast::RewardRequest> requests;
    requests.reserve(dataset.size());
    for (const auto& row : dataset) {
        requests.push_back(rlhfast::RewardRequest{row.prompt, row.response, {{"source", row.source}}});
    }

    rlhfast::SentencePieceTokenizer tokenizer(rlhfast::SentencePieceTokenizerConfig{spm_path});

    for (int i = 0; i < warmup_steps; ++i) {
        tokenizer.Tokenize(requests[0]);
    }

    std::vector<double> latencies_us;
    latencies_us.reserve(static_cast<std::size_t>(num_trials) * requests.size());
    for (int trial = 0; trial < num_trials; ++trial) {
        for (const auto& request : requests) {
            const auto start = std::chrono::steady_clock::now();
            const auto tokenized = tokenizer.Tokenize(request);
            const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - start);
            latencies_us.push_back(static_cast<double>(elapsed.count()) / 1000.0);
            (void)tokenized;
        }
    }

    using rlhfast::bench::Mean;
    using rlhfast::bench::Median;
    using rlhfast::bench::Percentile;
    const double p50 = Median(latencies_us);
    const double p95 = Percentile(latencies_us, 0.95);
    const double p99 = Percentile(latencies_us, 0.99);
    const double avg = Mean(latencies_us);

    std::cout << "tokenizer=native_cpp_sentencepiece count=" << latencies_us.size() << " p50_us=" << p50
              << " p95_us=" << p95 << " p99_us=" << p99 << " avg_us=" << avg << '\n';

    if (!output_path.empty()) {
        std::ofstream out(output_path);
        out << "{\n"
            << "  \"tokenizer\": \"native_cpp_sentencepiece\",\n"
            << "  \"count\": " << latencies_us.size() << ",\n"
            << "  \"p50_us\": " << p50 << ",\n"
            << "  \"p95_us\": " << p95 << ",\n"
            << "  \"p99_us\": " << p99 << ",\n"
            << "  \"avg_us\": " << avg << "\n"
            << "}\n";
    }
    return 0;
}
