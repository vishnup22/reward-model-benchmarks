// Benchmark driver for the C++ engine. Output format matches
// scripts/run/run_benchmarks.py so C++ and Python results are comparable.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "backends/onnx/onnx_reward_backend.h"
#include "benchmarks/dataset_csv.h"
#include "benchmarks/stats.h"
#include "core/engine.h"
#include "tokenization/sentencepiece_tokenizer.h"

namespace {

using rlhfast::bench::DatasetRow;
using rlhfast::bench::LoadDataset;
using rlhfast::bench::Mean;
using rlhfast::bench::Median;
using rlhfast::bench::Percentile;

std::string CsvEscape(const std::string& field) {
    if (field.find_first_of(",\"\n") == std::string::npos) {
        return field;
    }
    std::string escaped = "\"";
    for (const char c : field) {
        if (c == '"') {
            escaped += "\"\"";
        } else {
            escaped.push_back(c);
        }
    }
    escaped += "\"";
    return escaped;
}

}  // namespace

int main(int argc, char** argv) {
    bool use_cuda = false;
    std::string dataset_path = "python/benchmark_harness/sample_dataset.csv";
    std::string output_dir = "experiments/raw/encoder_deberta_v3_reference";
    std::string name = "rlhfast_cpp_engine_cpu";
    int num_trials = 5;
    int warmup_steps = 2;
    int batch_size = 1;
    bool bucket_batches = false;
    bool zero_copy = false;
    bool preallocate = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + flag);
            }
            return argv[++i];
        };
        if (arg == "--device") {
            use_cuda = (next("--device") == "cuda");
        } else if (arg == "--dataset") {
            dataset_path = next("--dataset");
        } else if (arg == "--output-dir") {
            output_dir = next("--output-dir");
        } else if (arg == "--name") {
            name = next("--name");
        } else if (arg == "--num-trials") {
            num_trials = std::stoi(next("--num-trials"));
        } else if (arg == "--warmup-steps") {
            warmup_steps = std::stoi(next("--warmup-steps"));
        } else if (arg == "--batch-size") {
            batch_size = std::stoi(next("--batch-size"));
        } else if (arg == "--bucket-batches") {
            bucket_batches = true;
        } else if (arg == "--zero-copy") {
            zero_copy = true;
        } else if (arg == "--preallocate") {
            preallocate = true;
        }
    }
    if (name == "rlhfast_cpp_engine_cpu" && use_cuda) {
        name = "rlhfast_cpp_engine_cuda";
    }
    if (batch_size < 1) {
        throw std::runtime_error("--batch-size must be >= 1");
    }
    if (batch_size > 1) {
        name += "_batch" + std::to_string(batch_size);
        name += bucket_batches ? "_bucketed" : "_naive";
    }
    if (zero_copy) {
        name += "_zerocopy";
    }
    if (preallocate) {
        name += "_prealloc";
    }

    rlhfast::EngineConfig config;
    config.enable_zero_copy = zero_copy;
    config.enable_preallocation = preallocate;
    config.backend_name = "onnx_runtime";
    config.model_name = "OpenAssistant/reward-model-deberta-v3-large-v2";
    config.onnx_model_path = std::string{"models/artifacts/openassistant_deberta_v3_large_v2/model.onnx"};
    config.spm_model_path = std::string{"models/artifacts/openassistant_deberta_v3_large_v2/spm.model"};

    rlhfast::OnnxBackendConfig onnx_config{config.onnx_model_path.value(), config.model_name, use_cuda};
    onnx_config.enable_zero_copy = zero_copy;
    onnx_config.enable_preallocation = preallocate;

    auto engine = rlhfast::RewardEngine(
        config,
        std::make_unique<rlhfast::SentencePieceTokenizer>(
            rlhfast::SentencePieceTokenizerConfig{config.spm_model_path.value()}),
        std::make_unique<rlhfast::OnnxRewardBackend>(onnx_config));

    auto dataset = LoadDataset(dataset_path);
    if (dataset.empty()) {
        std::cerr << "no rows loaded from " << dataset_path << '\n';
        return 2;
    }
    if (bucket_batches && batch_size > 1) {
        // group similar-length requests together so one long row doesn't
        // force padding on a whole batch of short ones
        std::stable_sort(dataset.begin(), dataset.end(),
                          [](const DatasetRow& a, const DatasetRow& b) { return a.token_count < b.token_count; });
    }

    std::vector<rlhfast::RewardRequest> requests;
    requests.reserve(dataset.size());
    for (const auto& row : dataset) {
        requests.push_back(rlhfast::RewardRequest{row.prompt, row.response, {{"source", row.source}}});
    }

    std::vector<std::vector<rlhfast::RewardRequest>> batches;
    for (std::size_t i = 0; i < requests.size(); i += static_cast<std::size_t>(batch_size)) {
        const auto end = std::min(requests.size(), i + static_cast<std::size_t>(batch_size));
        batches.emplace_back(requests.begin() + static_cast<long>(i), requests.begin() + static_cast<long>(end));
    }

    for (int i = 0; i < warmup_steps; ++i) {
        engine.ScoreBatch(batches[0]);
    }

    std::vector<rlhfast::RewardResult> results;
    results.reserve(static_cast<std::size_t>(num_trials) * requests.size());
    for (int trial = 0; trial < num_trials; ++trial) {
        for (const auto& batch : batches) {
            auto batch_results = engine.ScoreBatch(batch);
            results.insert(results.end(), std::make_move_iterator(batch_results.begin()),
                            std::make_move_iterator(batch_results.end()));
        }
    }

    std::vector<double> latencies_ms;
    std::vector<double> token_counts;
    latencies_ms.reserve(results.size());
    token_counts.reserve(results.size());
    for (const auto& result : results) {
        latencies_ms.push_back(static_cast<double>(result.latency_us.count()) / 1000.0);
        token_counts.push_back(static_cast<double>(result.token_count));
    }

    const double p50 = Median(latencies_ms);
    const double p95 = Percentile(latencies_ms, 0.95);
    const double p99 = Percentile(latencies_ms, 0.99);
    const double avg_ms = Mean(latencies_ms);
    const double avg_tokens = Mean(token_counts);

    std::filesystem::create_directories(output_dir);

    {
        std::ofstream metrics_file(output_dir + "/" + name + "_metrics.json");
        metrics_file << "{\n"
                     << "  \"count\": " << results.size() << ".0,\n"
                     << "  \"avg_tokens\": " << avg_tokens << ",\n"
                     << "  \"p50_ms\": " << p50 << ",\n"
                     << "  \"p95_ms\": " << p95 << ",\n"
                     << "  \"p99_ms\": " << p99 << ",\n"
                     << "  \"avg_ms\": " << avg_ms << "\n"
                     << "}\n";
    }

    {
        std::ofstream raw_file(output_dir + "/" + name + "_raw.csv");
        raw_file << "prompt,response,reward,latency_ms,token_count,used_zero_copy,backend,model_name\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& request = requests[i % requests.size()];
            const auto& result = results[i];
            const auto backend_it = result.debug.find("backend");
            const std::string backend_name = backend_it != result.debug.end() ? backend_it->second : "unknown";
            raw_file << CsvEscape(request.prompt) << ',' << CsvEscape(request.response) << ',' << result.reward
                      << ',' << latencies_ms[i] << ',' << result.token_count << ','
                      << (result.used_zero_copy ? "True" : "False") << ',' << backend_name << ','
                      << config.model_name << '\n';
        }
    }

    {
        std::ofstream config_file(output_dir + "/" + name + "_config.json");
        config_file << "{\n"
                    << "  \"name\": \"" << name << "\",\n"
                    << "  \"device\": \"" << (use_cuda ? "cuda" : "cpu") << "\",\n"
                    << "  \"backend_name\": \"onnx_runtime\",\n"
                    << "  \"model_name\": \"" << config.model_name << "\",\n"
                    << "  \"dataset_path\": \"" << dataset_path << "\",\n"
                    << "  \"num_trials\": " << num_trials << ",\n"
                    << "  \"warmup_steps\": " << warmup_steps << ",\n"
                    << "  \"batch_size\": " << batch_size << ",\n"
                    << "  \"bucket_batches\": " << (bucket_batches ? "true" : "false") << ",\n"
                    << "  \"zero_copy\": " << (zero_copy ? "true" : "false") << ",\n"
                    << "  \"preallocate\": " << (preallocate ? "true" : "false") << ",\n"
                    << "  \"onnxruntime_gpu_package\": " << (use_cuda ? "true" : "false") << "\n"
                    << "}\n";
    }

    std::cout << name << " batch_size=" << batch_size << " count=" << results.size()
              << " avg_tokens=" << avg_tokens << " p50_ms=" << p50 << " p95_ms=" << p95 << " p99_ms=" << p99
              << " avg_ms=" << avg_ms << '\n';
    return 0;
}
