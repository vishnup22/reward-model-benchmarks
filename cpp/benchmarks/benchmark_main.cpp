// Benchmark driver for the C++ engine. Output format matches
// scripts/run/run_benchmarks.py so C++ and Python results are comparable.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "backends/onnx/onnx_reward_backend.h"
#include "benchmarks/dataset_csv.h"
#include "benchmarks/stats.h"
#include "core/engine.h"
#include "tokenization/sentencepiece_tokenizer.h"
#include "tokenization/wordpiece_tokenizer.h"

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
    std::string model = "deberta";  // "deberta" (SentencePiece) or "electra" (WordPiece)
    int concurrency = 1;
    bool multi_instance = false;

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
        } else if (arg == "--model") {
            model = next("--model");
        } else if (arg == "--concurrency") {
            concurrency = std::stoi(next("--concurrency"));
        } else if (arg == "--multi-instance") {
            multi_instance = true;
        }
    }
    if (model != "deberta" && model != "electra") {
        throw std::runtime_error("--model must be 'deberta' or 'electra'");
    }
    if (concurrency < 1) {
        throw std::runtime_error("--concurrency must be >= 1");
    }
    if (concurrency > 1 && (batch_size > 1 || zero_copy || preallocate)) {
        // concurrency measures throughput under concurrent single-request load on one
        // shared engine; batching is a separate axis (docs/batching_experiment.md), and
        // zero_copy/preallocation reuse mutable scratch buffers that aren't safe to
        // share across threads (see docs/concurrency_experiment.md).
        throw std::runtime_error("--concurrency > 1 is incompatible with --batch-size > 1, --zero-copy, --preallocate");
    }
    if (multi_instance && concurrency <= 1) {
        throw std::runtime_error("--multi-instance requires --concurrency > 1");
    }
    if (name == "rlhfast_cpp_engine_cpu" && use_cuda) {
        name = "rlhfast_cpp_engine_cuda";
    }
    if (model == "electra") {
        name += "_electra";
    }
    if (concurrency > 1) {
        name += "_concurrency" + std::to_string(concurrency);
        name += multi_instance ? "_multiinstance" : "_shared";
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
    if (model == "electra") {
        config.model_name = "OpenAssistant/reward-model-electra-large-discriminator";
        config.onnx_model_path = std::string{"models/artifacts/openassistant_electra_large_discriminator/model.onnx"};
    } else {
        config.model_name = "OpenAssistant/reward-model-deberta-v3-large-v2";
        config.onnx_model_path = std::string{"models/artifacts/openassistant_deberta_v3_large_v2/model.onnx"};
        config.spm_model_path = std::string{"models/artifacts/openassistant_deberta_v3_large_v2/spm.model"};
    }

    rlhfast::OnnxBackendConfig onnx_config{config.onnx_model_path.value(), config.model_name, use_cuda};
    onnx_config.enable_zero_copy = zero_copy;
    onnx_config.enable_preallocation = preallocate;

    auto make_tokenizer = [&]() -> std::unique_ptr<rlhfast::Tokenizer> {
        if (model == "electra") {
            rlhfast::WordPieceTokenizerConfig wp_config;
            wp_config.vocab_path = "models/artifacts/openassistant_electra_large_discriminator/vocab.txt";
            wp_config.do_lower_case = true;
            return std::make_unique<rlhfast::WordPieceTokenizer>(wp_config);
        }
        return std::make_unique<rlhfast::SentencePieceTokenizer>(
            rlhfast::SentencePieceTokenizerConfig{config.spm_model_path.value()});
    };
    // each call builds an independent tokenizer + ONNX Runtime session -- used to give
    // --multi-instance its own session per worker instead of sharing one.
    auto make_engine = [&]() {
        return rlhfast::RewardEngine(config, make_tokenizer(),
                                      std::make_unique<rlhfast::OnnxRewardBackend>(onnx_config));
    };

    auto engine = make_engine();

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

    std::vector<rlhfast::RewardResult> results;
    std::vector<rlhfast::RewardRequest> matched_requests;
    double throughput_rows_per_sec = -1.0;  // -1 = not measured (sequential/batched path)

    if (concurrency > 1) {
        // concurrent single-request load: N worker threads each repeatedly call
        // Score() (thread-safe here since zero_copy/preallocate are forced off above,
        // so no shared mutable scratch buffers are touched -- see
        // docs/concurrency_experiment.md). Default: all N threads share one engine/
        // session. --multi-instance instead gives each thread its own engine/session,
        // to test whether the shared-instance serialization bottleneck is a property
        // of sharing one ONNX Runtime session or of the hardware itself.
        std::vector<std::unique_ptr<rlhfast::RewardEngine>> instance_engines;
        if (multi_instance) {
            instance_engines.reserve(static_cast<std::size_t>(concurrency));
            for (int t = 0; t < concurrency; ++t) {
                instance_engines.push_back(std::make_unique<rlhfast::RewardEngine>(make_engine()));
                for (int i = 0; i < warmup_steps; ++i) {
                    instance_engines.back()->Score(requests[0]);
                }
            }
        } else {
            for (int i = 0; i < warmup_steps; ++i) {
                engine.Score(requests[0]);
            }
        }

        const std::size_t total_requests = static_cast<std::size_t>(num_trials) * requests.size();
        std::vector<std::vector<rlhfast::RewardResult>> per_thread_results(static_cast<std::size_t>(concurrency));
        std::vector<std::vector<rlhfast::RewardRequest>> per_thread_requests(static_cast<std::size_t>(concurrency));
        std::atomic<std::size_t> next_index{0};

        const auto start = std::chrono::steady_clock::now();
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(concurrency));
        for (int t = 0; t < concurrency; ++t) {
            workers.emplace_back([&, t]() {
                rlhfast::RewardEngine& worker_engine =
                    multi_instance ? *instance_engines[static_cast<std::size_t>(t)] : engine;
                auto& thread_results = per_thread_results[static_cast<std::size_t>(t)];
                auto& thread_requests = per_thread_requests[static_cast<std::size_t>(t)];
                while (true) {
                    const std::size_t index = next_index.fetch_add(1);
                    if (index >= total_requests) {
                        break;
                    }
                    const auto& request = requests[index % requests.size()];
                    thread_results.push_back(worker_engine.Score(request));
                    thread_requests.push_back(request);
                }
            });
        }
        for (auto& worker : workers) {
            worker.join();
        }
        const auto wall_seconds =
            std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::steady_clock::now() - start)
                .count();
        throughput_rows_per_sec = wall_seconds > 0.0 ? static_cast<double>(total_requests) / wall_seconds : 0.0;

        results.reserve(total_requests);
        matched_requests.reserve(total_requests);
        for (int t = 0; t < concurrency; ++t) {
            auto& thread_results = per_thread_results[static_cast<std::size_t>(t)];
            auto& thread_requests = per_thread_requests[static_cast<std::size_t>(t)];
            results.insert(results.end(), std::make_move_iterator(thread_results.begin()),
                            std::make_move_iterator(thread_results.end()));
            matched_requests.insert(matched_requests.end(), std::make_move_iterator(thread_requests.begin()),
                                     std::make_move_iterator(thread_requests.end()));
        }
    } else {
        std::vector<std::vector<rlhfast::RewardRequest>> batches;
        for (std::size_t i = 0; i < requests.size(); i += static_cast<std::size_t>(batch_size)) {
            const auto end = std::min(requests.size(), i + static_cast<std::size_t>(batch_size));
            batches.emplace_back(requests.begin() + static_cast<long>(i), requests.begin() + static_cast<long>(end));
        }

        for (int i = 0; i < warmup_steps; ++i) {
            engine.ScoreBatch(batches[0]);
        }

        results.reserve(static_cast<std::size_t>(num_trials) * requests.size());
        matched_requests.reserve(static_cast<std::size_t>(num_trials) * requests.size());
        for (int trial = 0; trial < num_trials; ++trial) {
            for (const auto& batch : batches) {
                auto batch_results = engine.ScoreBatch(batch);
                results.insert(results.end(), std::make_move_iterator(batch_results.begin()),
                                std::make_move_iterator(batch_results.end()));
                matched_requests.insert(matched_requests.end(), batch.begin(), batch.end());
            }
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
                     << "  \"avg_ms\": " << avg_ms << ",\n"
                     << "  \"concurrency\": " << concurrency << ",\n"
                     << "  \"throughput_rows_per_sec\": " << throughput_rows_per_sec << "\n"
                     << "}\n";
    }

    {
        std::ofstream raw_file(output_dir + "/" + name + "_raw.csv");
        raw_file << "prompt,response,reward,latency_ms,token_count,used_zero_copy,backend,model_name\n";
        for (std::size_t i = 0; i < results.size(); ++i) {
            const auto& request = matched_requests[i];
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
                    << "  \"concurrency\": " << concurrency << ",\n"
                    << "  \"multi_instance\": " << (multi_instance ? "true" : "false") << ",\n"
                    << "  \"onnxruntime_gpu_package\": " << (use_cuda ? "true" : "false") << "\n"
                    << "}\n";
    }

    std::cout << name << " batch_size=" << batch_size << " concurrency=" << concurrency
              << " count=" << results.size() << " avg_tokens=" << avg_tokens << " p50_ms=" << p50
              << " p95_ms=" << p95 << " p99_ms=" << p99 << " avg_ms=" << avg_ms;
    if (throughput_rows_per_sec >= 0.0) {
        std::cout << " throughput_rows_per_sec=" << throughput_rows_per_sec;
    }
    std::cout << '\n';
    return 0;
}
