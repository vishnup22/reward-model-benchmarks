"""builds figures"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "experiments" / "raw"
FIGURES = ROOT / "experiments" / "figures"
TABLES = ROOT / "experiments" / "tables"

# color palette
COLOR = {
    "cpp_engine": "#0072B2",  # blue
    "hf_reference": "#E69F00",  # orange
    "fastapi": "#009E73",  # bluish green
    "torch_compile": "#D55E00",  # vermillion
    "naive": "#D55E00",  # vermillion
    "bucketed": "#009E73",  # bluish green
    "native_cpp": "#0072B2",  # blue
    "python": "#E69F00",  # orange
    "shared": "#0072B2",  # blue
    "multiinstance": "#D55E00",  # vermillion
}

LABEL = {
    "cpp_engine": "Native C++ Engine",
    "hf_reference": "HF eager (PyTorch)",
    "fastapi": "FastAPI",
    "torch_compile": "torch.compile",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fig1_main_latency() -> None:
    summary = load_json(TABLES / "repeated_trials_summary.json")
    systems = ["cpp_engine", "hf_reference", "fastapi", "torch_compile"]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, device, suffix in zip(axes, ["CPU", "GPU"], ["cpu", "cuda"]):
        means, los, his, colors, labels = [], [], [], [], []
        for system in systems:
            key = f"{system}_{suffix}"
            if key not in summary:
                continue
            p50 = summary[key]["p50_ms"]
            means.append(p50["mean"])
            los.append(p50["mean"] - p50["ci95_low"])
            his.append(p50["ci95_high"] - p50["mean"])
            colors.append(COLOR[system])
            labels.append(LABEL[system])

        x = np.arange(len(means))
        bars = ax.bar(x, means, yerr=[los, his], capsize=4, color=colors, width=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("p50 latency (ms)")
        ax.set_title(f"{device} (95% CI, n=3-5 independent runs)", fontsize=9)
        headroom = max(m + h for m, h in zip(means, his)) * 0.06
        for bar, mean, hi in zip(bars, means, his):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + hi + headroom, f"{mean:.0f}",
                     ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(0, max(m + h for m, h in zip(means, his)) * 1.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Reward-scoring p50 latency by system (lower is better)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "main_latency_comparison.png", dpi=180)
    plt.close(fig)


def fig2_batching_throughput() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, device, dirname in zip(axes, ["CPU", "GPU"], ["batching_cpu", "batching_gpu"]):
        batch_sizes = [1, 2, 4, 8]
        naive_throughput = []
        bucketed_throughput = []
        engine_name = "rlhfast_cpp_engine_cpu" if device == "CPU" else "rlhfast_cpp_engine_cuda"
        base = RAW / dirname
        for bs in batch_sizes:
            if bs == 1:
                data = load_json(base / f"{engine_name}_metrics.json")
                throughput = bs / (data["p50_ms"] / 1000.0)
                naive_throughput.append(throughput)
                bucketed_throughput.append(throughput)
            else:
                naive = load_json(base / f"{engine_name}_batch{bs}_naive_metrics.json")
                bucketed = load_json(base / f"{engine_name}_batch{bs}_bucketed_metrics.json")
                naive_throughput.append(bs / (naive["p50_ms"] / 1000.0))
                bucketed_throughput.append(bs / (bucketed["p50_ms"] / 1000.0))

        ax.plot(batch_sizes, naive_throughput, "o-", color=COLOR["naive"], label="naive (arrival-order)", linewidth=2)
        ax.plot(batch_sizes, bucketed_throughput, "o-", color=COLOR["bucketed"], label="length-bucketed", linewidth=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(batch_sizes)
        ax.set_xticklabels(batch_sizes)
        ax.set_xlabel("batch size")
        ax.set_ylabel("throughput (rows/sec)")
        ax.set_title(f"{device}", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Batching throughput: naive vs length-aware scheduling", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "batching_throughput.png", dpi=180)
    plt.close(fig)


def fig3_tokenizer_comparison() -> None:
    cpp = load_json(RAW / "tokenizer_bench_cpp.json")
    python = load_json(RAW / "tokenizer_bench_python.json")

    fig, ax = plt.subplots(figsize=(5, 4.2))
    metrics = ["p50_us", "avg_us"]
    metric_labels = ["p50", "mean"]
    x = np.arange(len(metrics))
    width = 0.35

    cpp_values = [cpp[m] for m in metrics]
    python_values = [python[m] for m in metrics]

    ax.bar(x - width / 2, cpp_values, width, color=COLOR["native_cpp"], label="native C++ SentencePiece")
    ax.bar(x + width / 2, python_values, width, color=COLOR["python"], label="Python AutoTokenizer")
    for i, (c, p) in enumerate(zip(cpp_values, python_values)):
        ax.text(i - width / 2, c, f"{c:.0f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + width / 2, p, f"{p:.0f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("latency (μs)")
    ax.set_title("Tokenizer-only latency: native vs Python", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(FIGURES / "tokenizer_comparison.png", dpi=180)
    plt.close(fig)


def fig4_concurrency() -> None:
    summary = load_json(TABLES / "repeated_concurrency_summary.json")
    concurrencies = [2, 4, 8]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, device, prefix in zip(axes, ["CPU", "GPU"], ["cpu::rlhfast_cpp_engine_cpu", "cuda::rlhfast_cpp_engine_cuda"]):
        for mode in ["shared", "multiinstance"]:
            xs, ys = [], []
            oom_x = None
            for c in concurrencies:
                key = f"{prefix}_concurrency{c}_{mode}"
                entry = summary.get(key, {})
                if entry.get("n_runs", 0) > 0:
                    xs.append(c)
                    ys.append(entry["throughput_rows_per_sec"]["mean"])
                elif entry.get("n_failures", 0) > 0:
                    oom_x = c
            label = "shared instance" if mode == "shared" else "multi-instance"
            ax.plot(xs, ys, "o-", color=COLOR[mode], label=label, linewidth=2)
            if oom_x is not None:
                ax.scatter([oom_x], [0], marker="x", s=80, color=COLOR[mode])
                ax.annotate("OOM", (oom_x, 0), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8, color=COLOR[mode])

        ax.set_xscale("log", base=2)
        ax.set_xticks(concurrencies)
        ax.set_xticklabels(concurrencies)
        ax.set_xlabel("concurrency")
        ax.set_ylabel("throughput (rows/sec)")
        ax.set_title(f"{device}", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=8, frameon=False)

    fig.suptitle("Concurrency: shared instance vs. independent instances (DeBERTa)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "concurrency_throughput.png", dpi=180)
    plt.close(fig)


def table_main_results() -> None:
    summary = load_json(TABLES / "repeated_trials_summary.json")
    rows = []
    for key, entry in summary.items():
        p50 = entry["p50_ms"]
        rows.append({
            "system": key,
            "n_runs": entry["n_runs"],
            "p50_mean_ms": round(p50["mean"], 2),
            "p50_ci95_low_ms": round(p50["ci95_low"], 2),
            "p50_ci95_high_ms": round(p50["ci95_high"], 2),
        })

    with (TABLES / "main_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (TABLES / "main_results.md").open("w", encoding="utf-8") as f:
        f.write("| system | n_runs | p50 mean (ms) | 95% CI |\n|---|---|---|---|\n")
        for row in rows:
            f.write(f"| {row['system']} | {row['n_runs']} | {row['p50_mean_ms']} | "
                    f"[{row['p50_ci95_low_ms']}, {row['p50_ci95_high_ms']}] |\n")


def table_batching_results() -> None:
    rows = []
    for device, dirname in [("CPU", "batching_cpu"), ("GPU", "batching_gpu")]:
        engine_name = "rlhfast_cpp_engine_cpu" if device == "CPU" else "rlhfast_cpp_engine_cuda"
        base = RAW / dirname
        for bs in [1, 2, 4, 8]:
            if bs == 1:
                data = load_json(base / f"{engine_name}_metrics.json")
                throughput = bs / (data["p50_ms"] / 1000.0)
                rows.append({"device": device, "batch_size": bs, "scheduling": "n/a", "throughput_rows_per_sec": round(throughput, 2)})
            else:
                for scheduling, fname_suffix in [("naive", "naive"), ("bucketed", "bucketed")]:
                    data = load_json(base / f"{engine_name}_batch{bs}_{fname_suffix}_metrics.json")
                    throughput = bs / (data["p50_ms"] / 1000.0)
                    rows.append({"device": device, "batch_size": bs, "scheduling": scheduling, "throughput_rows_per_sec": round(throughput, 2)})

    with (TABLES / "batching_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (TABLES / "batching_results.md").open("w", encoding="utf-8") as f:
        f.write("| device | batch size | scheduling | throughput (rows/sec) |\n|---|---|---|---|\n")
        for row in rows:
            f.write(f"| {row['device']} | {row['batch_size']} | {row['scheduling']} | {row['throughput_rows_per_sec']} |\n")


def table_ablation_results() -> None:
    cpp_tok = load_json(RAW / "tokenizer_bench_cpp.json")
    py_tok = load_json(RAW / "tokenizer_bench_python.json")
    rows = [
        {"ablation": "native tokenizer (C++ SentencePiece)", "metric": "p50_us", "value": cpp_tok["p50_us"]},
        {"ablation": "python tokenizer (AutoTokenizer)", "metric": "p50_us", "value": py_tok["p50_us"]},
        {"ablation": "native tokenizer (C++ SentencePiece)", "metric": "avg_us", "value": cpp_tok["avg_us"]},
        {"ablation": "python tokenizer (AutoTokenizer)", "metric": "avg_us", "value": py_tok["avg_us"]},
    ]
    with (TABLES / "ablation_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (TABLES / "ablation_results.md").open("w", encoding="utf-8") as f:
        f.write("| ablation | metric | value (μs) |\n|---|---|---|\n")
        for row in rows:
            f.write(f"| {row['ablation']} | {row['metric']} | {row['value']:.1f} |\n")
    print(
        "note: zero-copy/preallocation ablations showed no effect distinguishable "
        "from run-to-run process noise (docs/ablations_experiment.md) -- omitted "
        "from this table since there is no reliable effect size to report."
    )


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    fig1_main_latency()
    fig2_batching_throughput()
    fig3_tokenizer_comparison()
    fig4_concurrency()
    table_main_results()
    table_batching_results()
    table_ablation_results()

    print(f"wrote figures to {FIGURES}")
    print(f"wrote tables to {TABLES}")


if __name__ == "__main__":
    main()
