"""
Lab 8 - Task 5 plots, deployment recommendations and report tables.

Reads only measured results (results/final_comparison.csv etc.) and produces:
    plots/accuracy_vs_latency.png
    plots/accuracy_vs_size.png
    results/deployment_recommendations.csv
    results/report_tables.md   (markdown tables pasted into report.md)

Every number in the recommendation table is read from the measured CSV, not
typed by hand. The *choice* of variant per platform is an engineering
judgement explained in `REASONING` and in the report.
"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from common import PLOTS_DIR, RESULTS_DIR

# Platform -> (chosen variant, hardware constraints, reasoning).
RECOMMENDATIONS = [
    ("Cloud", "Pruned + quant",
     "Many x86 cores, GBs of RAM, batched requests; cost is driven by throughput and accuracy.",
     "Highest measured accuracy of all seven variants and about 2x the batched throughput of the "
     "FP32 baseline on FBGEMM. Size is irrelevant in the cloud, so the dense 1 MB file is fine."),
    ("Edge", "Pruned + quant",
     "ARM/x86 CPU (e.g. Raspberry Pi / industrial PC), 1-8 GB RAM, a few watts, single-image latency.",
     "Keeps teacher-level accuracy with a ~4x smaller file and lower batch-1 latency than FP32. INT8 "
     "arithmetic moves 4x less weight data, which lowers memory traffic and energy. On ARM it must "
     "be re-quantized with the qnnpack backend and re-benchmarked on the device."),
    ("Mobile", "Distilled + quant",
     "Phone CPU shared with other apps, battery, app-download size; usually batch 1.",
     "Smallest file (~0.1 MB, ~39x smaller than the baseline) and ~4x fewer MACs per image, which "
     "means less energy per prediction; costs ~2.5 pp accuracy. Caveat: in this PyTorch build at "
     "batch 1 the FP32 student was faster, because quant/dequant overhead dominates a tiny network; "
     "the mobile runtime (XNNPACK/qnnpack, ONNX Runtime Mobile) must be benchmarked on the phone."),
    ("TinyML", "Distilled + quant (conditional)",
     "Microcontroller, e.g. Cortex-M4/M7: 256-512 KB SRAM, 1-2 MB flash, no OS, no FBGEMM.",
     "The only variant whose INT8 weights (~90 KB) and peak INT8 activation (~12 KB) plausibly fit "
     "MCU flash/SRAM. The 1M-parameter teacher variants need ~1 MB of weights even as INT8 (dense) "
     "- too large for typical MCUs. Not verified: the PyTorch/FBGEMM model cannot run on an MCU "
     "and would have to be converted (e.g. to TFLite Micro / CMSIS-NN) and measured on hardware."),
]


def markdown_table(frame, columns, headers, formats):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, row in frame.iterrows():
        cells = []
        for column, fmt in zip(columns, formats):
            value = row[column]
            cells.append(fmt(value) if pd.notna(value) else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def scatter(ax, frame, x, label_offset):
    for _, row in frame.iterrows():
        marker = "s" if row["backend"] == "fbgemm" else "o"
        ax.scatter(row[x], row["test_accuracy"] * 100, s=70, marker=marker, zorder=3)
        # Labels of near-identical points go below the marker to avoid overlap.
        offset = (6, -13) if row["variant"] in ("Baseline", "Distilled student") else label_offset
        ax.annotate(row["variant"], (row[x], row["test_accuracy"] * 100),
                    textcoords="offset points", xytext=offset, fontsize=8)
    ax.set_ylabel("Test accuracy (%)")
    ax.grid(alpha=0.3, which="both")


def main():
    table = pd.read_csv(RESULTS_DIR / "final_comparison.csv")
    supplementary = pd.read_csv(RESULTS_DIR / "supplementary_variants.csv")

    # --- Accuracy vs latency (batch 1 and batch 256) ---------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    scatter(axes[0], table, "latency_ms_batch1", (5, 4))
    axes[0].set_xlabel("CPU latency, batch 1 (ms per image, 1 thread, median)")
    axes[0].set_title("Accuracy vs single-image latency")
    scatter(axes[1], table, "latency_ms_per_image_batch256", (5, 4))
    axes[1].set_xlabel("CPU time per image at batch 256 (ms, 1 thread)")
    axes[1].set_title("Accuracy vs batched latency (throughput)")
    fig.suptitle("Seven variants - circles: FP32 PyTorch, squares: INT8 (fbgemm)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "accuracy_vs_latency.png", dpi=150)
    plt.close(fig)

    # --- Accuracy vs size (file on disk, log scale) ----------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    scatter(ax, table, "size_mb", (6, 4))
    ax.set_xscale("log")
    ax.set_xlabel("Model file size on disk (MB, log scale)")
    ax.set_title("Accuracy vs model size - circles: FP32, squares: INT8 (fbgemm)")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "accuracy_vs_size.png", dpi=150)
    plt.close(fig)
    print("Saved: lab08/plots/accuracy_vs_latency.png, lab08/plots/accuracy_vs_size.png")

    # --- Deployment recommendations (numbers from measured CSV) ----------
    indexed = table.set_index("variant")
    rows = []
    for platform, variant, constraints, reasoning in RECOMMENDATIONS:
        measured = indexed.loc[variant.replace(" (conditional)", "")]
        rows.append({
            "platform": platform,
            "recommended_variant": variant,
            "test_accuracy": measured["test_accuracy"],
            "size_mb": measured["size_mb"],
            "latency_ms_batch1": measured["latency_ms_batch1"],
            "latency_ms_per_image_batch256": measured["latency_ms_per_image_batch256"],
            "macs_per_image": measured["macs_per_image"],
            "peak_activation_kb": measured["peak_activation_kb"],
            "hardware_constraints": constraints,
            "reasoning": reasoning,
        })
    recommendations = pd.DataFrame(rows)
    recommendations.to_csv(RESULTS_DIR / "deployment_recommendations.csv", index=False)
    print("Saved: lab08/results/deployment_recommendations.csv")

    # --- Markdown tables for the report ----------------------------------
    pct = lambda v: f"{v * 100:.2f}"            # noqa: E731
    f4 = lambda v: f"{v:.4f}"                   # noqa: E731
    f3 = lambda v: f"{v:.3f}"                   # noqa: E731
    integer = lambda v: f"{int(v):,}"           # noqa: E731
    text = lambda v: str(v)                     # noqa: E731
    sections = [
        "### Seven-variant comparison\n",
        markdown_table(
            table,
            ["variant", "architecture", "parameters", "macs_per_image", "weight_sparsity",
             "quantization", "backend", "test_accuracy", "size_mb", "compressed_size_mb",
             "latency_ms_batch1", "latency_ms_per_image_batch256"],
            ["Variant", "Architecture", "Params", "MACs/img", "Weight sparsity", "Quantization",
             "Backend", "Accuracy (%)", "File size (MB)", "zlib size (MB)",
             "Latency b=1 (ms)", "ms/img b=256"],
            [text, text, integer, integer, lambda v: f"{v * 100:.1f}%", text, text, pct, f4, f4,
             f3, f3]),
        "\n\n### Supplementary variants\n",
        markdown_table(
            supplementary,
            ["variant", "quantization", "backend", "test_accuracy", "size_mb",
             "latency_ms_batch1", "latency_ms_per_image_batch256"],
            ["Variant", "Quantization", "Backend", "Accuracy (%)", "File size (MB)",
             "Latency b=1 (ms)", "ms/img b=256"],
            [text, text, text, pct, f4, f3, f3]),
        "\n\n### Deployment recommendations\n",
        markdown_table(
            recommendations,
            ["platform", "recommended_variant", "test_accuracy", "size_mb", "latency_ms_batch1",
             "latency_ms_per_image_batch256", "peak_activation_kb"],
            ["Platform", "Variant", "Accuracy (%)", "Size (MB)", "Latency b=1 (ms)",
             "ms/img b=256", "Peak activation (KB)"],
            [text, text, pct, f4, f3, f3, lambda v: f"{v:.1f}"]),
    ]

    manual = pd.read_csv(RESULTS_DIR / "manual_quantization_results.csv")
    sections += [
        "\n\n### Manual quantization\n",
        markdown_table(
            manual,
            ["bits", "granularity", "qmax", "num_scales", "mse", "max_abs_error", "sqnr_db",
             "distinct_levels_used", "fraction_zero_after_quant",
             "test_accuracy_with_quantized_tensor"],
            ["Bits", "Granularity", "qmax", "#scales", "MSE", "Max abs error", "SQNR (dB)",
             "Levels used", "Zero fraction", "Accuracy (%)"],
            [text, text, text, text, lambda v: f"{v:.3e}", lambda v: f"{v:.3e}",
             lambda v: f"{v:.2f}", text, lambda v: f"{v * 100:.1f}%", pct]),
    ]
    static = json.loads((RESULTS_DIR / "static_quantization_results.json").read_text())
    sections += [
        "\n\n### Calibration ablation\n",
        markdown_table(pd.DataFrame(static["calibration_ablation"]),
                       ["calibration_data", "test_accuracy", "accuracy_change_vs_fp32_pp"],
                       ["Calibration data (500 images)", "Accuracy (%)", "Change vs FP32 (pp)"],
                       [text, pct, lambda v: f"{v:+.2f}"]),
    ]
    (RESULTS_DIR / "report_tables.md").write_text("\n".join(sections) + "\n", encoding="utf-8")
    print("Saved: lab08/results/report_tables.md")


if __name__ == "__main__":
    main()
