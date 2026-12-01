"""
Lab 8 - Task 5: Combine pruning / distillation with quantization and compare.

Seven required variants (all from existing Lab 7 checkpoints, no retraining):
    1. Baseline            OversizedCNN FP32        teacher_baseline.pth
    2. Pruned              OversizedCNN FP32        global_pruning_95.pth (95% global sparsity)
    3. Distilled           StudentCNN FP32          student_distilled.pth
    4. Dynamic quant       Baseline + dynamic INT8 (Linear layers only)
    5. Static quant        Baseline + static INT8  (all Conv/Linear)
    6. Pruned + quant      Pruned  + static INT8
    7. Distilled + quant   Distilled + static INT8
Supplementary (not part of the required seven): pruned + dynamic,
distilled + dynamic, and the FP32 baseline running in ONNX Runtime.

Identical procedure for every variant:
    * accuracy on the full 10,000-image Fashion-MNIST test set
    * size = bytes of the saved state_dict file on disk (plus zlib size)
    * latency: 1 CPU thread, 20 warm-up + 200 timed batch-1 runs (median),
      and per-image time for a batch of 256; repeated 3x, median taken
    * static quantization calibrated on the same 500 random training images

Outputs:
    results/final_comparison.csv / .json
    results/supplementary_variants.csv
    checkpoints/*.pth for each quantized variant
"""

import statistics

import pandas as pd
import torch
import torch.nn as nn

from common import (CONFIG, EXPORT_DIR, RESULTS_DIR, count_parameters, dynamic_quantize,
                    environment_info, evaluate_accuracy, get_calibration_set,
                    get_test_loader, load_model, measure_latency, peak_activation_elements, count_macs,
                    sample_inputs, save_and_measure, save_json, select_backend, set_seed,
                    static_quantize, tensor_loader, weight_sparsity)

REPEATS = 3


def quantized_weight_sparsity(model):
    """Fraction of zero integer weights inside quantized Conv/Linear modules."""
    total = zeros = 0
    for module in model.modules():
        weight_fn = getattr(module, "weight", None)
        if callable(weight_fn):  # quantized modules expose weight() as a method
            w = weight_fn()
            if w.is_quantized:
                w = w.int_repr()
                total += w.numel()
                zeros += int((w == 0).sum())
        elif isinstance(module, (nn.Conv2d, nn.Linear)):  # FP32 layers left by dynamic quant
            total += module.weight.numel()
            zeros += int((module.weight == 0).sum())
    return zeros / total if total else 0.0


def robust_latency(run_fn, images):
    runs = [measure_latency(run_fn, images[:1], images) for _ in range(REPEATS)]
    return {
        "latency_ms_batch1": statistics.median(r["latency_ms_batch1_median"] for r in runs),
        "latency_ms_batch1_p95": statistics.median(r["latency_ms_batch1_p95"] for r in runs),
        "latency_ms_per_image_batch256": statistics.median(r["latency_ms_per_image_batch256"] for r in runs),
    }


def benchmark(name, model, float_model, architecture, method, backend, filename,
              test_loader, images, required=True, note=""):
    print(f"\n--- {name} ---")
    file_info = save_and_measure(model, filename)
    accuracy = evaluate_accuracy(model, test_loader)
    latency = robust_latency(model, images)
    peak = peak_activation_elements(float_model)
    is_quantized = method != "none (FP32)"
    row = {
        "variant": name,
        "required": required,
        "architecture": architecture,
        "parameters": count_parameters(float_model),
        "macs_per_image": count_macs(float_model),
        # For quantized models: share of INT8 weights equal to 0 (rounding can add zeros).
        "weight_sparsity": quantized_weight_sparsity(model) if is_quantized else weight_sparsity(model),
        "quantization": method,
        "backend": backend,
        "test_accuracy": accuracy,
        "size_mb": file_info["size_mb"],
        "compressed_size_mb": file_info["compressed_size_mb"],
        "size_bytes": file_info["size_bytes"],
        **latency,
        "peak_activation_kb": peak * (1 if method.startswith("static") else 4) / 1024,
        "model_file": file_info["path"],
        "status": "measured",
        "notes": note,
    }
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
           if k in ("test_accuracy", "size_mb", "compressed_size_mb", "latency_ms_batch1",
                    "latency_ms_per_image_batch256", "weight_sparsity")})
    return row


def main():
    set_seed()
    backend = select_backend()
    test_loader = get_test_loader()
    images = sample_inputs()

    calibration_set, _ = get_calibration_set()
    calib = torch.stack([calibration_set[i][0] for i in range(len(calibration_set))])
    calibration_loader = tensor_loader(calib, batch_size=100)

    baseline, base_arch, _ = load_model("baseline")
    pruned, pruned_arch, _ = load_model("pruned")
    distilled, dist_arch, _ = load_model("distilled")

    fp32 = "none (FP32)"
    dyn = "dynamic INT8 (Linear only; Conv2d stays FP32)"
    sta = "static INT8 (Conv+Linear, 500-image calibration)"
    rows = [
        benchmark("Baseline", baseline, baseline, base_arch, fp32, "PyTorch FP32",
                  "variant_baseline_fp32.pth", test_loader, images),
        benchmark("Pruned (95% global)", pruned, pruned, pruned_arch, fp32, "PyTorch FP32",
                  "variant_pruned95_fp32.pth", test_loader, images,
                  note="zeros stored densely; dense kernels do not skip zeros"),
        benchmark("Distilled student", distilled, distilled, dist_arch, fp32, "PyTorch FP32",
                  "variant_distilled_fp32.pth", test_loader, images),
        benchmark("Dynamic quant", dynamic_quantize(baseline), baseline, base_arch, dyn, backend,
                  "variant_baseline_dynamic_int8.pth", test_loader, images),
        benchmark("Static quant", static_quantize(baseline, calibration_loader), baseline,
                  base_arch, sta, backend, "variant_baseline_static_int8.pth", test_loader, images),
        benchmark("Pruned + quant", static_quantize(pruned, calibration_loader), pruned,
                  pruned_arch, sta, backend, "variant_pruned95_static_int8.pth", test_loader, images,
                  note="sparsity survives INT8 rounding but is stored densely"),
        benchmark("Distilled + quant", static_quantize(distilled, calibration_loader), distilled,
                  dist_arch, sta, backend, "variant_distilled_static_int8.pth", test_loader, images),
    ]

    supplementary = [
        benchmark("Pruned + dynamic quant", dynamic_quantize(pruned), pruned, pruned_arch, dyn,
                  backend, "variant_pruned95_dynamic_int8.pth", test_loader, images, required=False),
        benchmark("Distilled + dynamic quant", dynamic_quantize(distilled), distilled, dist_arch,
                  dyn, backend, "variant_distilled_dynamic_int8.pth", test_loader, images,
                  required=False),
    ]

    # Baseline FP32 in ONNX Runtime (same measurement procedure).
    onnx_path = EXPORT_DIR / "baseline.onnx"
    try:
        import onnxruntime as ort
        if not onnx_path.exists():
            raise FileNotFoundError("run export_onnx.py first")
        options = ort.SessionOptions()
        options.intra_op_num_threads = CONFIG["benchmark"]["num_threads"]
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])
        run = lambda x: session.run(None, {"input": x})  # noqa: E731
        correct = sum(int((run(x.numpy())[0].argmax(1) == y.numpy()).sum()) for x, y in test_loader)
        latency = robust_latency(run, images.numpy())
        size = onnx_path.stat().st_size
        supplementary.append({
            "variant": "Baseline (ONNX Runtime)", "required": False, "architecture": base_arch,
            "parameters": count_parameters(baseline), "macs_per_image": count_macs(baseline),
            "weight_sparsity": weight_sparsity(baseline),
            "quantization": fp32, "backend": f"ONNX Runtime {ort.__version__} CPU",
            "test_accuracy": correct / len(test_loader.dataset), "size_mb": size / 1024 ** 2,
            "compressed_size_mb": None, "size_bytes": size, **latency,
            "peak_activation_kb": peak_activation_elements(baseline) * 4 / 1024,
            "model_file": "lab08/exports/baseline.onnx", "status": "measured",
            "notes": "same FP32 weights, different runtime",
        })
    except (ImportError, FileNotFoundError) as error:
        supplementary.append({"variant": "Baseline (ONNX Runtime)", "required": False,
                              "status": f"not measured: {error}"})

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "final_comparison.csv", index=False)
    pd.DataFrame(supplementary).to_csv(RESULTS_DIR / "supplementary_variants.csv", index=False)
    save_json({
        "task": "Task 5 - seven-variant comparison",
        "backend": backend,
        "environment": environment_info(),
        "procedure": {
            "accuracy": "full Fashion-MNIST test set (10,000 images), same normalization",
            "size": "bytes of saved state_dict on disk; compressed = zlib level 9 of the same file",
            "latency": (f"{CONFIG['benchmark']['num_threads']} CPU thread, "
                        f"{CONFIG['benchmark']['warmup_iterations']} warm-up + "
                        f"{CONFIG['benchmark']['timed_iterations']} timed batch-1 runs (median); "
                        f"batch-256 per-image time; median of {REPEATS} repeats"),
            "calibration": "same 500 random training images (seed 42) for every static variant",
            "peak_activation_kb": "largest single intermediate tensor for one image (fp32=4 B, int8=1 B)",
        },
        "variants": rows,
        "supplementary": supplementary,
    }, RESULTS_DIR / "final_comparison.json")

    print("\n" + table[["variant", "test_accuracy", "size_mb", "latency_ms_batch1",
                        "latency_ms_per_image_batch256"]].to_string(index=False))


if __name__ == "__main__":
    main()
