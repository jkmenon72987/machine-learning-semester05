"""
Lab 8 - Final consolidated verification.

Checks that every deliverable exists, holds real values, and that earlier labs
are untouched. Writes results/verification_report.json and exits non-zero if
any check fails.
"""

import json
import subprocess
import sys

import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from common import LAB_DIR, PROJECT_ROOT, RESULTS_DIR

checks = []


def check(name, condition, detail=""):
    checks.append({"check": name, "passed": bool(condition), "detail": str(detail)})
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def load(name):
    return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))


def main():
    required = [
        "results/manual_quantization_results.csv", "results/manual_quantization_summary.json",
        "results/dynamic_quantization_results.json", "results/static_quantization_results.json",
        "results/calibration_indices.json", "results/onnx_validation.json",
        "results/final_comparison.csv", "results/final_comparison.json",
        "results/supplementary_variants.csv", "results/deployment_recommendations.csv",
        "exports/baseline.onnx", "project_milestone/metrics.json",
        "project_milestone/baseline_model/baseline_model.joblib",
        "project_milestone/data_pipeline/MANIFEST.json", "report.md", "README.md",
    ]
    for rel in required:
        path = LAB_DIR / rel
        check(f"exists {rel}", path.exists() and path.stat().st_size > 0)

    for plot in ["manual_quantization_error_vs_bits.png", "accuracy_vs_latency.png",
                 "accuracy_vs_size.png"]:
        image = mpimg.imread(LAB_DIR / "plots" / plot)
        check(f"plot opens {plot}", image.ndim == 3 and image.shape[0] > 100, image.shape)

    # Task 1
    manual = pd.read_csv(RESULTS_DIR / "manual_quantization_results.csv")
    check("Task 1: 3 bit widths x 2 granularities", len(manual) == 6
          and set(manual.bits) == {8, 4, 2} and set(manual.granularity) == {"per-tensor", "per-channel"})
    pt = manual[manual.granularity == "per-tensor"].sort_values("bits")
    check("Task 1: MSE grows as bits shrink", pt.mse.is_monotonic_decreasing, list(pt.mse))
    check("Task 1: INT8 matches torch.quantize_per_tensor",
          load("manual_quantization_summary.json")["int8_matches_torch_quantize_per_tensor"])

    # Task 2
    dyn = load("dynamic_quantization_results.json")
    check("Task 2: backend recorded", dyn["backend"] == "fbgemm", dyn["backend"])
    check("Task 2: Linear layers are dynamic INT8",
          all("quantized.dynamic" in dyn["layer_types_after_quantization"][layer]
              for layer in ("classifier.1", "classifier.3")))
    check("Task 2: Conv2d limitation documented", dyn["conv2d_converted_when_requested"] is False)

    # Task 3
    sta = load("static_quantization_results.json")
    calib = load("calibration_indices.json")
    check("Task 3: exactly 500 calibration images from training set",
          calib["num_images"] == 500 and len(set(calib["indices_into_full_training_set"])) == 500)
    check("Task 3: static model is INT8",
          sum("intrinsic.quantized" in v and "ConvReLU2d" in v
              for v in sta["quantized_layers"].values()) == 3,
          "3 quantized ConvReLU2d layers")
    check("Task 3: saved INT8 model reloads identically",
          sta["comparison"]["saved_state_dict_reload_identical"])

    # Task 4 (re-verified live, not just read from JSON)
    import onnx
    import onnxruntime as ort
    import torch
    from common import load_model, sample_inputs
    onnx_path = LAB_DIR / "exports" / "baseline.onnx"
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    model, _, _ = load_model("baseline")
    images = sample_inputs()[:64]
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        diff = float(np.abs(model(images).numpy() - session.run(None, {"input": images.numpy()})[0]).max())
    check("Task 4: ONNX loads, checker passes, max diff <= 1e-4 (live)", diff <= 1e-4, f"{diff:.3e}")
    check("Task 4: ONNX Runtime latency recorded",
          load("onnx_validation.json")["onnxruntime_latency"]["latency_ms_batch1_median"] > 0)

    # Task 5
    final = pd.read_csv(RESULTS_DIR / "final_comparison.csv")
    check("Task 5: seven variants, all measured", len(final) == 7 and (final.status == "measured").all())
    check("Task 5: no missing accuracy/latency/size",
          final[["test_accuracy", "size_mb", "latency_ms_batch1"]].notna().all().all())
    check("Task 5: four deployment platforms",
          set(pd.read_csv(RESULTS_DIR / "deployment_recommendations.csv").platform)
          == {"Cloud", "Edge", "Mobile", "TinyML"})

    # Task 6
    metrics = json.loads((LAB_DIR / "project_milestone" / "metrics.json").read_text())
    check("Task 6: metrics reproduce Lab 4 result", metrics["matches_lab04_result"],
          metrics["test_metrics"]["accuracy"])
    check("Task 6: pipeline snapshot identical to lab04", metrics["pipeline_snapshot_identical_to_lab04"])
    check("Task 6: saved model reload reproduces predictions", metrics["reload_reproduces_predictions"])

    # Report coverage
    report = (LAB_DIR / "report.md").read_text(encoding="utf-8").replace("-", " ")
    for heading in ["Student information", "Introduction", "Experimental environment",
                    "Dataset and preprocessing", "Manual quantization", "Dynamic quantization",
                    "Static quantization", "ONNX export", "Seven-variant comparison",
                    "Accuracy versus latency", "Accuracy versus size", "Deployment recommendations",
                    "Individual project milestone", "Limitations", "Conclusion"]:
        check(f"report section: {heading}", heading.replace("-", " ").lower() in report.lower())

    # Earlier labs untouched
    status = subprocess.run(["git", "status", "--porcelain", "--", "lab04", "lab06", "lab07"],
                            cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()
    check("Labs 4, 6, 7 unchanged (git status clean)", status == "", status or "clean")

    (RESULTS_DIR / "verification_report.json").write_text(json.dumps(checks, indent=4), encoding="utf-8")
    failed = [c for c in checks if not c["passed"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
