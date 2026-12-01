"""
Lab 8 - Task 4: Export the FP32 baseline CNN to ONNX and validate it.

Steps:
    1. torch.onnx.export (opset 17, dynamic batch dimension)
    2. onnx.load + onnx.checker.check_model (graph validity)
    3. ONNX Runtime CPUExecutionProvider inference
    4. Numerical check: max |PyTorch - ONNX Runtime| <= 1e-4 on 64 real
       test images (plus a batch of 1), and argmax agreement
    5. Full test-set accuracy through ONNX Runtime
    6. Latency (same warm-up / repetition procedure as the PyTorch variants)

Outputs:
    exports/baseline.onnx
    results/onnx_validation.json

Run ONNX Runtime inference on your own batch:
    python lab08/src/export_onnx.py --infer-only
"""

import argparse
import copy
import os

import numpy as np
import torch
import torch.nn as nn

from common import (CONFIG, EXPORT_DIR, PROJECT_ROOT, RESULTS_DIR, environment_info,
                    get_test_loader, load_model, measure_latency, sample_inputs,
                    save_json, set_seed)

try:
    import onnx
    import onnxruntime as ort
except ImportError as error:  # pragma: no cover - dependency message
    raise SystemExit("Install the pinned versions: pip install onnx==1.16.1 onnxruntime==1.18.0") from error

ONNX_PATH = EXPORT_DIR / "baseline.onnx"


class MatrixAdaptiveAvgPool2d(nn.Module):
    """Exact ONNX-exportable replacement for AdaptiveAvgPool2d on a fixed input size.

    Why: torch.onnx.export (TorchScript exporter, PyTorch 2.3) refuses
    adaptive_avg_pool2d when the output size does not divide the input size.
    Here the feature map is 7x7 -> 4x4, whose PyTorch bins are
    rows/cols [0:2], [1:4], [3:6], [5:7] (overlapping, unequal sizes).
    Adaptive average pooling is linear and separable, so it equals
    P @ X @ P^T with a constant 4x7 averaging matrix P built from exactly those
    bins. No trained weights are touched.
    """

    def __init__(self, in_size, out_size):
        super().__init__()
        pool = torch.zeros(out_size, in_size)
        for i in range(out_size):
            start = (i * in_size) // out_size
            end = -((-(i + 1) * in_size) // out_size)  # ceil
            pool[i, start:end] = 1.0 / (end - start)
        self.register_buffer("pool", pool)

    def forward(self, x):
        return self.pool @ x @ self.pool.t()


def make_exportable(model):
    """Copy of the model with features.8 replaced by the exact matrix pooling."""
    exportable = copy.deepcopy(model).eval()
    assert isinstance(exportable.features[8], nn.AdaptiveAvgPool2d)
    exportable.features[8] = MatrixAdaptiveAvgPool2d(7, 4)
    with torch.no_grad():
        probe = torch.randn(32, 1, 28, 28)
        diff = float((exportable(probe) - model(probe)).abs().max())
    return exportable, diff


def export(model):
    dummy = torch.randn(1, 1, 28, 28)
    torch.onnx.export(
        model, dummy, str(ONNX_PATH),
        export_params=True,
        opset_version=CONFIG["onnx"]["opset"],
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )


def make_session():
    options = ort.SessionOptions()
    # Match the single-thread PyTorch benchmark for a fair comparison.
    options.intra_op_num_threads = CONFIG["benchmark"]["num_threads"]
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(ONNX_PATH), sess_options=options,
                                providers=["CPUExecutionProvider"])


def ort_accuracy(session):
    correct = total = 0
    for images, labels in get_test_loader():
        logits = session.run(None, {"input": images.numpy()})[0]
        correct += int((logits.argmax(1) == labels.numpy()).sum())
        total += labels.numel()
    return correct / total


def main(infer_only=False):
    set_seed()
    model, architecture, checkpoint = load_model("baseline")

    # Original model is the reference for every comparison below.
    exportable, pool_diff = make_exportable(model)
    print(f"Max |original - exportable| in PyTorch (pooling rewrite): {pool_diff:.3e}")
    if not infer_only:
        export(exportable)
        print(f"Exported: {ONNX_PATH.relative_to(PROJECT_ROOT)}")

    onnx_model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(onnx_model)
    print("onnx.checker.check_model: passed")

    session = make_session()
    images = sample_inputs()
    tolerance = CONFIG["onnx"]["tolerance"]
    verify = images[:CONFIG["onnx"]["verification_batch_size"]]

    with torch.no_grad():
        torch_out = model(verify).numpy()
        torch_single = model(verify[:1]).numpy()
    onnx_out = session.run(None, {"input": verify.numpy()})[0]
    onnx_single = session.run(None, {"input": verify[:1].numpy()})[0]

    max_diff = float(np.abs(torch_out - onnx_out).max())
    max_diff_single = float(np.abs(torch_single - onnx_single).max())
    allclose = bool(np.allclose(torch_out, onnx_out, rtol=0, atol=tolerance))
    argmax_agree = float((torch_out.argmax(1) == onnx_out.argmax(1)).mean())
    passed = max(max_diff, max_diff_single) <= tolerance and allclose
    print(f"Max |PyTorch - ORT| (batch {len(verify)}): {max_diff:.3e}; batch 1: {max_diff_single:.3e}; "
          f"tolerance {tolerance:g} -> {'PASS' if passed else 'FAIL'}")
    print("Predicted classes (ORT):", onnx_out.argmax(1)[:16].tolist())

    if infer_only:
        return

    accuracy = ort_accuracy(session)
    ort_latency = measure_latency(lambda x: session.run(None, {"input": x}),
                                  images[:1].numpy(), images.numpy())
    torch_latency = measure_latency(model, images[:1], images)
    print(f"ORT accuracy {accuracy:.4f}; ORT latency {ort_latency['latency_ms_batch1_median']:.3f} ms (b=1), "
          f"{ort_latency['latency_ms_per_image_batch256']:.4f} ms/img (b=256); "
          f"PyTorch {torch_latency['latency_ms_batch1_median']:.3f} ms (b=1)")

    save_json({
        "task": "Task 4 - ONNX export and validation",
        "environment": {**environment_info(), "onnx": onnx.__version__,
                        "onnxruntime": ort.__version__,
                        "ort_providers": session.get_providers()},
        "model": architecture,
        "checkpoint": "lab07/checkpoints/" + checkpoint.name,
        "onnx_file": "lab08/exports/baseline.onnx",
        "onnx_file_size_bytes": os.path.getsize(ONNX_PATH),
        "onnx_file_size_mb": os.path.getsize(ONNX_PATH) / 1024 ** 2,
        "opset": CONFIG["onnx"]["opset"],
        "ir_version": onnx_model.ir_version,
        "graph_nodes": [node.op_type for node in onnx_model.graph.node],
        "export_issue": ("torch.onnx.export failed on AdaptiveAvgPool2d((4,4)) with a 7x7 input "
                         "('output size that are not factor of input size'). features.8 was replaced, "
                         "for export only, by an exact constant-matrix average pooling (P @ X @ P^T). "
                         "Weights unchanged; input spatial size fixed at 28x28, batch is dynamic."),
        "pytorch_pooling_rewrite_max_abs_difference": pool_diff,
        "reference_for_comparison": "original unmodified OversizedCNN (AdaptiveAvgPool2d)",
        "checker_passed": True,
        "verification_inputs": f"{len(verify)} real Fashion-MNIST test images (+ batch of 1)",
        "tolerance": tolerance,
        "max_abs_difference": max_diff,
        "max_abs_difference_batch1": max_diff_single,
        "mean_abs_difference": float(np.abs(torch_out - onnx_out).mean()),
        "argmax_agreement": argmax_agree,
        "numerical_verification_passed": passed,
        "onnxruntime_test_accuracy": accuracy,
        "onnxruntime_latency": ort_latency,
        "pytorch_fp32_latency_same_procedure": torch_latency,
    }, RESULTS_DIR / "onnx_validation.json")

    if not passed:
        raise SystemExit("ONNX numerical verification FAILED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--infer-only", action="store_true",
                        help="skip export; load exports/baseline.onnx and run ONNX Runtime inference")
    main(parser.parse_args().infer_only)
