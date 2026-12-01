"""
Lab 8 - Task 2: Post-training dynamic quantization of the baseline CNN.

Dynamic quantization stores weights as INT8 ahead of time and quantizes the
activations on the fly ("dynamically") at every forward pass, using the range
of the current input. No calibration data is needed.

Limitation investigated here: PyTorch 2.3 eager-mode `quantize_dynamic` only
has dynamic INT8 kernels for nn.Linear (and RNN/LSTM/GRU). Conv2d layers are
NOT converted. We demonstrate this explicitly by requesting nn.Conv2d too and
checking which module types actually change.

Outputs:
    checkpoints/baseline_dynamic_int8.pth
    results/dynamic_quantization_results.json
"""

import torch
import torch.nn as nn
from torch.ao.quantization import quantize_dynamic

from common import (CONFIG, RESULTS_DIR, count_parameters, dynamic_quantize,
                    environment_info, evaluate_accuracy, get_test_loader, load_model,
                    measure_torch_latency, sample_inputs, save_and_measure, save_json,
                    select_backend, set_seed)


def module_types(model):
    """Type of every layer; quantized Linear's internal _packed_params is hidden."""
    types = {}
    for name, module in model.named_modules():
        if not name or "_packed_params" in name:
            continue
        children = [c for n, c in module.named_children() if n != "_packed_params"]
        if not children:
            types[name] = type(module).__module__ + "." + type(module).__name__
    return types


def parameter_split(model):
    """How many float parameters live in Linear vs Conv2d layers."""
    linear = sum(p.numel() for m in model.modules() if isinstance(m, nn.Linear)
                 for p in m.parameters())
    conv = sum(p.numel() for m in model.modules() if isinstance(m, nn.Conv2d)
               for p in m.parameters())
    return linear, conv


def main():
    set_seed()
    backend = select_backend()
    print(f"Quantization backend: {backend} "
          f"(supported: {torch.backends.quantized.supported_engines})")

    model, architecture, checkpoint = load_model("baseline")
    test_loader = get_test_loader()
    images = sample_inputs()

    # --- FP32 reference --------------------------------------------------
    fp32_size = save_and_measure(model, "baseline_fp32.pth")
    fp32_accuracy = evaluate_accuracy(model, test_loader)
    fp32_latency = measure_torch_latency(model, images)
    linear_params, conv_params = parameter_split(model)

    # --- Investigation: does quantize_dynamic convert Conv2d? -----------
    probe = quantize_dynamic(model, {nn.Linear, nn.Conv2d}, dtype=torch.qint8)
    probe_types = module_types(probe)
    conv_converted = any("quantized" in probe_types[n] for n in probe_types
                         if n.startswith("features.") and "Conv" in probe_types[n])

    # --- Dynamic quantization (supported layers only) --------------------
    quantized = dynamic_quantize(model)
    types_after = module_types(quantized)
    print("Layer types after dynamic quantization:")
    for name, kind in types_after.items():
        print(f"  {name:14s} {kind}")

    q_size = save_and_measure(quantized, "baseline_dynamic_int8.pth")
    q_accuracy = evaluate_accuracy(quantized, test_loader)
    q_latency = measure_torch_latency(quantized, images)

    # Proof that inference really runs through the quantized Linear kernels.
    assert isinstance(quantized.classifier[1], torch.ao.nn.quantized.dynamic.Linear)
    with torch.no_grad():
        max_logit_diff = float((model(images) - quantized(images)).abs().max())
        agreement = float((model(images).argmax(1) == quantized(images).argmax(1)).float().mean())

    results = {
        "task": "Task 2 - post-training dynamic quantization",
        "backend": backend,
        "environment": environment_info(),
        "model": architecture,
        "checkpoint": str(checkpoint.relative_to(checkpoint.parents[2])).replace("\\", "/"),
        "quantized_module_types_requested": ["torch.nn.Linear"],
        "dtype": "torch.qint8 weights, activations quantized dynamically per batch",
        "layer_types_after_quantization": types_after,
        "conv2d_converted_when_requested": conv_converted,
        "limitation": (
            "PyTorch eager dynamic quantization has no dynamic Conv2d kernels; the three "
            "Conv2d layers remain FP32. Only the two nn.Linear layers are INT8. Because "
            f"{linear_params:,} of {linear_params + conv_params:,} parameters "
            f"({100 * linear_params / (linear_params + conv_params):.1f}%) are in Linear "
            "layers, the file still shrinks substantially, but convolution compute is unchanged."
        ),
        "parameters_total": count_parameters(model),
        "parameters_in_linear_layers_int8": linear_params,
        "parameters_in_conv_layers_fp32": conv_params,
        "fp32": {"test_accuracy": fp32_accuracy, "model_file": fp32_size, **fp32_latency},
        "dynamic_int8": {"test_accuracy": q_accuracy, "model_file": q_size, **q_latency},
        "comparison": {
            "accuracy_change_pp": (q_accuracy - fp32_accuracy) * 100,
            "size_reduction_percent": 100 * (1 - q_size["size_bytes"] / fp32_size["size_bytes"]),
            "compression_ratio": fp32_size["size_bytes"] / q_size["size_bytes"],
            "batch1_speedup": fp32_latency["latency_ms_batch1_median"] / q_latency["latency_ms_batch1_median"],
            "batch256_speedup": fp32_latency["latency_ms_per_image_batch256"] / q_latency["latency_ms_per_image_batch256"],
            "max_abs_logit_difference_256_images": max_logit_diff,
            "top1_prediction_agreement_256_images": agreement,
        },
    }
    save_json(results, RESULTS_DIR / "dynamic_quantization_results.json")

    print(f"\nConv2d converted when requested: {conv_converted}")
    print(f"FP32 : acc {fp32_accuracy:.4f}  size {fp32_size['size_mb']:.4f} MB  "
          f"lat {fp32_latency['latency_ms_batch1_median']:.3f} ms (b=1)  "
          f"{fp32_latency['latency_ms_per_image_batch256']:.4f} ms/img (b=256)")
    print(f"INT8D: acc {q_accuracy:.4f}  size {q_size['size_mb']:.4f} MB  "
          f"lat {q_latency['latency_ms_batch1_median']:.3f} ms (b=1)  "
          f"{q_latency['latency_ms_per_image_batch256']:.4f} ms/img (b=256)")


if __name__ == "__main__":
    main()
