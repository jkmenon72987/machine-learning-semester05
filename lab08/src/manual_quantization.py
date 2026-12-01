"""
Lab 8 - Task 1: Manual symmetric quantization of one weight tensor.

Tensor: features.3.weight of the trained Lab 7 baseline (OversizedCNN),
the second convolution, shape [64 out, 32 in, 3, 3] = 18,432 weights.

Symmetric signed quantization with zero-point 0:
    qmax  = 2^(b-1) - 1          (127 for INT8, 7 for 4-bit, 1 for 2-bit)
    scale = max(|W|) / qmax      (the lab's max(abs(W))/127 for b = 8)
    q     = clip(round(W / scale), -qmax, qmax)
    W_hat = q * scale            (dequantization / reconstruction)

Per-tensor: one scale for the whole tensor.
Per-channel: one scale per output channel (dim 0).

Outputs:
    results/manual_quantization_results.csv   (error table)
    results/manual_quantization_samples.csv   (original / int / reconstructed values)
    results/manual_quantization_summary.json
    plots/manual_quantization_error_vs_bits.png
"""

import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from common import (CONFIG, PLOTS_DIR, RESULTS_DIR, evaluate_accuracy, get_test_loader,
                    load_model, save_json, set_seed)


def qmax_for_bits(bits):
    """Largest positive level of a signed symmetric b-bit integer grid."""
    return 2 ** (bits - 1) - 1


def symmetric_quantize(weights, bits, per_channel, channel_dim=0):
    """Quantize and dequantize `weights`; returns (q, scale, reconstructed)."""
    qmax = qmax_for_bits(bits)
    if per_channel:
        # max |W| for every output channel, broadcast back to the tensor shape.
        reduce_dims = [d for d in range(weights.dim()) if d != channel_dim]
        max_abs = weights.abs().amax(dim=reduce_dims, keepdim=True)
    else:
        max_abs = weights.abs().max()
    scale = max_abs / qmax
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)  # all-zero channel guard
    q = torch.clamp(torch.round(weights / scale), -qmax, qmax).to(torch.int8)
    reconstructed = q.float() * scale
    return q, scale, reconstructed


def error_metrics(original, reconstructed):
    error = original - reconstructed
    mse = float((error ** 2).mean())
    signal_power = float((original ** 2).mean())
    return {
        "mse": mse,
        "max_abs_error": float(error.abs().max()),
        "mean_abs_error": float(error.abs().mean()),
        "sqnr_db": float(10 * torch.log10(torch.tensor(signal_power / mse))) if mse > 0 else float("inf"),
    }


def main():
    set_seed()
    tensor_name = CONFIG["quantization"]["manual_tensor"]
    bit_widths = CONFIG["quantization"]["bit_widths"]

    model, architecture, checkpoint = load_model("baseline")
    weights = model.state_dict()[tensor_name].clone()
    print(f"Tensor {tensor_name} of {architecture}: shape {tuple(weights.shape)}, "
          f"{weights.numel()} values, max|W| = {weights.abs().max():.6f}")

    # Sanity check: the manual INT8 per-tensor result must equal PyTorch's own kernel.
    q8, scale8, recon8 = symmetric_quantize(weights, 8, per_channel=False)
    torch_q = torch.quantize_per_tensor(weights, float(scale8), 0, torch.qint8)
    torch_check = bool(torch.equal(torch_q.int_repr(), q8))
    print(f"Manual INT8 integers identical to torch.quantize_per_tensor: {torch_check}")

    test_loader = get_test_loader()
    baseline_accuracy = evaluate_accuracy(model, test_loader)
    print(f"FP32 baseline test accuracy: {baseline_accuracy:.4f}")

    rows, sample_rows = [], []
    for bits in bit_widths:
        for per_channel in (False, True):
            granularity = "per-channel" if per_channel else "per-tensor"
            q, scale, reconstructed = symmetric_quantize(weights, bits, per_channel)
            metrics = error_metrics(weights, reconstructed)

            # Impact on the model: swap only this tensor for its reconstruction.
            patched = copy.deepcopy(model)
            patched.state_dict()[tensor_name].copy_(reconstructed)
            accuracy = evaluate_accuracy(patched, test_loader)

            rows.append({
                "tensor": tensor_name,
                "bits": bits,
                "granularity": granularity,
                "qmax": qmax_for_bits(bits),
                "num_scales": scale.numel(),
                "scale_min": float(scale.min()),
                "scale_max": float(scale.max()),
                **metrics,
                "distinct_levels_used": int(q.unique().numel()),
                "fraction_zero_after_quant": float((q == 0).float().mean()),
                "test_accuracy_with_quantized_tensor": accuracy,
                "accuracy_change_pp": (accuracy - baseline_accuracy) * 100,
            })
            print(f"{bits}-bit {granularity:11s} MSE={metrics['mse']:.3e} "
                  f"max|err|={metrics['max_abs_error']:.4e} SQNR={metrics['sqnr_db']:.2f} dB "
                  f"acc={accuracy:.4f}")

            # First 8 weights of output channel 0, to show the actual values.
            flat_w = weights[0].flatten()[:8]
            flat_q = q[0].flatten()[:8]
            flat_r = reconstructed[0].flatten()[:8]
            for i in range(8):
                sample_rows.append({
                    "bits": bits, "granularity": granularity, "index": i,
                    "original": float(flat_w[i]), "quantized_int": int(flat_q[i]),
                    "reconstructed": float(flat_r[i]),
                    "abs_error": float((flat_w[i] - flat_r[i]).abs()),
                })

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_DIR / "manual_quantization_results.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(RESULTS_DIR / "manual_quantization_samples.csv", index=False)

    save_json({
        "tensor": tensor_name,
        "architecture": architecture,
        "checkpoint": str(checkpoint.name),
        "shape": list(weights.shape),
        "num_values": weights.numel(),
        "max_abs_weight": float(weights.abs().max()),
        "per_channel_dim": 0,
        "formula": "qmax = 2^(b-1)-1; scale = max|W|/qmax; q = clip(round(W/scale), -qmax, qmax); W_hat = q*scale; zero_point = 0",
        "int8_matches_torch_quantize_per_tensor": torch_check,
        "fp32_baseline_test_accuracy": baseline_accuracy,
        "results": rows,
    }, RESULTS_DIR / "manual_quantization_summary.json")
    print("Saved: lab08/results/manual_quantization_results.csv")

    # Plot: MSE vs bit width (log scale), per-tensor vs per-channel.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for granularity, marker in (("per-tensor", "o"), ("per-channel", "s")):
        subset = results[results.granularity == granularity].sort_values("bits")
        axes[0].plot(subset.bits, subset.mse, marker=marker, label=granularity)
        axes[1].plot(subset.bits, subset.max_abs_error, marker=marker, label=granularity)
    for axis, title in ((axes[0], "Reconstruction MSE"), (axes[1], "Max absolute error")):
        axis.set_yscale("log")
        axis.set_xticks(bit_widths)
        axis.set_xlabel("Bit width (signed, symmetric, zero-point 0)")
        axis.set_title(title)
        axis.grid(alpha=0.3, which="both")
        axis.legend()
    fig.suptitle(f"Manual quantization error vs bit width - {tensor_name} {tuple(weights.shape)}")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "manual_quantization_error_vs_bits.png", dpi=150)
    print("Saved: lab08/plots/manual_quantization_error_vs_bits.png")


if __name__ == "__main__":
    main()
