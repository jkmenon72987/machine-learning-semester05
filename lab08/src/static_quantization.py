"""
Lab 8 - Task 3: Post-training static quantization of the baseline CNN.

Workflow (PyTorch 2.3 eager mode, FBGEMM backend):
    1. Wrap the unchanged trained OversizedCNN with QuantStub / DeQuantStub.
    2. Fuse Conv+ReLU and Linear+ReLU (fewer quantize/requantize steps).
    3. Attach the default fbgemm qconfig:
         activations: HistogramObserver, per-tensor affine, quint8
         weights:     PerChannelMinMaxObserver, per-channel symmetric, qint8
    4. Calibrate: run exactly 500 random *training* images through the
       observers so they record activation ranges.
    5. Convert: replace modules with INT8 kernels (Conv, Linear, pooling...).
    6. Evaluate on the full 10,000-image test set.

Calibration ablation (evidence for "why the subset must represent real data"):
the same model is also calibrated on (a) 500 images of a single class and
(b) 500 Gaussian-noise images, and evaluated on the same test set.

Outputs:
    checkpoints/baseline_static_int8.pth
    results/static_quantization_results.json
    results/calibration_indices.json
"""

import warnings

import torch

from common import (CHECKPOINT_DIR, CONFIG, RESULTS_DIR, count_parameters, environment_info,
                    evaluate_accuracy, get_calibration_set, get_test_loader,
                    get_training_split, load_model, measure_torch_latency,
                    prepare_static, sample_inputs, save_and_measure, save_json,
                    select_backend, set_seed, static_quantize, tensor_loader)
from torch.ao.quantization import convert


def stack(dataset):
    images, labels = zip(*[dataset[i] for i in range(len(dataset))])
    return torch.stack(images), torch.tensor(labels)


def single_class_images(label=0, count=500):
    """500 training images of one class only (unrepresentative calibration)."""
    train = get_training_split()
    targets = train.dataset.targets[train.indices]
    positions = (targets == label).nonzero().flatten()[:count]
    picked = [train.dataset[int(train.indices[p])] for p in positions]
    return torch.stack([p[0] for p in picked])


def describe_qconfig(quantized_model):
    prepared = prepare_static(load_model("baseline")[0])
    qconfig = prepared.qconfig
    return {
        "activation_observer": str(qconfig.activation().__class__.__name__),
        "weight_observer": str(qconfig.weight().__class__.__name__),
        "activation_dtype": str(qconfig.activation().dtype),
        "weight_dtype": str(qconfig.weight().dtype),
        "weight_qscheme": str(qconfig.weight().qscheme),
        "activation_qscheme": str(qconfig.activation().qscheme),
    }


def main():
    set_seed()
    backend = select_backend()
    model, architecture, checkpoint = load_model("baseline")
    test_loader = get_test_loader()
    images = sample_inputs()

    fp32_accuracy = evaluate_accuracy(model, test_loader)
    fp32_size = save_and_measure(model, "baseline_fp32.pth")
    fp32_latency = measure_torch_latency(model, images)

    # --- Calibration set: exactly 500 random training images -------------
    calibration_set, calibration_indices = get_calibration_set()
    assert len(calibration_set) == CONFIG["quantization"]["calibration_images"] == 500
    calib_images, calib_labels = stack(calibration_set)
    class_counts = torch.bincount(calib_labels, minlength=10).tolist()
    save_json({"source": "Fashion-MNIST training split (Lab 7 55k train part, seed 42)",
               "seed": CONFIG["seed"], "num_images": len(calibration_indices),
               "indices_into_full_training_set": calibration_indices,
               "class_counts": class_counts},
              RESULTS_DIR / "calibration_indices.json")
    calibration_loader = tensor_loader(calib_images, calib_labels, batch_size=100)

    # --- Static quantization ---------------------------------------------
    quantized = static_quantize(model, calibration_loader)
    print(quantized)

    q_size = save_and_measure(quantized, "baseline_static_int8.pth")
    q_accuracy = evaluate_accuracy(quantized, test_loader)
    q_latency = measure_torch_latency(quantized, images)

    with torch.no_grad():
        agreement = float((model(images).argmax(1) == quantized(images).argmax(1)).float().mean())
        max_logit_diff = float((model(images) - quantized(images)).abs().max())

    # Reload check: the saved INT8 state_dict restores an identical model.
    # (The skeleton is converted without calibration, so PyTorch warns that
    # observers were not run; those placeholder qparams are then overwritten.)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = convert(prepare_static(model).eval(), inplace=False)
    reloaded.load_state_dict(torch.load(CHECKPOINT_DIR / "baseline_static_int8.pth"))
    with torch.no_grad():
        reload_identical = bool(torch.equal(reloaded(images), quantized(images)))

    # --- Calibration ablation --------------------------------------------
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    ablations = {
        "500 random training images (used)": calibration_loader,
        "500 training images of one class (T-shirt/top)": tensor_loader(single_class_images(0)),
        "500 Gaussian-noise images": tensor_loader(torch.randn(500, 1, 28, 28, generator=generator)),
        # Same 500 images but with the deployment preprocessing forgotten
        # (raw [0,1] pixels instead of normalized) -> wrong input range.
        "same 500 images, un-normalized pixels (preprocessing mismatch)": tensor_loader(
            calib_images * CONFIG["data"]["normalize_std"] + CONFIG["data"]["normalize_mean"]),
        "500 blank images (all background)": tensor_loader(
            torch.full((500, 1, 28, 28), -CONFIG["data"]["normalize_mean"] / CONFIG["data"]["normalize_std"])),
    }
    ablation_results = []
    for name, loader in ablations.items():
        accuracy = (q_accuracy if loader is calibration_loader
                    else evaluate_accuracy(static_quantize(model, loader), test_loader))
        ablation_results.append({"calibration_data": name, "test_accuracy": accuracy,
                                 "accuracy_change_vs_fp32_pp": (accuracy - fp32_accuracy) * 100})
        print(f"Calibration on {name:48s}: {accuracy:.4f}")

    results = {
        "task": "Task 3 - post-training static quantization",
        "backend": backend,
        "environment": environment_info(),
        "model": architecture,
        "checkpoint": "lab07/checkpoints/" + checkpoint.name,
        "parameters": count_parameters(model),
        "workflow": ["QuantStub/DeQuantStub wrapper (weights unchanged)",
                     "fuse Conv+ReLU x3, Linear+ReLU x1",
                     f"qconfig = get_default_qconfig('{backend}')",
                     "prepare (insert observers)",
                     "calibrate on 500 random training images",
                     "convert to INT8 modules"],
        "qconfig": describe_qconfig(quantized),
        "calibration": {"num_images": len(calibration_indices), "source": "training set",
                        "selection": "torch.randperm with seed 42 over the 55k training split",
                        "batch_size": 100, "class_counts": class_counts},
        "quantized_layers": {name: type(m).__module__ + "." + type(m).__name__
                             for name, m in quantized.named_modules()
                             if name and not list(m.children())},
        "fp32": {"test_accuracy": fp32_accuracy, "model_file": fp32_size, **fp32_latency},
        "static_int8": {"test_accuracy": q_accuracy, "model_file": q_size, **q_latency},
        "comparison": {
            "accuracy_change_pp": (q_accuracy - fp32_accuracy) * 100,
            "size_reduction_percent": 100 * (1 - q_size["size_bytes"] / fp32_size["size_bytes"]),
            "compression_ratio": fp32_size["size_bytes"] / q_size["size_bytes"],
            "batch1_speedup": fp32_latency["latency_ms_batch1_median"] / q_latency["latency_ms_batch1_median"],
            "batch256_speedup": fp32_latency["latency_ms_per_image_batch256"] / q_latency["latency_ms_per_image_batch256"],
            "top1_prediction_agreement_256_images": agreement,
            "max_abs_logit_difference_256_images": max_logit_diff,
            "saved_state_dict_reload_identical": reload_identical,
        },
        "calibration_ablation": ablation_results,
    }
    save_json(results, RESULTS_DIR / "static_quantization_results.json")

    print(f"\nFP32 : acc {fp32_accuracy:.4f}  size {fp32_size['size_mb']:.4f} MB  "
          f"lat {fp32_latency['latency_ms_batch1_median']:.3f} ms (b=1)  "
          f"{fp32_latency['latency_ms_per_image_batch256']:.4f} ms/img (b=256)")
    print(f"INT8S: acc {q_accuracy:.4f}  size {q_size['size_mb']:.4f} MB  "
          f"lat {q_latency['latency_ms_batch1_median']:.3f} ms (b=1)  "
          f"{q_latency['latency_ms_per_image_batch256']:.4f} ms/img (b=256)")
    print(f"Reload identical: {reload_identical}; class counts in calibration set: {class_counts}")


if __name__ == "__main__":
    main()
