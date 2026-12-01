# Lab 8: Quantization and Export — Report

## 1. Student information

| | |
|---|---|
| Student name | Jishnu Krishna Menon |
| Student ID | 72987 |
| University | Vistula University |
| Course | Bachelor of Engineering in Artificial Intelligence |
| Subject | Machine Learning |
| Laboratory | Lab 8 – Quantization and Export |

## 2. Introduction

A trained neural network is usually stored and executed in 32-bit floating point (FP32). For deployment this is often wasteful: every weight takes 4 bytes, and FP32 arithmetic moves a lot of data through memory. **Quantization** replaces FP32 values with low-precision integers (here mostly INT8, 1 byte), which makes the model smaller and — when the hardware has integer kernels — faster and more energy-efficient, at the cost of a small numerical error. **Export** to a framework-independent format (ONNX) lets the same model run in optimized runtimes outside PyTorch.

This lab (Reddi, *Machine Learning Systems*, Ch. 10: §10.3–10.5, §10.8) studies these techniques on the Fashion-MNIST CNNs trained in Lab 7:

1. manual symmetric quantization of a single weight tensor at 8, 4 and 2 bits;
2. post-training dynamic quantization;
3. post-training static quantization with 500 calibration images;
4. ONNX export, numerical validation and ONNX Runtime inference;
5. combining pruning and distillation (Lab 7) with quantization, and choosing deployment variants;
6. the individual project milestone (Lab 4 pipeline, trained baseline, `metrics.json`).

No network was retrained: every experiment reuses existing Lab 7 checkpoints.

### Key terms

| Term | Meaning |
|---|---|
| **Quantization** | Mapping real values to a small set of integers: `q = clip(round(x / scale) + zero_point, qmin, qmax)`. |
| **Dequantization** | Mapping integers back to approximate real values: `x̂ = (q − zero_point) · scale`. The difference `x − x̂` is the quantization error. |
| **Symmetric quantization** | The integer grid is centred on zero (`zero_point = 0`) and uses `±qmax`, with `scale = max|x| / qmax`. Simple and cheap; suits weights, which are roughly zero-centred. (Asymmetric/affine quantization adds a non-zero `zero_point` to fit ranges such as post-ReLU activations, which are all ≥ 0.) |
| **Per-tensor quantization** | One `scale` for the whole tensor. A single large weight anywhere stretches the grid for all values. |
| **Per-channel quantization** | One `scale` per output channel (filter). Each filter uses its own range, so small-valued filters get a finer grid. |
| **Dynamic quantization** | Weights are converted to INT8 ahead of time; activations are quantized *at run time* from the range of each incoming batch. No calibration data needed. |
| **Static quantization** | Both weights and activations use INT8 with *fixed* activation scales/zero-points chosen beforehand by running calibration data through observers. The whole network can then run in integer kernels. |
| **ONNX export** | Tracing the PyTorch model into an Open Neural Network Exchange graph (standard operators + weights) that other runtimes, such as ONNX Runtime, can execute. |

## 3. Experimental environment

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26200), 64-bit |
| CPU | AMD64 Family 23 Model 160 (AMD, x86-64); CPU only, CUDA not available |
| Python | 3.11.8 (project `.venv`) |
| PyTorch / torchvision | 2.3.1+cpu / 0.18.1 (unchanged) |
| ONNX / ONNX Runtime | 1.16.1 / 1.18.0 (already installed and pinned in `requirements.txt`) |
| Other | numpy 1.26.4, pandas 2.2.2, matplotlib 3.9.0, scikit-learn 1.5.0 |
| Quantized engines available | `none, onednn, x86, fbgemm` (**qnnpack is not compiled into this build**) |
| **Backend used** | **fbgemm** — the manual prescribes fbgemm for Intel/AMD; it was verified to be present, and every script sets `torch.backends.quantized.engine = "fbgemm"` explicitly (the PyTorch 2.3 default is `x86`). |
| Seed | 42 (Python, NumPy, PyTorch, data split, calibration sampling) |

**Measurement procedure (identical for every model):**

- *Accuracy*: the full 10,000-image Fashion-MNIST test set.
- *Size*: bytes of the saved `state_dict` file on disk (not estimated from parameter counts). A zlib-compressed size of the same file is also reported because pruned zeros compress well.
- *Latency*: 1 CPU thread (stable numbers, comparable to a small edge core), 20 warm-up runs, then 200 timed single-image runs (median reported) and the per-image time of a 256-image batch (throughput). Inputs are real test images. In the seven-variant benchmark this was repeated 3 times and the median taken.

## 4. Dataset and preprocessing

- **Fashion-MNIST**: 28×28 grey-scale images, 10 clothing classes; 60,000 training and 10,000 test images. The existing local copy in `data/FashionMNIST` was used (no download).
- **Preprocessing** (identical to Lab 7): `ToTensor()` → `Normalize(mean=0.2860, std=0.3530)`.
- **Split**: the Lab 7 split was reproduced exactly (`random_split` 55,000 / 5,000 with seed 42). Calibration images were drawn only from the 55,000-image training part; the test set was used only for evaluation.

**Models reused from Lab 7** (all loaded with `strict=True` into the original classes imported from `lab07/src/models.py`):

| Variant source | Architecture | Parameters | Checkpoint | Lab 7 accuracy | Re-measured here |
|---|---|---|---|---|---|
| Baseline (teacher) | OversizedCNN (3 conv + 2 linear) | 1,015,114 | `lab07/checkpoints/teacher_baseline.pth` | 90.60% | **90.60%** |
| 95% global magnitude pruning | OversizedCNN | 1,015,114 (95.0% zeros) | `lab07/checkpoints/global_pruning_95.pth` | 91.03% | **91.03%** |
| Distilled student | StudentCNN | 89,546 | `lab07/checkpoints/student_distilled.pth` | 88.10% | **88.10%** |

All three checkpoints were compatible and reproduced their Lab 7 accuracies exactly.

## 5. Manual quantization methodology and results (Task 1)

**Script:** `src/manual_quantization.py` · **Results:** `results/manual_quantization_results.csv`, `results/manual_quantization_samples.csv` · **Plot:** `plots/manual_quantization_error_vs_bits.png`

**Tensor:** `features.3.weight` of the trained baseline — the second convolution, shape `[64, 32, 3, 3]` (18,432 weights), `max|W| = 0.4807`.

**Formula** (signed, symmetric, zero-point 0). The manual gives `scale = max(|W|)/127` for INT8; for other bit widths `b` the 127 is replaced by the largest symmetric level of a signed `b`-bit integer:

```
qmax  = 2^(b-1) − 1           → 127 (8-bit), 7 (4-bit), 1 (2-bit)
scale = max(|W|) / qmax       (per tensor, or per output channel = dim 0)
q     = clip(round(W / scale), −qmax, +qmax)      (stored as int8)
Ŵ     = q · scale             (dequantization / reconstruction)
```

For 2 bits the symmetric grid is `{−1, 0, +1}` (ternary); the fourth code `−2` is left unused to keep the grid symmetric.

**Sanity check:** the manual INT8 per-tensor integers were *identical* to PyTorch's own `torch.quantize_per_tensor(W, scale, 0, torch.qint8)`.

To show what the error means for the model, each reconstructed tensor was also put back into the network (all other layers FP32) and the test accuracy measured.

| Bits | Granularity | qmax | #scales | MSE | Max abs error | SQNR (dB) | Levels used | Zero fraction | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | per-tensor | 127 | 1 | 1.190e-06 | 1.893e-03 | 35.41 | 162 | 2.4% | 90.62 |
| 8 | per-channel | 127 | 64 | 2.982e-07 | 1.873e-03 | 41.42 | 252 | 1.2% | 90.61 |
| 4 | per-tensor | 7 | 1 | 3.975e-04 | 3.434e-02 | 10.17 | 13 | 43.3% | 90.43 |
| 4 | per-channel | 7 | 64 | 1.005e-04 | 3.433e-02 | 16.15 | 15 | 21.1% | 90.64 |
| 2 | per-tensor | 1 | 1 | 3.989e-03 | 2.402e-01 | 0.16 | 3 | 99.7% | 41.24 |
| 2 | per-channel | 1 | 64 | 2.955e-03 | 2.365e-01 | 1.46 | 3 | 91.1% | 68.26 |

(SQNR = signal-to-quantization-noise ratio, `10·log10(mean(W²)/MSE)`. FP32 baseline accuracy: 90.60%.)

![Manual quantization error vs bit width](plots/manual_quantization_error_vs_bits.png)

**Analysis.**

- *Why lower bit widths increase error.* With `b` bits the same range `[−max|W|, +max|W|]` is cut into `2·qmax` steps, so the step size (`scale`) doubles with every bit removed. Rounding error is up to half a step, and for roughly uniform rounding error `MSE ≈ scale²/12`. Going 8 → 4 bits makes the step 127/7 ≈ 18× larger, so MSE grows by roughly 18² ≈ 330× — the measured per-tensor growth is 334×. Going to 2 bits leaves only three levels. Most weights are much smaller than `max|W|`, so they round to zero: 99.7% of weights became 0 per-tensor, which effectively deleted the layer (accuracy 41.24%).
- *Per-channel vs per-tensor.* Per-channel scaling lowered MSE at every bit width (4.0× lower at 8 bits, 4.0× at 4 bits, 1.35× at 2 bits) because filters with small weights get their own, finer step size. The **maximum** error barely changes, because it is set by the channel containing the global maximum, which has the same scale in both schemes. The effect on the model is clearest at low precision: at 4 bits per-tensor lost 0.17 pp while per-channel lost nothing; at 2 bits per-channel kept 68.26% instead of 41.24%. This is why PyTorch's fbgemm configuration uses per-channel symmetric INT8 for weights (Section 7).
- *INT8 is essentially lossless* for this layer (SQNR 35–41 dB, accuracy change ≤ 0.02 pp). 4-bit is usable with per-channel scales; 2-bit post-training quantization is not usable without quantization-aware training.

## 6. Dynamic quantization methodology and results (Task 2)

**Script:** `src/dynamic_quantization.py` · **Results:** `results/dynamic_quantization_results.json` · **Model:** `checkpoints/baseline_dynamic_int8.pth`

**Method.** `torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)` with the fbgemm engine. Linear weights are stored as INT8 (per-tensor); at every forward pass the input activations of each Linear layer are quantized on the fly using their current min/max, the matrix multiply runs in INT8, and the result is returned as FP32.

**Limitation investigated.** In PyTorch 2.3, eager-mode dynamic quantization only has kernels for `nn.Linear` and recurrent layers (LSTM/GRU/RNN). To check this rather than assume it, the script also called `quantize_dynamic` with `{nn.Linear, nn.Conv2d}`: the Conv2d layers were returned **unchanged** (`conv2d_converted_when_requested: false`). After dynamic quantization:

| Layers | Type after quantization |
|---|---|
| `features.0/3/6` (3× Conv2d) | `torch.nn.Conv2d` — **still FP32** |
| `classifier.1`, `classifier.3` (2× Linear) | `torch.ao.nn.quantized.dynamic.Linear` — **INT8** |

So this is **not** a fully INT8 CNN. However, 922,442 of the 1,015,114 parameters (90.9%) are in the two Linear layers (the 2048→448 layer alone has 917,504 weights), so most of the *storage* is quantized. Inference was checked to actually run through the quantized Linear modules (type assertion; outputs differ from FP32 by at most 0.13 in logits, with 100% top-1 agreement on 256 test images).

| Model | Test accuracy | File size | Latency b=1 (median) | Time/image b=256 |
|---|---|---|---|---|
| FP32 baseline | 90.60% | 3.8763 MB | 1.778 ms | 1.080 ms |
| Dynamic INT8 (fbgemm) | 90.63% | 1.2400 MB | 1.721 ms | 1.058 ms |
| Change | +0.03 pp | −68.0% (3.13× smaller) | 1.03× | 1.02× |

**Interpretation.** Dynamic quantization gave a large size reduction with no accuracy loss, but essentially **no speed-up**: almost all compute (8.37 M MACs per image, of which ~7.45 M are in the convolutions) stays in FP32 Conv2d, and the INT8 Linear layer additionally has to quantize its input at run time. Dynamic quantization is the right tool for Linear-dominated models (Transformers, LSTMs, MLPs — e.g. the planned heart-failure MLP), not for convolution-dominated CNNs.

## 7. Static quantization methodology and results (Task 3)

**Script:** `src/static_quantization.py` · **Results:** `results/static_quantization_results.json`, `results/calibration_indices.json` · **Model:** `checkpoints/baseline_static_int8.pth`

**Why the model needed changes.** Eager-mode static quantization needs explicit points where FP32 tensors enter and leave the INT8 region. The original `OversizedCNN` has none, so it was wrapped — not rewritten — in `QuantReadyCNN`: `QuantStub → original OversizedCNN (same layers, same trained weights) → DeQuantStub`.

**Workflow** (PyTorch 2.3, eager mode):

1. **Fusion** of Conv+ReLU (×3) and Linear+ReLU (×1) into single modules, so ReLU is applied inside the integer kernel and no extra requantization step is needed.
2. **Configuration**: `get_default_qconfig("fbgemm")` → activations: `HistogramObserver`, per-tensor affine, `quint8` (fbgemm uses `reduce_range`, i.e. 7-bit activations, to avoid accumulator overflow on x86); weights: `PerChannelMinMaxObserver`, per-channel symmetric, `qint8`.
3. **Prepare**: observers are inserted.
4. **Calibration**: exactly **500 training images**, chosen by `torch.randperm` with seed 42 over the 55,000-image training split (indices saved; class counts 57/49/39/49/36/69/44/56/50/51 — all 10 classes represented), run in batches of 100.
5. **Convert**: modules are replaced with INT8 kernels — `QuantizedConvReLU2d` ×3, `QuantizedLinearReLU`, `QuantizedLinear`; max-pooling and adaptive average pooling run directly on quantized tensors.
6. **Quantized inference** on the full test set. The saved INT8 `state_dict` was reloaded into a freshly converted skeleton and produced bit-identical outputs.

Operator compatibility: all operators of the baseline (Conv2d, ReLU, MaxPool2d, AdaptiveAvgPool2d, Flatten, Linear) are supported by fbgemm, so no layer had to be left in FP32.

| Model | Test accuracy | File size | Latency b=1 (median) | Time/image b=256 |
|---|---|---|---|---|
| FP32 baseline | 90.60% | 3.8763 MB | 1.892 ms | 1.110 ms |
| Static INT8 (fbgemm) | 90.77% | 0.9908 MB | 1.658 ms | 0.567 ms |
| Change | +0.17 pp | −74.4% (3.91× smaller) | 1.14× | **1.96×** |

Top-1 predictions agree with FP32 on 99.2% of 256 test images. The +0.17 pp gain is within noise (17 images) — it should be read as "no accuracy loss", not as an improvement caused by quantization.

### Why the calibration subset must represent real data

In static quantization the scale and zero-point of every activation tensor are **frozen** after calibration. At deployment, any activation larger than the calibrated range is clipped (saturates), and if the calibrated range is much wider than the real one, the real values fall onto only a few integer levels (coarse resolution). Calibration data therefore has to produce the same activation statistics as deployment data: same preprocessing, same kind of images, a mix of classes. Test images must not be used (that would leak test information into the model), which is why training images were used.

To support this with evidence, the same model was calibrated on four other 500-image sets and evaluated on the same test set:

| Calibration data (500 images) | Accuracy (%) | Change vs FP32 (pp) |
|---|---|---|
| 500 random training images (used) | 90.77 | +0.17 |
| 500 training images of one class (T-shirt/top) | 90.68 | +0.08 |
| 500 Gaussian-noise images | 90.68 | +0.08 |
| same 500 images, un-normalized pixels (preprocessing mismatch) | 56.86 | −33.74 |
| 500 blank images (all background) | 83.61 | −6.99 |

Honest interpretation: on this model, a single-class set or Gaussian noise happened to produce activation ranges wide enough that the loss was small (−0.09 pp vs the proper set). Data with the **wrong range** was very harmful: forgetting the normalization step during calibration — a realistic deployment bug — compressed the observed ranges and cost 33.7 pp, and blank images cost 7.0 pp. The safe rule is therefore to calibrate with randomly sampled, correctly preprocessed real training data, as was done here. Small or easy-to-fool calibration sets may look fine on one model and fail on another.

## 8. ONNX export and numerical validation (Task 4)

**Script:** `src/export_onnx.py` · **Results:** `results/onnx_validation.json` · **Export:** `exports/baseline.onnx`

**Export issue found and fixed.** The first `torch.onnx.export` call failed with:

> `Unsupported: ONNX export of operator adaptive_avg_pool2d, output size that are not factor of input size.`

The baseline pools a 7×7 feature map to 4×4, and 7 is not divisible by 4, so PyTorch's TorchScript-based exporter has no ONNX equivalent. Adaptive average pooling is a linear, separable operation, and for the fixed 28×28 input it uses the bins rows/columns `[0:2], [1:4], [3:6], [5:7]`. It is therefore exactly `P · X · Pᵀ` with a constant 4×7 averaging matrix `P`. For export only, `features.8` was replaced by this matrix pooling (`MatrixAdaptiveAvgPool2d`); no trained weight was changed. In PyTorch the rewritten model differed from the original by at most 1.9e-6. The only trade-off is that the exported model requires 28×28 inputs (batch size is still dynamic). All comparisons below use the **original, unmodified** PyTorch model as the reference.

| Item | Value |
|---|---|
| Exporter / opset / IR version | `torch.onnx.export`, opset 17, IR 8 (supported by onnx 1.16.1 and ORT 1.18.0) |
| Inputs / outputs | `input [batch, 1, 28, 28]` → `logits [batch, 10]`, dynamic batch axis |
| Graph | 14 nodes: Conv, Relu, MaxPool, MatMul (pooling), Flatten, Gemm |
| `onnx.checker.check_model` | passed |
| ONNX file size | 4,063,526 bytes (3.8753 MB) |
| Verification input | 64 real test images + a batch of 1 |
| **Max abs difference PyTorch vs ORT** | **3.81e-06** (batch 64), 1.43e-06 (batch 1) — **≤ 1e-4: PASS** |
| Mean abs difference | 5.9e-07 |
| Top-1 agreement | 100% |
| ORT accuracy (full test set) | 90.60% (identical to PyTorch) |

**Latency** (same procedure, 1 thread, CPUExecutionProvider):

| Runtime (FP32 baseline) | Latency b=1 (median) | p95 b=1 | Time/image b=256 |
|---|---|---|---|
| PyTorch 2.3.1 eager | 1.777 ms | 2.639 ms | 1.061 ms |
| ONNX Runtime 1.18.0 | 0.718 ms | 1.049 ms | 0.476 ms |

ONNX Runtime ran the *same FP32 weights* about 2.5× faster at batch 1 and 2.2× faster in batch mode, because it removes Python/eager overhead and applies graph optimizations (operator fusion, optimized convolution kernels). Export is therefore an efficiency technique in its own right, independent of quantization.

## 9. Seven-variant comparison (Task 5)

**Scripts:** `src/benchmark_variants.py`, `src/generate_plots.py` · **Results:** `results/final_comparison.csv/.json`, `results/supplementary_variants.csv`, `results/deployment_recommendations.csv`

All variants were measured in one run with the procedure in Section 3. Every static variant was calibrated on the same 500 training images. For quantized models, "weight sparsity" is the share of INT8 weights that are exactly zero. MACs = multiply-accumulates per image (computed with forward hooks).

| Variant | Architecture | Params | MACs/img | Weight sparsity | Quantization | Backend | Accuracy (%) | File size (MB) | zlib size (MB) | Latency b=1 (ms) | ms/img b=256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | OversizedCNN | 1,015,114 | 8,373,120 | 0.0% | none (FP32) | PyTorch FP32 | 90.60 | 3.8764 | 3.5940 | 1.763 | 1.111 |
| Pruned (95% global) | OversizedCNN | 1,015,114 | 8,373,120 | 95.0% | none (FP32) | PyTorch FP32 | 91.03 | 3.8764 | 0.4499 | 1.780 | 1.107 |
| Distilled student | StudentCNN | 89,546 | 1,985,408 | 0.0% | none (FP32) | PyTorch FP32 | 88.10 | 0.3457 | 0.3189 | 0.663 | 0.416 |
| Dynamic quant | OversizedCNN | 1,015,114 | 8,373,120 | 4.7% | dynamic INT8 (Linear only; Conv2d stays FP32) | fbgemm | 90.63 | 1.2402 | 0.9427 | 1.716 | 1.087 |
| Static quant | OversizedCNN | 1,015,114 | 8,373,120 | 1.4% | static INT8 (Conv+Linear, 500-image calibration) | fbgemm | 90.77 | 0.9911 | 0.9023 | 1.294 | 0.560 |
| Pruned + quant | OversizedCNN | 1,015,114 | 8,373,120 | 95.0% | static INT8 (Conv+Linear, 500-image calibration) | fbgemm | 91.08 | 0.9911 | 0.1086 | 1.342 | 0.578 |
| Distilled + quant | StudentCNN | 89,546 | 1,985,408 | 1.4% | static INT8 (Conv+Linear, 500-image calibration) | fbgemm | 88.13 | 0.0995 | 0.0842 | 0.927 | 0.286 |

Supplementary measurements (same procedure, not part of the required seven):

| Variant | Quantization | Backend | Accuracy (%) | File size (MB) | Latency b=1 (ms) | ms/img b=256 |
|---|---|---|---|---|---|---|
| Pruned + dynamic quant | dynamic INT8 (Linear only; Conv2d stays FP32) | fbgemm | 90.97 | 1.2402 | 1.816 | 1.091 |
| Distilled + dynamic quant | dynamic INT8 (Linear only; Conv2d stays FP32) | fbgemm | 88.10 | 0.1579 | 0.908 | 0.414 |
| Baseline (ONNX Runtime) | none (FP32) | ONNX Runtime 1.18.0 CPU | 90.60 | 3.8753 | 0.723 | 0.480 |

All seven required variants were executed successfully; none is missing. Static INT8 was chosen for the two combined variants because it is the only PyTorch method here that quantizes the convolutions, where most of the compute is. The dynamic combinations are shown above for completeness.

Observations:

- **Pruning alone** does not reduce file size or latency: the 95% zeros are still stored as dense FP32 values and multiplied by dense kernels. Its benefit only appears after compression (zlib: 3.59 → 0.45 MB) or with sparse storage/kernels. Its 91.03% accuracy comes from the Lab 7 fine-tuning after pruning (+0.43 pp vs the baseline).
- **Pruning survives quantization.** Zeros stay exactly zero after symmetric INT8 rounding (95.0% INT8 zeros), so pruned + quant is the most compressible model (0.11 MB zipped) and also the most accurate (91.08%).
- **Distillation** reduces parameters 11.3× and MACs 4.2×, costing 2.5 pp of accuracy. Adding static INT8 gives the smallest file (0.0995 MB, 39× smaller than the baseline) with no further accuracy loss.

## 10. Accuracy-versus-latency analysis

![Accuracy vs latency](plots/accuracy_vs_latency.png)

- **Throughput (right):** static INT8 halves the per-image time of the OversizedCNN (1.11 → 0.56–0.58 ms), because fbgemm's INT8 convolution kernels process four times more values per memory load and SIMD instruction than FP32. Distilled + quant is fastest (0.286 ms/image, 3.9× faster than the baseline).
- **Single image (left):** the gains are smaller (1.76 → 1.29–1.34 ms) because each call has fixed overhead (Python dispatch, quantizing the input, dequantizing the output) that does not shrink with INT8. For the tiny student network this overhead dominates: **distilled + quant (0.93 ms) is slower than the FP32 student (0.66 ms) at batch 1**, although it is 1.45× faster at batch 256. Quantization does not automatically reduce latency; it depends on batch size and on how much of the time is real arithmetic.
- **Dynamic quant** sits next to the baseline on both panels: it does not touch convolution compute.
- The Pareto-optimal points are *pruned + quant* (best accuracy at about half the baseline throughput cost), *static quant*, and *distilled + quant / distilled student* (lowest latency, −2.5 pp accuracy).

## 11. Accuracy-versus-size analysis

![Accuracy vs size](plots/accuracy_vs_size.png)

- INT8 storage gives about 3.9× smaller files for static quantization (0.99 MB) and 3.1× for dynamic (1.24 MB, Conv weights stay FP32). Ratios are slightly below 4× because scales, zero-points and module metadata are stored too.
- Size and accuracy are nearly independent for the teacher-sized models: all OversizedCNN variants lie between 90.60% and 91.08% from 0.99 MB to 3.88 MB, so there is no reason to deploy the 3.88 MB FP32 file.
- The large size jump (to 0.1–0.35 MB) needs a smaller **architecture** (distillation), and it is the only step that costs accuracy (~2.5 pp). Distillation and quantization multiply: 11.2× (fewer parameters) × 3.5× (INT8) ≈ 39× overall.
- Pruning helps only if the deployment format exploits zeros (compressed or sparse storage); the dense file size does not change.

## 12. Deployment recommendations

| Platform | Variant | Accuracy (%) | Size (MB) | Latency b=1 (ms) | ms/img b=256 | Peak activation (KB) |
|---|---|---|---|---|---|---|
| Cloud | Pruned + quant | 91.08 | 0.9911 | 1.342 | 0.578 | 24.5 |
| Edge | Pruned + quant | 91.08 | 0.9911 | 1.342 | 0.578 | 24.5 |
| Mobile | Distilled + quant | 88.13 | 0.0995 | 0.927 | 0.286 | 12.2 |
| TinyML | Distilled + quant (conditional) | 88.13 | 0.0995 | 0.927 | 0.286 | 12.2 |

(Peak activation = largest single intermediate tensor for one image: 4 bytes/value for FP32, 1 byte for INT8.)

**Cloud — Pruned + static INT8.** Cloud servers have many x86 cores and plenty of memory; requests can be batched, and cost is driven by accuracy and throughput (images per CPU-second). This variant has the highest measured accuracy (91.08%) and about 1.9× the batched throughput of the FP32 baseline on fbgemm. Size does not matter here. A close alternative is the FP32 model in ONNX Runtime (0.48 ms/image batched, no quantization risk); combining ONNX Runtime with INT8 was not measured and would be the next step.

**Edge — Pruned + static INT8.** Edge devices (Raspberry Pi-class boards, industrial PCs, gateways) have ARM or x86 CPUs, 1–8 GB RAM, a power budget of a few watts, and often process one image at a time. The model keeps teacher-level accuracy, is ~4× smaller than FP32, and has lower single-image latency (1.34 vs 1.76 ms). INT8 moves a quarter of the weight bytes through memory, which is where much of the energy goes. Constraint: on ARM, fbgemm is not available — the model must be re-quantized with the qnnpack backend (or exported to an INT8 ONNX/TFLite runtime) and benchmarked on the device. If the edge device is very weak, distilled + quant is the fallback.

**Mobile — Distilled + static INT8.** Phones run models on a CPU shared with other apps, on battery, and the model is part of the app download. This variant has the smallest file (0.0995 MB, 39× smaller than the baseline), 4.2× fewer MACs (less energy per prediction) and the best batched throughput, for −2.5 pp accuracy. Caveat from our measurement: at batch 1 in this PyTorch build the FP32 student was faster (0.66 ms) because of quant/dequant overhead, so the actual mobile runtime (PyTorch Mobile/XNNPACK, qnnpack, ONNX Runtime Mobile) must be benchmarked on the phone. If the 2.5 pp accuracy loss is unacceptable, pruned + quant (still only ~1 MB) is a reasonable alternative.

**TinyML — Distilled + static INT8, conditionally.** Microcontrollers (e.g. Arm Cortex-M4/M7) typically have only 256–512 KB SRAM and 1–2 MB flash, no operating system, no fbgemm and often no floating-point vector unit. Being quantized is not enough on its own:

- The OversizedCNN variants need ~1 MB of INT8 weights even after quantization (dense), which does not leave room for firmware on a typical 1–2 MB flash part. Pruning only helps if the MCU runtime supports sparse weights, and common MCU runtimes use dense kernels.
- The distilled student needs ~87 KB of INT8 weights (89,546 parameters) and its largest INT8 activation is ~12 KB (16×28×28). Even with a layer's input and output buffers alive at the same time plus runtime scratch space, the working memory is estimated (not measured) to be in the tens of KB, which plausibly fits in MCU SRAM. Its ~2 M MACs per image are 4.2× fewer than the teacher's, but the speed on a microcontroller was not measured.
- **Not verified:** the PyTorch fbgemm model cannot run on a microcontroller. It would have to be converted (e.g. via ONNX to TFLite Micro / CMSIS-NN) and measured on real hardware, which was not part of this lab. The recommendation is therefore "the only candidate that fits the memory budget", not a measured result. A purpose-built smaller network may be needed in practice.

## 13. Individual project milestone (Task 6)

**Location:** `lab08/project_milestone/` · **Script:** `project_milestone/train_baseline.py`

The existing project files were inspected before deciding what to use. The data pipeline built in Lab 4 (`lab04/src`) is the leakage-aware **UCI Adult income** pipeline (OpenML v2, 48,842 rows): stratified 70/30 split (seed 42) → removal of exact training duplicates → median / most-frequent imputation → 1st–99th percentile clipping learned on training data → `StandardScaler` + `OneHotEncoder` → Logistic Regression. Lab 4 computed metrics but never saved a trained model, so the baseline was trained again **with the unchanged Lab 4 code** and evaluated.

| Deliverable | File |
|---|---|
| Data pipeline (snapshot of Lab 4 code) | `project_milestone/data_pipeline/` — `data_ingestion.py`, `validation.py`, `preprocessing.py`, `feature_audit.py`, `quantile_clipper.py`, `train_evaluate.py`, `label_quality_audit.py`, `run_pipeline.py`, `config.yaml`, `data_card.md` |
| Proof the snapshot is unchanged | `project_milestone/data_pipeline/MANIFEST.json` (SHA-256 of each file; all identical to `lab04`) |
| Trained baseline model | `project_milestone/baseline_model/baseline_model.joblib` (full sklearn Pipeline: preprocessing + classifier, 9.6 KB) |
| Metrics | `project_milestone/metrics.json` |

Measured test metrics (14,653 held-out records; 34,165 training records after removing 24 duplicates):

| Metric | Value |
|---|---|
| Accuracy | 0.8540 |
| F1 (>50K) | 0.6601 |
| Precision (>50K) | 0.7448 |
| Recall (>50K) | 0.5927 |
| Balanced accuracy | 0.7644 |
| ROC-AUC | 0.9058 |
| Confusion matrix (TN, FP, FN, TP) | 10,435 · 712 · 1,428 · 2,078 |

The accuracy reproduces the value reported in `lab04/results/model_comparison.csv` exactly (0.853955), and reloading the saved model reproduces every prediction.

**Note on the project topic.** The individual project proposal (`lab06/proposal.md`) describes a heart-failure outcome prediction model (UCI Heart Failure Clinical Records), but no pipeline or model for that dataset exists in the repository yet. Following the manual ("data pipeline from Lab 4") and the rule not to invent missing artifacts, the milestone commits the real Lab 4 pipeline and its trained baseline. The same structure (pipeline + baseline + `metrics.json`) can be reused once the heart-failure pipeline is implemented.

## 14. Limitations

1. **Latency noise.** Measurements are on a laptop CPU under Windows with one thread. Across separate runs the batch-1 latency of the same model varied by up to ~20% (e.g. static quant 1.29–1.66 ms), so differences below ~0.2 ms (e.g. static quant vs pruned + quant) are not meaningful. Batched times and accuracy/size are much more stable. No energy was measured; energy statements are qualitative (based on MACs and bytes moved).
2. **Dynamic quantization** cannot quantize Conv2d in PyTorch 2.3 eager mode, so the "dynamic quant" variant is only partially INT8 (Section 6).
3. **ONNX export** needed an exact rewrite of `AdaptiveAvgPool2d(4×4)` on a 7×7 map; the exported graph therefore fixes the input size to 28×28. The quantized models were not exported to ONNX.
4. **Backend coverage.** Only fbgemm (x86) was tested; qnnpack is not compiled into this PyTorch build, so ARM/mobile behaviour was not measured.
5. **Pruning** is unstructured: dense kernels do not skip zeros, so pruning gave no speed-up and no dense file-size reduction; only compressed size shrinks.
6. **TinyML** suitability is estimated from measured weight and activation sizes, not run on a microcontroller.
7. **Small accuracy differences** (≤ 0.2 pp, i.e. ≤ 20 test images) between FP32 and INT8 models are within evaluation noise.
8. **Project milestone** uses the Lab 4 Adult pipeline, not the heart-failure project from the proposal (Section 13).

## 15. Conclusion

- **Manual quantization** showed that error grows roughly 4× in MSE per bit removed (measured 334× from 8 to 4 bits): INT8 is essentially lossless, 4-bit is usable with per-channel scales, and 2-bit post-training quantization destroys the layer (41–68% accuracy). Per-channel scales consistently reduced MSE (up to 4×).
- **Dynamic quantization** (fbgemm) shrank the baseline 3.1× with no accuracy loss but gave no speed-up, because PyTorch only quantizes the Linear layers and the CNN's compute is in its convolutions.
- **Static quantization** with 500 random training images quantized the whole network: 3.9× smaller, ~2× higher batched throughput, no accuracy loss (90.77% vs 90.60%). The calibration ablation showed that mis-preprocessed calibration data can cost 34 pp, so calibration data must match deployment data.
- **ONNX export** matched PyTorch within 3.8e-6 (tolerance 1e-4) after an exact rewrite of the adaptive pooling layer, and ONNX Runtime ran the FP32 model ~2.5× faster than PyTorch eager mode.
- **Combining techniques** works: pruned + static INT8 was the most accurate model (91.08%) at a quarter of the baseline size and half its batched latency, and distilled + static INT8 was 39× smaller and 3.9× faster (batched) for −2.5 pp. The recommendation is pruned + quant for Cloud and Edge, and distilled + quant for Mobile and (conditionally, after conversion and on-device testing) TinyML.

Numerical accuracy and efficiency are not a simple trade-off: at 8 bits, accuracy was preserved while size and throughput improved a lot; the accuracy cost appeared only when the architecture was shrunk (distillation) or the precision dropped below 8 bits. Real speed-ups depend on the kernels and runtime, not only on bit width — which is why every claim in this report is based on measurements on this machine.

## Reproducibility

See [README.md](README.md) for commands. All numbers above come from `results/*.csv` / `results/*.json` produced by the scripts in `src/`; `src/verify_lab08.py` re-checks the deliverables and writes `results/verification_report.json`.
