### Seven-variant comparison

| Variant | Architecture | Params | MACs/img | Weight sparsity | Quantization | Backend | Accuracy (%) | File size (MB) | zlib size (MB) | Latency b=1 (ms) | ms/img b=256 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | OversizedCNN | 1,015,114 | 8,373,120 | 0.0% | none (FP32) | PyTorch FP32 | 90.60 | 3.8764 | 3.5940 | 1.763 | 1.111 |
| Pruned (95% global) | OversizedCNN | 1,015,114 | 8,373,120 | 95.0% | none (FP32) | PyTorch FP32 | 91.03 | 3.8764 | 0.4499 | 1.780 | 1.107 |
| Distilled student | StudentCNN | 89,546 | 1,985,408 | 0.0% | none (FP32) | PyTorch FP32 | 88.10 | 0.3457 | 0.3189 | 0.663 | 0.416 |
| Dynamic quant | OversizedCNN | 1,015,114 | 8,373,120 | 4.7% | dynamic INT8 (Linear only; Conv2d stays FP32) | fbgemm | 90.63 | 1.2402 | 0.9427 | 1.716 | 1.087 |
| Static quant | OversizedCNN | 1,015,114 | 8,373,120 | 1.4% | static INT8 (Conv+Linear, 500-image calibration) | fbgemm | 90.77 | 0.9911 | 0.9023 | 1.294 | 0.560 |
| Pruned + quant | OversizedCNN | 1,015,114 | 8,373,120 | 95.0% | static INT8 (Conv+Linear, 500-image calibration) | fbgemm | 91.08 | 0.9911 | 0.1086 | 1.342 | 0.578 |
| Distilled + quant | StudentCNN | 89,546 | 1,985,408 | 1.4% | static INT8 (Conv+Linear, 500-image calibration) | fbgemm | 88.13 | 0.0995 | 0.0842 | 0.927 | 0.286 |


### Supplementary variants

| Variant | Quantization | Backend | Accuracy (%) | File size (MB) | Latency b=1 (ms) | ms/img b=256 |
|---|---|---|---|---|---|---|
| Pruned + dynamic quant | dynamic INT8 (Linear only; Conv2d stays FP32) | fbgemm | 90.97 | 1.2402 | 1.816 | 1.091 |
| Distilled + dynamic quant | dynamic INT8 (Linear only; Conv2d stays FP32) | fbgemm | 88.10 | 0.1579 | 0.908 | 0.414 |
| Baseline (ONNX Runtime) | none (FP32) | ONNX Runtime 1.18.0 CPU | 90.60 | 3.8753 | 0.723 | 0.480 |


### Deployment recommendations

| Platform | Variant | Accuracy (%) | Size (MB) | Latency b=1 (ms) | ms/img b=256 | Peak activation (KB) |
|---|---|---|---|---|---|---|
| Cloud | Pruned + quant | 91.08 | 0.9911 | 1.342 | 0.578 | 24.5 |
| Edge | Pruned + quant | 91.08 | 0.9911 | 1.342 | 0.578 | 24.5 |
| Mobile | Distilled + quant | 88.13 | 0.0995 | 0.927 | 0.286 | 12.2 |
| TinyML | Distilled + quant (conditional) | 88.13 | 0.0995 | 0.927 | 0.286 | 12.2 |


### Manual quantization

| Bits | Granularity | qmax | #scales | MSE | Max abs error | SQNR (dB) | Levels used | Zero fraction | Accuracy (%) |
|---|---|---|---|---|---|---|---|---|---|
| 8 | per-tensor | 127 | 1 | 1.190e-06 | 1.893e-03 | 35.41 | 162 | 2.4% | 90.62 |
| 8 | per-channel | 127 | 64 | 2.982e-07 | 1.873e-03 | 41.42 | 252 | 1.2% | 90.61 |
| 4 | per-tensor | 7 | 1 | 3.975e-04 | 3.434e-02 | 10.17 | 13 | 43.3% | 90.43 |
| 4 | per-channel | 7 | 64 | 1.005e-04 | 3.433e-02 | 16.15 | 15 | 21.1% | 90.64 |
| 2 | per-tensor | 1 | 1 | 3.989e-03 | 2.402e-01 | 0.16 | 3 | 99.7% | 41.24 |
| 2 | per-channel | 1 | 64 | 2.955e-03 | 2.365e-01 | 1.46 | 3 | 91.1% | 68.26 |


### Calibration ablation

| Calibration data (500 images) | Accuracy (%) | Change vs FP32 (pp) |
|---|---|---|
| 500 random training images (used) | 90.77 | +0.17 |
| 500 training images of one class (T-shirt/top) | 90.68 | +0.08 |
| 500 Gaussian-noise images | 90.68 | +0.08 |
| same 500 images, un-normalized pixels (preprocessing mismatch) | 56.86 | -33.74 |
| 500 blank images (all background) | 83.61 | -6.99 |
