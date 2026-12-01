# Lab 8 — Quantization and Export

**Student:** Jishnu Krishna Menon (72987) · Vistula University · B.Eng. Artificial Intelligence · Machine Learning

## Objectives

1. Quantize one weight tensor by hand (INT8 / 4-bit / 2-bit, symmetric, zero-point 0), measure MSE, compare per-tensor vs per-channel scaling.
2. Apply post-training **dynamic** quantization; measure accuracy, size, latency; record the backend.
3. Apply post-training **static** quantization calibrated on 500 random training images; evaluate.
4. Export to **ONNX** with `torch.onnx.export`, verify outputs within 1e-4, run in **ONNX Runtime**, measure latency.
5. Combine pruning / distillation with quantization, compare seven variants, plot accuracy vs latency and size, recommend deployment variants (Cloud, Edge, Mobile, TinyML).
6. Individual project milestone: Lab 4 data pipeline + trained baseline model + `metrics.json`.

The full write-up with all results is in [report.md](report.md).

## Folder structure

```
lab08/
├── configs/config.yaml              shared settings (seed, paths, backend, benchmark procedure)
├── src/
│   ├── common.py                    data, model loading, quantization helpers, measurements
│   ├── manual_quantization.py       Task 1
│   ├── dynamic_quantization.py      Task 2
│   ├── static_quantization.py       Task 3
│   ├── export_onnx.py               Task 4
│   ├── benchmark_variants.py        Task 5 (seven variants + supplementary)
│   ├── generate_plots.py            Task 5 plots, deployment table, report tables
│   └── verify_lab08.py              final consolidated verification
├── checkpoints/                     quantized / re-saved model state_dicts (*.pth)
├── exports/baseline.onnx            ONNX export of the FP32 baseline
├── results/                         CSV / JSON results, report tables
├── plots/                           PNG figures
├── project_milestone/               Task 6
│   ├── data_pipeline/               unchanged snapshot of lab04 pipeline + MANIFEST.json (SHA-256)
│   ├── baseline_model/baseline_model.joblib
│   ├── train_baseline.py
│   └── metrics.json
├── report.md
└── README.md
```

## Environment

- Windows 11, CPU only (no CUDA required), Python 3.11
- PyTorch 2.3.1 (+cpu), torchvision 0.18.1, onnx 1.16.1, onnxruntime 1.18.0,
  numpy 1.26.4, pandas 2.2.2, matplotlib 3.9.0, scikit-learn 1.5.0, PyYAML
- Quantization backend: **fbgemm** (x86 Intel/AMD). The scripts check
  `torch.backends.quantized.supported_engines` and stop if it is missing.

Install (from the project root, inside the existing `.venv`):

```powershell
.\.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirements.txt
```

All required packages are already pinned in the root `requirements.txt`; nothing new was installed for Lab 8.

## Inputs reused (nothing retrained)

| Input | Path |
|---|---|
| Fashion-MNIST (existing local copy) | `data/FashionMNIST/raw` (git-ignored) |
| Baseline OversizedCNN | `lab07/checkpoints/teacher_baseline.pth` |
| 95% globally pruned OversizedCNN | `lab07/checkpoints/global_pruning_95.pth` |
| Distilled StudentCNN | `lab07/checkpoints/student_distilled.pth` |
| Architectures | `lab07/src/models.py` (imported, not copied) |
| Lab 4 pipeline / Adult dataset | `lab04/src`, scikit-learn OpenML cache |

## How to run (from the project root)

```powershell
.\.venv\Scripts\python.exe lab08\src\manual_quantization.py
```

```powershell
.\.venv\Scripts\python.exe lab08\src\dynamic_quantization.py
```

```powershell
.\.venv\Scripts\python.exe lab08\src\static_quantization.py
```

```powershell
.\.venv\Scripts\python.exe lab08\src\export_onnx.py
```

```powershell
.\.venv\Scripts\python.exe lab08\src\benchmark_variants.py
```

```powershell
.\.venv\Scripts\python.exe lab08\src\generate_plots.py
```

```powershell
.\.venv\Scripts\python.exe lab08\project_milestone\train_baseline.py
```

```powershell
.\.venv\Scripts\python.exe lab08\src\verify_lab08.py
```

Run them in this order: `benchmark_variants.py` uses `exports/baseline.onnx` for its supplementary ONNX Runtime row, and `generate_plots.py` reads the CSV/JSON files written by the earlier scripts. Close other heavy programs while benchmarking — latency is measured on one CPU thread and is sensitive to background load.

### ONNX Runtime inference

`export_onnx.py --infer-only` loads `exports/baseline.onnx`, checks the graph, runs ONNX Runtime on 64 real test images and compares with PyTorch:

```powershell
.\.venv\Scripts\python.exe lab08\src\export_onnx.py --infer-only
```

Minimal use in your own code (input must be normalized with mean 0.2860, std 0.3530, shape `[N, 1, 28, 28]`, float32):

```python
import onnxruntime as ort
session = ort.InferenceSession("lab08/exports/baseline.onnx", providers=["CPUExecutionProvider"])
logits = session.run(None, {"input": images_numpy})[0]
```

## Where results are saved

| Task | Results | Plots |
|---|---|---|
| 1 | `results/manual_quantization_results.csv`, `manual_quantization_samples.csv`, `manual_quantization_summary.json` | `plots/manual_quantization_error_vs_bits.png` |
| 2 | `results/dynamic_quantization_results.json`, `checkpoints/baseline_dynamic_int8.pth` | — |
| 3 | `results/static_quantization_results.json`, `results/calibration_indices.json`, `checkpoints/baseline_static_int8.pth` | — |
| 4 | `results/onnx_validation.json`, `exports/baseline.onnx` | — |
| 5 | `results/final_comparison.csv/.json`, `supplementary_variants.csv`, `deployment_recommendations.csv` | `plots/accuracy_vs_latency.png`, `plots/accuracy_vs_size.png` |
| 6 | `project_milestone/metrics.json`, `project_milestone/baseline_model/baseline_model.joblib` | — |
| all | `results/verification_report.json`, `results/report_tables.md` | — |

## Files the scripts create but Git ignores

To avoid committing duplicates, these regenerated files are listed in the root `.gitignore`. The result files still name them, and re-running the scripts recreates them:

- `checkpoints/*_fp32.pth`: FP32 re-saves of the existing Lab 7 checkpoints, kept only to measure file size.
- `checkpoints/variant_baseline_dynamic_int8.pth` and `variant_baseline_static_int8.pth`: Task 5 re-saves of the Task 2/3 models `baseline_dynamic_int8.pth` / `baseline_static_int8.pth`. Their weights were checked to be identical.

The files in `project_milestone/data_pipeline/` are byte-identical copies of the Lab 4 originals (see `MANIFEST.json`). They keep Lab 4's extra blank line at the end of each file, so `git diff --check` reports it; this was not "fixed" so that the copies stay identical.

## Reproducibility notes

- Seed 42 everywhere; the 500 calibration images are fixed by a seeded `torch.randperm` over the Lab 7 training split (indices saved in `results/calibration_indices.json`).
- Accuracy, size and model outputs are deterministic. Latency depends on the machine and its load, so expect small run-to-run differences.
- Loading a saved quantized `state_dict` requires rebuilding the same quantized module structure first (see the reload check in `static_quantization.py`).
- Loading `baseline_model.joblib` requires `lab08/project_milestone/data_pipeline` on `sys.path` (custom `TrainingQuantileClipper` class).
