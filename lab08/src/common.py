"""
Lab 8: Quantization and Export - shared utilities.

Everything that more than one task needs lives here so that all experiments use
the *same* data, preprocessing, evaluation and measurement procedure:

* configuration and project-relative paths
* reproducible seeding
* Fashion-MNIST loaders (existing local copy, no download)
* loading the Lab 7 checkpoints into the correct architecture
* accuracy evaluation, file-size and CPU-latency measurement
* dynamic / static post-training quantization helpers (FBGEMM backend)
"""

import io
import json
import os
import random
import statistics
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# The pynvml deprecation warning raised inside torch.cuda is irrelevant on this
# CPU-only machine; silence it so experiment logs stay readable.
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.cuda")
warnings.filterwarnings("ignore", message=".*TypedStorage is deprecated.*")

try:
    import yaml
except ImportError as error:  # pragma: no cover - dependency message
    raise SystemExit("PyYAML is required: pip install pyyaml") from error

try:
    from torchvision import datasets, transforms
except ImportError as error:  # pragma: no cover - dependency message
    raise SystemExit("torchvision is required: pip install torchvision==0.18.1") from error

from torch.ao.quantization import (
    DeQuantStub,
    QuantStub,
    convert,
    fuse_modules,
    get_default_qconfig,
    prepare,
    quantize_dynamic,
)
from torch.utils.data import DataLoader, Subset, TensorDataset, random_split

# --------------------------------------------------------------------------
# Paths (everything relative to the project root, never hard-coded)
# --------------------------------------------------------------------------

LAB_DIR = Path(__file__).resolve().parents[1]          # .../lab08
PROJECT_ROOT = LAB_DIR.parent                           # repository root
CONFIG_PATH = LAB_DIR / "configs" / "config.yaml"

RESULTS_DIR = LAB_DIR / "results"
PLOTS_DIR = LAB_DIR / "plots"
CHECKPOINT_DIR = LAB_DIR / "checkpoints"
EXPORT_DIR = LAB_DIR / "exports"

for _directory in (RESULTS_DIR, PLOTS_DIR, CHECKPOINT_DIR, EXPORT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

# Reuse the exact Lab 7 architectures instead of redefining them.
sys.path.insert(0, str(PROJECT_ROOT / "lab07" / "src"))
from models import OversizedCNN, StudentCNN  # noqa: E402

ARCHITECTURES = {"OversizedCNN": OversizedCNN, "StudentCNN": StudentCNN}


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


CONFIG = load_config()
DEVICE = torch.device("cpu")  # CPU-only by design


def set_seed(seed=None):
    """Fix every random number generator used in the lab."""
    seed = CONFIG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
    print(f"Saved: {Path(path).relative_to(PROJECT_ROOT)}")


def environment_info():
    import platform

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cuda_available": torch.cuda.is_available(),
        "supported_quantized_engines": list(torch.backends.quantized.supported_engines),
    }


# --------------------------------------------------------------------------
# Quantization backend
# --------------------------------------------------------------------------

def select_backend():
    """Select FBGEMM (x86 Intel/AMD) if available, otherwise fail loudly.

    The lab manual asks for fbgemm on Intel/AMD and qnnpack on Apple Silicon.
    We check the engines actually compiled into this PyTorch build instead of
    assuming either is present.
    """
    wanted = CONFIG["quantization"]["backend"]
    supported = torch.backends.quantized.supported_engines
    if wanted not in supported:
        raise RuntimeError(
            f"Requested backend '{wanted}' is not available. Supported: {supported}"
        )
    torch.backends.quantized.engine = wanted
    return torch.backends.quantized.engine


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def get_transform():
    data = CONFIG["data"]
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((data["normalize_mean"],), (data["normalize_std"],)),
    ])


def _dataset(train):
    root = PROJECT_ROOT / CONFIG["data"]["root"]
    try:
        return datasets.FashionMNIST(root=str(root), train=train, download=False,
                                     transform=get_transform())
    except RuntimeError as error:
        raise SystemExit(
            f"Fashion-MNIST not found under {root}. It should already exist from "
            "earlier labs (data/FashionMNIST/raw)."
        ) from error


def get_test_loader(batch_size=None):
    batch_size = batch_size or CONFIG["data"]["eval_batch_size"]
    return DataLoader(_dataset(train=False), batch_size=batch_size, shuffle=False,
                      num_workers=0)


def get_training_split():
    """Reproduce the Lab 7 55k/5k train/validation split (same seed)."""
    full_train = _dataset(train=True)
    train_subset, _ = random_split(
        full_train,
        CONFIG["data"]["train_val_split"],
        generator=torch.Generator().manual_seed(CONFIG["seed"]),
    )
    return train_subset


def get_calibration_set(num_images=None, seed=None):
    """Return exactly `num_images` randomly chosen *training* images.

    Images are drawn from the training portion of the Lab 7 split, never from
    the validation or test sets. A dedicated seeded generator makes the
    selection reproducible.
    """
    num_images = num_images or CONFIG["quantization"]["calibration_images"]
    seed = CONFIG["seed"] if seed is None else seed
    train_subset = get_training_split()
    generator = torch.Generator().manual_seed(seed)
    positions = torch.randperm(len(train_subset), generator=generator)[:num_images]
    # Map positions in the subset back to indices of the full training set.
    full_indices = [int(train_subset.indices[p]) for p in positions]
    return Subset(train_subset.dataset, full_indices), full_indices


def tensor_loader(images, labels=None, batch_size=100):
    labels = labels if labels is not None else torch.zeros(len(images), dtype=torch.long)
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=False)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

def load_model(key):
    """Load one of the Lab 7 checkpoints into its correct architecture."""
    path = PROJECT_ROOT / CONFIG["checkpoints"][key]
    architecture = "StudentCNN" if key == "distilled" else "OversizedCNN"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint missing: {path}")
    model = ARCHITECTURES[architecture]()
    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state, strict=True)  # strict: refuse mismatched weights
    model.eval()
    return model, architecture, path


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def weight_sparsity(model):
    """Fraction of exactly-zero weights in Conv2d/Linear layers (float models)."""
    total = zeros = 0
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            total += module.weight.numel()
            zeros += int((module.weight == 0).sum())
    return zeros / total if total else 0.0


# Layer pairs fused before static quantization (same layout in both CNNs).
FUSION_GROUPS = [
    ["features.0", "features.1"],      # Conv + ReLU
    ["features.3", "features.4"],      # Conv + ReLU
    ["features.6", "features.7"],      # Conv + ReLU
    ["classifier.1", "classifier.2"],  # Linear + ReLU
]


class QuantReadyCNN(nn.Module):
    """Wrap an existing float CNN with QuantStub/DeQuantStub.

    The original model (same layers, same trained weights) is kept unchanged
    inside `self.model`; only the float->int8 entry and int8->float exit points
    are added, which eager-mode static quantization requires.
    """

    def __init__(self, model):
        super().__init__()
        self.quant = QuantStub()
        self.model = model
        self.dequant = DeQuantStub()

    def forward(self, x):
        return self.dequant(self.model(self.quant(x)))


def dynamic_quantize(model):
    """Post-training dynamic quantization (INT8 weights, dynamic activations).

    PyTorch's eager dynamic quantization only provides kernels for Linear and
    recurrent layers, so only nn.Linear is listed; Conv2d stays FP32.
    """
    select_backend()
    return quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


def prepare_static(model):
    """Fuse + attach observers. Returns the prepared (not yet converted) model."""
    import copy

    select_backend()
    wrapped = QuantReadyCNN(copy.deepcopy(model)).eval()
    fuse_modules(wrapped.model, FUSION_GROUPS, inplace=True)
    wrapped.qconfig = get_default_qconfig(CONFIG["quantization"]["backend"])
    return prepare(wrapped, inplace=False)


def calibrate(prepared, loader):
    prepared.eval()
    with torch.no_grad():
        for images, _ in loader:
            prepared(images)


def static_quantize(model, calibration_loader):
    """Fuse -> prepare (observers) -> calibrate -> convert to INT8."""
    prepared = prepare_static(model)
    calibrate(prepared, calibration_loader)
    return convert(prepared.eval(), inplace=False)


# --------------------------------------------------------------------------
# Measurements
# --------------------------------------------------------------------------

def evaluate_accuracy(model, loader=None):
    loader = loader or get_test_loader()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += int((predictions == labels).sum())
            total += labels.numel()
    return correct / total


def save_and_measure(model, filename):
    """Save the state_dict and return the *actual* file size on disk.

    Also returns the zlib-compressed size of the same bytes: pruned weights
    are exact zeros, which compress well although the dense file does not
    shrink.
    """
    path = CHECKPOINT_DIR / filename
    torch.save(model.state_dict(), path)
    size_bytes = os.path.getsize(path)
    compressed = len(zlib.compress(path.read_bytes(), level=9))
    return {
        "path": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "size_bytes": size_bytes,
        "size_mb": size_bytes / (1024 ** 2),
        "compressed_size_mb": compressed / (1024 ** 2),
    }


def in_memory_size_mb(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / (1024 ** 2)


def sample_inputs():
    """Real test images for latency measurements (same for every variant)."""
    images, _ = next(iter(get_test_loader(CONFIG["benchmark"]["throughput_batch_size"])))
    return images


def measure_latency(run_fn, single_image, batch):
    """Measure CPU latency with warm-up and repeated runs.

    * batch-1 latency: median over `timed_iterations` single-image forwards
    * throughput latency: mean time per image for one batch of 256
    `run_fn(x)` performs one forward pass (PyTorch or ONNX Runtime).
    """
    bench = CONFIG["benchmark"]
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(bench["num_threads"])
    try:
        with torch.no_grad():
            for _ in range(bench["warmup_iterations"]):
                run_fn(single_image)
            timings = []
            for _ in range(bench["timed_iterations"]):
                start = time.perf_counter()
                run_fn(single_image)
                timings.append((time.perf_counter() - start) * 1000)

            run_fn(batch)  # warm-up for the large batch
            batch_timings = []
            for _ in range(5):
                start = time.perf_counter()
                run_fn(batch)
                batch_timings.append((time.perf_counter() - start) * 1000)
    finally:
        torch.set_num_threads(previous_threads)

    return {
        "latency_ms_batch1_median": statistics.median(timings),
        "latency_ms_batch1_mean": statistics.mean(timings),
        "latency_ms_batch1_p95": float(np.percentile(timings, 95)),
        "latency_ms_per_image_batch256": statistics.median(batch_timings) / len(batch),
        "threads": bench["num_threads"],
        "warmup_iterations": bench["warmup_iterations"],
        "timed_iterations": bench["timed_iterations"],
    }


def measure_torch_latency(model, images=None):
    images = images if images is not None else sample_inputs()
    model.eval()
    return measure_latency(model, images[:1], images)


def count_macs(model):
    """Multiply-accumulate operations for one 1x28x28 image (Conv2d + Linear)."""
    macs = []

    def hook(module, _inputs, output):
        if isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            macs.append(output.numel() * (module.in_channels // module.groups) * kh * kw)
        elif isinstance(module, nn.Linear):
            macs.append(module.in_features * module.out_features)

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28))
    for h in hooks:
        h.remove()
    return sum(macs)


def peak_activation_elements(model):
    """Largest intermediate activation (elements) for one 1x28x28 image.

    Used to discuss TinyML RAM needs: int8 needs 1 byte/element, fp32 4.
    Measured with forward hooks on the float architecture.
    """
    sizes = []
    hooks = [m.register_forward_hook(lambda _m, _i, out: sizes.append(out.numel()))
             for m in model.modules() if len(list(m.children())) == 0]
    with torch.no_grad():
        model(torch.zeros(1, 1, 28, 28))
    for hook in hooks:
        hook.remove()
    return max(sizes)
