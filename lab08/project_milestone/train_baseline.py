"""
Lab 8 - Task 6: Individual project milestone.

Trains and saves the project baseline produced by the Lab 4 data pipeline and
writes metrics.json from a real evaluation on the held-out test split.

Pipeline (unchanged Lab 4 code, snapshot in ./data_pipeline):
    Adult (OpenML v2) -> stratified 70/30 split (seed 42) -> remove exact
    training duplicates -> median / most-frequent imputation -> 1st-99th
    percentile clipping (fitted on train) -> StandardScaler + OneHotEncoder
    -> LogisticRegression(max_iter=1000)
Baseline = the original 14 input features (Lab 4 "Baseline: original features").

Outputs:
    baseline_model/baseline_model.joblib   (full sklearn Pipeline: preprocessing + classifier)
    metrics.json
    data_pipeline/MANIFEST.json            (SHA-256 proof the snapshot equals lab04/src)

Run from the project root:
    python lab08/project_milestone/train_baseline.py
Loading the model later requires ./data_pipeline on sys.path (it pickles the
custom TrainingQuantileClipper class from quantile_clipper.py).
"""

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

MILESTONE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MILESTONE_DIR.parents[1]
PIPELINE_DIR = MILESTONE_DIR / "data_pipeline"
MODEL_PATH = MILESTONE_DIR / "baseline_model" / "baseline_model.joblib"

sys.path.insert(0, str(PIPELINE_DIR))
from train_evaluate import (CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, RANDOM_STATE,  # noqa: E402
                            TEST_SIZE, build_model, load_dataset,
                            remove_training_duplicates)

POSITIVE = ">50K"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_manifest():
    """Record hashes of the snapshot and confirm they equal the Lab 4 originals."""
    originals = {"config.yaml": PROJECT_ROOT / "lab04" / "config.yaml",
                 "data_card.md": PROJECT_ROOT / "lab04" / "data_card.md"}
    files = []
    for path in sorted(PIPELINE_DIR.iterdir()):
        if path.suffix not in (".py", ".yaml", ".md"):
            continue
        original = originals.get(path.name, PROJECT_ROOT / "lab04" / "src" / path.name)
        files.append({
            "file": path.name,
            "original": str(original.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "sha256": sha256(path),
            "identical_to_original": original.exists() and sha256(original) == sha256(path),
        })
    manifest = {"description": "Snapshot of the Lab 4 data pipeline (unchanged copies).",
                "canonical_location": "lab04/src (run: python lab04/src/run_pipeline.py)",
                "files": files}
    (PIPELINE_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=4), encoding="utf-8")
    return all(f["identical_to_original"] for f in files)


def main():
    snapshot_ok = write_manifest()
    print(f"Pipeline snapshot identical to lab04 originals: {snapshot_ok}")

    X, y = load_dataset()  # OpenML Adult v2 (uses the local scikit-learn cache if present)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    X_train, y_train, duplicates_removed = remove_training_duplicates(X_train, y_train)

    model = build_model(NUMERIC_COLUMNS, CATEGORICAL_COLUMNS)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    training_seconds = time.perf_counter() - start

    predictions = model.predict(X_test)
    positive_index = list(model.classes_).index(POSITIVE)
    probabilities = model.predict_proba(X_test)[:, positive_index]
    y_binary = (y_test == POSITIVE).astype(int)

    # Inference latency of the full pipeline (preprocessing + classifier).
    single = X_test.iloc[[0]]
    for _ in range(10):
        model.predict(single)
    timings = []
    for _ in range(200):
        t0 = time.perf_counter()
        model.predict(single)
        timings.append((time.perf_counter() - t0) * 1000)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    # Reload check: the saved file reproduces the same predictions.
    reloaded = joblib.load(MODEL_PATH)
    reload_ok = bool((reloaded.predict(X_test) == predictions).all())

    lab04_reference = pd.read_csv(PROJECT_ROOT / "lab04" / "results" / "model_comparison.csv")
    lab04_baseline_accuracy = float(lab04_reference.loc[0, "accuracy"])
    accuracy = accuracy_score(y_test, predictions)
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=["<=50K", POSITIVE]).ravel()

    metrics = {
        "milestone": "Lab 8 Task 6 - project data pipeline + trained baseline + metrics",
        "dataset": "UCI Adult (OpenML 'adult' version 2), target income, positive class '>50K'",
        "pipeline": "lab08/project_milestone/data_pipeline (snapshot of lab04/src)",
        "pipeline_snapshot_identical_to_lab04": snapshot_ok,
        "model": "sklearn Pipeline: ColumnTransformer(impute, quantile clip, StandardScaler, "
                 "OneHotEncoder) + LogisticRegression(max_iter=1000)",
        "features": {"numeric": NUMERIC_COLUMNS, "categorical": CATEGORICAL_COLUMNS},
        "split": {"strategy": "stratified", "test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                  "training_rows_after_dedup": len(X_train), "test_rows": len(X_test),
                  "training_duplicates_removed": int(duplicates_removed)},
        "test_metrics": {
            "accuracy": accuracy,
            "f1_positive": f1_score(y_test, predictions, pos_label=POSITIVE),
            "precision_positive": precision_score(y_test, predictions, pos_label=POSITIVE),
            "recall_positive": recall_score(y_test, predictions, pos_label=POSITIVE),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "roc_auc": roc_auc_score(y_binary, probabilities),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
        "lab04_reported_baseline_accuracy": lab04_baseline_accuracy,
        "matches_lab04_result": bool(abs(accuracy - lab04_baseline_accuracy) < 1e-9),
        "model_file": "lab08/project_milestone/baseline_model/baseline_model.joblib",
        "model_file_size_bytes": os.path.getsize(MODEL_PATH),
        "reload_reproduces_predictions": reload_ok,
        "training_time_seconds": training_seconds,
        "inference_latency_ms_single_record_median": float(np.median(timings)),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "platform": platform.platform()},
    }
    (MILESTONE_DIR / "metrics.json").write_text(json.dumps(metrics, indent=4), encoding="utf-8")
    print(json.dumps(metrics["test_metrics"], indent=2))
    print(f"Matches Lab 4 reported accuracy ({lab04_baseline_accuracy:.6f}): {metrics['matches_lab04_result']}")
    print(f"Saved: {MODEL_PATH.relative_to(PROJECT_ROOT)} and metrics.json")


if __name__ == "__main__":
    main()
