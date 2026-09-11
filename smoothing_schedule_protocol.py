"""Strict, CPU-only identity checks for the separate smoothing schedule sweep."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "results/review_revision/recipe_sweep/49781e07e6aa1028"
MATCHED = ROOT / "results/review_revision/matched_context/da511c696d054bb4"
OUTPUT = ROOT / "results/review_revision/smoothing_schedule"
STEPS = [25, 50, 100, 200, 400]
LRS = [.01, .03, .1]
SEEDS = [41, 42, 43]
KEY = ["dataset", "seed", "learning_rate", "steps"]
SOURCE_FILES = ["benchmark_smoothing_schedule_revision.py", "smoothing_schedule_protocol.py",
                "label_smoothing_revision.py", "tabarena_suite.py", "benchmark_context_depth_grid.py",
                "benchmark_context_sweep.py"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def json_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:16]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def require_grid(frame, names, seeds=SEEDS, steps=STEPS, lrs=LRS, extra=None):
    axes = [names, seeds, lrs, steps]
    keys = KEY.copy()
    for name, values in (extra or {}).items():
        keys.append(name)
        axes.append(values)
    require(not frame.duplicated(keys).any(), f"Duplicate result keys: {keys}")
    expected = set(itertools.product(*axes))
    observed = set(frame[keys].itertuples(index=False, name=None))
    require(observed == expected,
            f"Grid mismatch: expected {len(expected)}, observed {len(observed)}; "
            f"missing={list(expected-observed)[:3]}, unexpected={list(observed-expected)[:3]}")


def validate_reference():
    protocol = json.loads((REFERENCE / "protocol.json").read_text())
    require(json_id(protocol) == REFERENCE.name, "Reference protocol ID mismatch")
    matched = json.loads((MATCHED / "protocol.json").read_text())
    require(json_id(matched) == MATCHED.name, "Matched protocol ID mismatch")
    require(protocol["source_protocol"] == MATCHED.name, "Wrong preparation source")
    for name, digest in protocol["source_sha256"].items():
        require(sha(ROOT/name) == digest, f"Historical source changed: {name}")
    for key in ["checkpoint_sha256", "fold", "max_train", "test_cap", "budget", "batch_size",
                "seeds", "steps_grid", "lr_grid", "evaluation_temperature"]:
        expected = {"budget": 512, "steps_grid": STEPS, "lr_grid": LRS}.get(key, matched.get(key))
        require(protocol[key] == expected, f"Reference recipe mismatch: {key}")
    files = sorted(REFERENCE.glob("results_shard*.csv"))
    frame = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    names = matched["datasets"]
    require(len(names) == 35 and matched["seeds"] == SEEDS, "Unexpected cohort")
    require_grid(frame, names, extra={"space": ["embedding", "feature"], "kl_weight": [0., 1.]})
    require(set(frame.protocol_id) == {REFERENCE.name}, "Mixed reference protocols")
    require((frame.fold == 0).all() and (frame.budget == 512).all(), "Reference fold/budget mismatch")
    require(np.isfinite(frame[["val_auc", "test_auc", "val_acc", "test_acc",
                               "val_logloss", "test_logloss"]].to_numpy()).all(), "Nonfinite reference scores")
    require((frame.teacher_source == "source_protocol_cache").all(), "Uncached reference teacher")
    require((frame.initial_source == "source_protocol_cache").all(), "Uncached reference initialization")
    source_files = [REFERENCE/"protocol.json", MATCHED/"protocol.json", *files]
    files_identity = {str(p.relative_to(ROOT)): sha(p) for p in source_files}
    checkpoint = ROOT / "results/review_revision/assets" / matched["checkpoint_filename"]
    require(sha(checkpoint) == protocol["checkpoint_sha256"], "Checkpoint changed")
    return protocol, matched, frame, checkpoint, files_identity


def source_artifact_manifest(names):
    manifest = {}
    for name in names:
        for seed in SEEDS:
            cell = MATCHED / "artifacts" / name / str(seed)
            for filename in ["dataset_sha256.txt", "split_indices.npz", "preprocessing.pkl",
                             "oof_teacher.npz", "initial_K512.npy"]:
                path = cell / filename
                manifest[str(path.relative_to(ROOT))] = sha(path)
    return manifest
