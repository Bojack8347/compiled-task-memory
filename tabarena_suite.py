#!/usr/bin/env python3
"""Official TabArena v0.1 splits with strictly training-only preprocessing.

Processed bundles live in results/review_revision/cache and retain aligned raw
frames so inner validation/streaming can refit preprocessing on their own fit
partition. Legacy processed caches are never loaded.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_context_sweep import DatasetBundle
from frame_preprocessing import (PREPROCESSING_VERSION, make_frame_bundle,
                                 processed_cache_dir, read_frame_bundle)

ROOT = Path(__file__).resolve().parent
SUITE = "tabarena-v0.1"
# Pinned official suite membership, recorded from the cached official task
# provenance of the 38 classification and 13 regression tasks. No online suite
# lookup is needed to reproduce this version.
TABARENA_V01_TASK_IDS = (
    363612, 363613, 363614, 363615, 363616, 363618, 363619, 363620,
    363621, 363623, 363624, 363625, 363626, 363627, 363628, 363629,
    363630, 363631, 363632, 363671, 363672, 363673, 363674, 363675,
    363676, 363677, 363678, 363679, 363681, 363682, 363683, 363684,
    363685, 363686, 363689, 363691, 363693, 363694, 363696, 363697,
    363698, 363699, 363700, 363702, 363704, 363705, 363706, 363707,
    363708, 363711, 363712,
)


def configure_openml_cache():
    """Keep any OpenML cache writes in the workspace, never in user home."""
    import openml
    path = ROOT / ".cache" / "openml"
    path.mkdir(parents=True, exist_ok=True)
    openml.config.cache_directory = str(path)
    return path


def build_tabarena_datasets(max_classes: int = 10, min_train: int = 600,
                            max_train: int = 16000, max_features: int = 100,
                            subset: list[str] | None = None, verbose: bool = True,
                            fold: int = 0) -> dict[str, DatasetBundle]:
    config = dict(suite=SUITE, fold=fold, max_classes=max_classes,
                  min_train=min_train, max_train=max_train, max_features=max_features,
                  subset=sorted(set(subset)) if subset is not None else None,
                  split_seed=2027, min_class_count=4)
    cache_dir = processed_cache_dir("tabarena_classification", **config)
    cache_dir.mkdir(parents=True, exist_ok=True)
    index_path = cache_dir / "index.pkl"
    if index_path.exists():
        names = pickle.loads(index_path.read_bytes())
        out = {name: read_frame_bundle(cache_dir / f"{name}.pkl") for name in names}
        if verbose:
            print(f"loaded {len(out)} clean TabArena bundles ({cache_dir.name})", flush=True)
        return out

    import openml
    from sklearn.model_selection import train_test_split
    configure_openml_cache()
    out, errors = {}, []
    for task_id in TABARENA_V01_TASK_IDS:
        try:
            task = openml.tasks.get_task(task_id, download_splits=True, download_data=True,
                                        download_qualities=False, download_features_meta_data=False)
            if "Classification" not in str(type(task)):
                continue
            dataset = task.get_dataset()
            name = dataset.name[:40].replace("/", "_")
            if subset is not None and name not in subset:
                continue
            X_frame, y_series, _, _ = dataset.get_data(target=task.target_name, dataset_format="dataframe")
            keep = ~pd.isna(y_series)
            X_frame, y_series = X_frame[keep], y_series[keep]
            y_codes, _ = pd.factorize(y_series)
            n_classes = len(np.unique(y_codes))
            if not 2 <= n_classes <= max_classes:
                continue
            train_idx, test_idx = task.get_train_test_split_indices(repeat=0, fold=fold, sample=0)
            position = np.full(len(keep), -1, dtype=int)
            position[np.flatnonzero(keep.to_numpy())] = np.arange(keep.sum())
            train_idx, test_idx = position[train_idx], position[test_idx]
            train_idx, test_idx = train_idx[train_idx >= 0], test_idx[test_idx >= 0]
            y = y_codes.astype(np.int64)
            y_train, y_test = y[train_idx], y[test_idx]
            labels, counts = np.unique(y_train, return_counts=True)
            if len(labels) < 2 or counts.min() < 4 or len(y_train) < min_train:
                continue
            if len(y_train) > max_train:
                sub, _ = train_test_split(np.arange(len(y_train)), train_size=max_train,
                                           stratify=y_train, random_state=2027)
                train_idx, y_train = train_idx[sub], y_train[sub]
            bundle = make_frame_bundle(name, X_frame.iloc[train_idx], X_frame.iloc[test_idx],
                                       y_train, y_test, f"tabarena:{task_id}",
                                       max_features=max_features)
            out[name] = bundle
            (cache_dir / f"{name}.pkl").write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
            if verbose:
                print(f"  {name}: train={len(y_train)} test={len(y_test)} "
                      f"F={bundle.X_train.shape[1]} C={n_classes}", flush=True)
        except Exception as exc:
            errors.append({"task_id": task_id, "error": str(exc)})
            if verbose:
                print(f"  ERROR task {task_id}: {exc}", flush=True)
    (cache_dir / "metadata.json").write_text(json.dumps(
        {**config, "preprocessing_version": PREPROCESSING_VERSION,
         "datasets": sorted(out), "errors": errors}, indent=2))
    # A failed/partial build must retry instead of freezing its omissions.
    if not errors:
        index_path.write_bytes(pickle.dumps(sorted(out)))
    if subset is not None:
        missing = set(subset) - set(out)
        if missing:
            raise ValueError(f"Requested tasks unavailable under this protocol: {sorted(missing)}")
    return out


if __name__ == "__main__":
    print(f"\n{len(build_tabarena_datasets())} datasets ready")
