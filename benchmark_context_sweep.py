#!/usr/bin/env python3
"""Pilot context-budget/latency sweep for tabular foundation models.

This is intentionally a no-training-of-new-neural-models experiment. It asks
whether reducing the labeled inference context creates enough accuracy/latency
headroom to justify a learned latent compressor.

The script writes one CSV row after every completed condition, so interrupted
runs can be resumed safely.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import random
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import (
    load_breast_cancer,
    load_digits,
    load_wine,
    make_classification,
    make_moons,
)
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results" / "context_sweep_raw.csv"
DEFAULT_METADATA = ROOT / "results" / "context_sweep_metadata.json"
DEFAULT_ERRORS = ROOT / "results" / "context_sweep_errors.jsonl"


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    source: str
    raw_X_train: pd.DataFrame | None = None
    raw_X_test: pd.DataFrame | None = None
    preprocessor: object | None = None
    preprocessing_version: str | None = None


@dataclass
class ResultRow:
    dataset: str
    dataset_source: str
    model: str
    selection: str
    requested_k: str
    actual_k: int
    seed: int
    n_train_full: int
    n_test_quality: int
    n_features: int
    n_classes: int
    selection_seconds: float
    fit_seconds: float
    first_query_seconds: float
    quality_predict_seconds: float
    warm_q1_seconds: float
    warm_q16_seconds: float
    warm_q100_seconds: float
    warm_q1000_seconds: float
    total_q1_seconds: float
    total_q16_seconds: float
    total_q100_seconds: float
    total_q1000_seconds: float
    accuracy: float
    roc_auc: float
    log_loss: float
    gpu_peak_fit_bytes: int
    gpu_peak_predict_bytes: int
    gpu_allocated_after_fit_bytes: int
    rss_before_fit_bytes: int
    rss_after_fit_bytes: int
    rss_after_predict_bytes: int
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["tabicl", "tabdpt", "xgboost"],
        choices=["tabicl", "tabdpt", "xgboost"],
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=[
            "breast_cancer",
            "wine",
            "digits",
            "synthetic_binary",
            "synthetic_multiclass",
            "synthetic_imbalanced",
            "synthetic_moons",
            "synthetic_highdim",
        ],
    )
    parser.add_argument(
        "--budgets",
        nargs="+",
        default=["16", "32", "64", "128", "256", "512", "full"],
    )
    parser.add_argument(
        "--selections",
        nargs="+",
        default=["random", "stratified", "kmeans_medoid"],
        choices=["random", "stratified", "kmeans_medoid"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--quality-limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _split(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    source: str,
    *,
    test_size: float = 0.2,
    seed: int = 2027,
) -> DatasetBundle:
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )
    return DatasetBundle(name, X_train, X_test, y_train, y_test, source)


def build_datasets() -> dict[str, DatasetBundle]:
    datasets: dict[str, DatasetBundle] = {}

    X, y = load_breast_cancer(return_X_y=True)
    datasets["breast_cancer"] = _split(
        "breast_cancer", X, y, "sklearn.load_breast_cancer", test_size=0.25
    )

    X, y = load_wine(return_X_y=True)
    datasets["wine"] = _split("wine", X, y, "sklearn.load_wine", test_size=0.25)

    X, y = load_digits(return_X_y=True)
    datasets["digits"] = _split(
        "digits", X, y, "sklearn.load_digits", test_size=0.2
    )

    X, y = make_classification(
        n_samples=12_000,
        n_features=32,
        n_informative=18,
        n_redundant=8,
        n_clusters_per_class=3,
        class_sep=1.0,
        flip_y=0.02,
        random_state=110,
    )
    datasets["synthetic_binary"] = _split(
        "synthetic_binary", X, y, "sklearn.make_classification(seed=110)"
    )

    X, y = make_classification(
        n_samples=12_000,
        n_features=64,
        n_informative=36,
        n_redundant=16,
        n_classes=5,
        n_clusters_per_class=2,
        class_sep=1.1,
        flip_y=0.03,
        random_state=120,
    )
    datasets["synthetic_multiclass"] = _split(
        "synthetic_multiclass", X, y, "sklearn.make_classification(seed=120)"
    )

    X, y = make_classification(
        n_samples=12_000,
        n_features=32,
        n_informative=18,
        n_redundant=8,
        weights=[0.94, 0.06],
        class_sep=1.0,
        flip_y=0.01,
        random_state=130,
    )
    datasets["synthetic_imbalanced"] = _split(
        "synthetic_imbalanced", X, y, "sklearn.make_classification(seed=130)"
    )

    X2, y = make_moons(n_samples=12_000, noise=0.25, random_state=140)
    rng = np.random.default_rng(140)
    noise = rng.normal(size=(len(X2), 30)).astype(np.float32)
    X = np.concatenate([X2.astype(np.float32), noise], axis=1)
    datasets["synthetic_moons"] = _split(
        "synthetic_moons", X, y, "sklearn.make_moons+30_noise(seed=140)"
    )

    X, y = make_classification(
        n_samples=6_000,
        n_features=128,
        n_informative=50,
        n_redundant=30,
        n_classes=3,
        n_clusters_per_class=3,
        class_sep=0.9,
        flip_y=0.03,
        random_state=150,
    )
    datasets["synthetic_highdim"] = _split(
        "synthetic_highdim", X, y, "sklearn.make_classification(seed=150)"
    )
    return datasets


def class_allocations(y: np.ndarray, k: int) -> dict[int, int]:
    labels, counts = np.unique(y, return_counts=True)
    if k < len(labels):
        raise ValueError(f"k={k} is smaller than number of classes={len(labels)}")
    raw = k * counts / counts.sum()
    allocation = np.floor(raw).astype(int)
    allocation = np.maximum(allocation, 1)
    allocation = np.minimum(allocation, counts)

    while allocation.sum() < k:
        candidates = np.where(allocation < counts)[0]
        if len(candidates) == 0:
            break
        residual = raw[candidates] - allocation[candidates]
        idx = candidates[int(np.argmax(residual))]
        allocation[idx] += 1

    while allocation.sum() > k:
        candidates = np.where(allocation > 1)[0]
        if len(candidates) == 0:
            break
        excess = allocation[candidates] - raw[candidates]
        idx = candidates[int(np.argmax(excess))]
        allocation[idx] -= 1

    return {int(label): int(n) for label, n in zip(labels, allocation)}


def select_random(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    required_classes = min(2, len(np.unique(y)))
    for _ in range(100):
        selected = rng.choice(len(y), size=k, replace=False)
        if len(np.unique(y[selected])) >= required_classes:
            return np.sort(selected)
    # Preserve a valid classifier context for a pathological random draw.
    return select_stratified(y, k, seed)


def select_stratified(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for label, n_pick in class_allocations(y, k).items():
        candidates = np.flatnonzero(y == label)
        chosen.append(rng.choice(candidates, size=n_pick, replace=False))
    return np.sort(np.concatenate(chosen))


def _unique_medoids(
    X_class: np.ndarray,
    centers: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    # Greedy nearest-unused real example. Chunking keeps the temporary
    # distance matrix small when K is large.
    selected: list[int] = []
    used: set[int] = set()
    for center in centers:
        distances = np.sum((X_class - center) ** 2, axis=1)
        for idx in np.argsort(distances):
            idx_int = int(idx)
            if idx_int not in used:
                selected.append(idx_int)
                used.add(idx_int)
                break
    if len(selected) < len(centers):
        remaining = np.setdiff1d(
            np.arange(len(X_class)), np.asarray(selected), assume_unique=False
        )
        fill = rng.choice(
            remaining, size=len(centers) - len(selected), replace=False
        )
        selected.extend(int(x) for x in fill)
    return np.asarray(selected, dtype=int)


def select_kmeans_medoid(
    X: np.ndarray, y: np.ndarray, k: int, seed: int
) -> np.ndarray:
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for label, n_pick in class_allocations(y, k).items():
        global_idx = np.flatnonzero(y == label)
        X_class = X_scaled[global_idx]
        if n_pick == 1:
            centers = X_class.mean(axis=0, keepdims=True)
        else:
            km = MiniBatchKMeans(
                n_clusters=n_pick,
                init="k-means++",
                n_init=1,
                max_iter=50,
                batch_size=min(2048, max(256, len(X_class))),
                random_state=seed + int(label),
                reassignment_ratio=0.01,
            )
            km.fit(X_class)
            centers = km.cluster_centers_
        local_idx = _unique_medoids(X_class, centers, rng)
        chosen.append(global_idx[local_idx])
    return np.sort(np.concatenate(chosen))


SELECTIONS: dict[str, Callable[[np.ndarray, np.ndarray, int, int], np.ndarray]] = {
    "random": lambda X, y, k, seed: select_random(y, k, seed),
    "stratified": lambda X, y, k, seed: select_stratified(y, k, seed),
    "kmeans_medoid": select_kmeans_medoid,
}


class ModelAdapter:
    name: str
    uses_cuda: bool

    def warm_load(self, X: np.ndarray, y: np.ndarray) -> float:
        t0 = time.perf_counter()
        self.fit(X, y)
        self.predict_proba(X[:1])
        synchronize(self.uses_cuda)
        return time.perf_counter() - t0

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def observed_classes(self) -> np.ndarray:
        return np.asarray(self._observed_classes)


class TabICLAdapter(ModelAdapter):
    name = "tabicl_v2_1est_kvcache"
    uses_cuda = True

    def __init__(self, seed: int):
        from tabicl import TabICLClassifier

        self.model = TabICLClassifier(
            n_estimators=1,
            batch_size=1,
            kv_cache=True,
            device="cuda",
            use_amp=True,
            use_fa3=False,
            random_state=seed,
            verbose=False,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._observed_classes = np.unique(y)
        self.model.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))


class TabDPTAdapter(ModelAdapter):
    name = "tabdpt_turbo_1pass"
    uses_cuda = True

    def __init__(self, seed: int):
        from tabdpt import TabDPTClassifier

        self.seed = seed
        self.model = TabDPTClassifier(
            device="cuda",
            use_flash=False,
            compile=False,
            context_reduction="subsample-balanced",
            verbose=False,
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._observed_classes = np.unique(y)
        contiguous_y = np.searchsorted(self._observed_classes, y)
        self.model.fit(X, contiguous_y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(
            self.model.predict_proba(
                X,
                context_size=None,
                batch_size=max(1, len(X)),
                seed=self.seed,
            )
        )


class XGBoostAdapter(ModelAdapter):
    name = "xgboost_cpu"
    uses_cuda = False

    def __init__(self, seed: int):
        from xgboost import XGBClassifier

        self.seed = seed
        self.model_cls = XGBClassifier
        self.model = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._observed_classes = np.unique(y)
        contiguous_y = np.searchsorted(self._observed_classes, y)
        self.model = self.model_cls(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            min_child_weight=1,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            tree_method="hist",
            n_jobs=min(10, os.cpu_count() or 1),
            random_state=self.seed,
            eval_metric="logloss",
        )
        self.model.fit(X, contiguous_y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        return np.asarray(self.model.predict_proba(X))


MODEL_FACTORIES: dict[str, Callable[[int], ModelAdapter]] = {
    "tabicl": TabICLAdapter,
    "tabdpt": TabDPTAdapter,
    "xgboost": XGBoostAdapter,
}


def synchronize(cuda: bool) -> None:
    if cuda and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_call(
    fn: Callable[[], np.ndarray],
    *,
    cuda: bool,
) -> tuple[np.ndarray, float]:
    synchronize(cuda)
    t0 = time.perf_counter()
    output = fn()
    synchronize(cuda)
    return output, time.perf_counter() - t0


def repeated_queries(X: np.ndarray, q: int) -> np.ndarray:
    if len(X) >= q:
        return X[:q]
    reps = math.ceil(q / len(X))
    return np.tile(X, (reps, 1))[:q]


def predictive_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
) -> tuple[float, float, float]:
    labels = np.unique(y_true)
    pred = np.argmax(proba, axis=1)
    accuracy = float(accuracy_score(y_true, pred))
    loss = float(log_loss(y_true, proba, labels=np.arange(proba.shape[1])))
    if len(labels) == 2:
        auc = float(roc_auc_score(y_true, proba[:, 1]))
    else:
        auc = float(
            roc_auc_score(
                y_true,
                proba,
                multi_class="ovr",
                average="macro",
                labels=np.arange(proba.shape[1]),
            )
        )
    return accuracy, auc, loss


def align_probabilities(
    proba: np.ndarray,
    observed_classes: np.ndarray,
    all_classes: np.ndarray,
) -> np.ndarray:
    """Map context-observed columns onto the dataset full label space."""
    if np.array_equal(observed_classes, all_classes):
        return proba
    aligned = np.zeros((len(proba), len(all_classes)), dtype=np.float64)
    class_to_col = {label: idx for idx, label in enumerate(all_classes)}
    for source_col, label in enumerate(observed_classes):
        aligned[:, class_to_col[label]] = proba[:, source_col]
    aligned = np.clip(aligned, 1e-12, 1.0)
    aligned /= aligned.sum(axis=1, keepdims=True)
    return aligned


def condition_key(
    dataset: str,
    model: str,
    selection: str,
    requested_k: str,
    seed: int,
) -> tuple[str, str, str, str, int]:
    return dataset, model, selection, requested_k, seed


def load_completed(path: Path) -> set[tuple[str, str, str, str, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, dtype={"requested_k": str})
    completed: set[tuple[str, str, str, str, int]] = set()
    for row in frame.itertuples(index=False):
        completed.add(
            condition_key(
                str(row.dataset),
                str(row.model),
                str(row.selection),
                str(row.requested_k),
                int(row.seed),
            )
        )
    return completed


def append_result(path: Path, row: ResultRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([asdict(row)])
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def append_error(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def environment_metadata(args: argparse.Namespace) -> dict:
    packages = {}
    for name in ["torch", "numpy", "pandas", "sklearn", "tabicl", "tabdpt", "xgboost"]:
        try:
            module = __import__(name)
            packages[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # pragma: no cover - diagnostic only
            packages[name] = f"unavailable: {exc}"
    return {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command_args": vars(args) | {
            "output": str(args.output),
            "metadata": str(args.metadata),
            "errors": str(args.errors),
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_capability": (
            torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
        ),
        "packages": packages,
        "protocol": {
            "neural_ensemble_size": 1,
            "tabicl_kv_cache": True,
            "tabdpt_passes": 1,
            "tabdpt_compile": False,
            "flash_attention": False,
            "xgboost_threads": min(10, os.cpu_count() or 1),
            "warm_timing_repeats": args.timing_repeats,
            "query_rows_repeat_when_test_smaller_than_q": True,
        },
    }


def selection_plan(
    n_train: int,
    budgets: Iterable[str],
    selections: Iterable[str],
) -> list[tuple[str, str, int]]:
    plan: list[tuple[str, str, int]] = []
    seen: set[tuple[str, int]] = set()
    for budget in budgets:
        if budget == "full":
            key = ("full", n_train)
            if key not in seen:
                plan.append(("full", "full", n_train))
                seen.add(key)
            continue
        requested = int(budget)
        if requested >= n_train:
            continue
        for selection in selections:
            key = (selection, requested)
            if key not in seen:
                plan.append((str(requested), selection, requested))
                seen.add(key)
    return plan


def run_condition(
    bundle: DatasetBundle,
    adapter: ModelAdapter,
    requested_k: str,
    selection: str,
    actual_k: int,
    seed: int,
    timing_repeats: int,
    quality_limit: int,
) -> ResultRow:
    process = psutil.Process()
    set_global_seed(seed)

    t0 = time.perf_counter()
    if selection == "full":
        selected_idx = np.arange(len(bundle.y_train))
    else:
        selected_idx = SELECTIONS[selection](
            bundle.X_train, bundle.y_train, actual_k, seed
        )
    selection_seconds = time.perf_counter() - t0

    X_context = np.ascontiguousarray(bundle.X_train[selected_idx], dtype=np.float32)
    y_context = np.ascontiguousarray(bundle.y_train[selected_idx])

    rng = np.random.default_rng(4040 + seed)
    if len(bundle.y_test) > quality_limit:
        quality_idx = np.sort(
            rng.choice(len(bundle.y_test), size=quality_limit, replace=False)
        )
        X_quality = bundle.X_test[quality_idx]
        y_quality = bundle.y_test[quality_idx]
    else:
        X_quality = bundle.X_test
        y_quality = bundle.y_test

    gc.collect()
    if adapter.uses_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    rss_before_fit = process.memory_info().rss

    _, fit_seconds = timed_call(
        lambda: (adapter.fit(X_context, y_context), np.empty(0))[1],
        cuda=adapter.uses_cuda,
    )
    rss_after_fit = process.memory_info().rss
    gpu_peak_fit = (
        int(torch.cuda.max_memory_allocated()) if adapter.uses_cuda else 0
    )
    gpu_after_fit = int(torch.cuda.memory_allocated()) if adapter.uses_cuda else 0

    if adapter.uses_cuda:
        torch.cuda.reset_peak_memory_stats()

    _, first_seconds = timed_call(
        lambda: adapter.predict_proba(X_quality[:1]),
        cuda=adapter.uses_cuda,
    )
    proba, quality_seconds = timed_call(
        lambda: adapter.predict_proba(X_quality),
        cuda=adapter.uses_cuda,
    )
    proba = align_probabilities(
        proba,
        adapter.observed_classes(),
        np.unique(bundle.y_train),
    )
    accuracy, auc, loss = predictive_metrics(y_quality, proba)

    warm: dict[int, float] = {}
    for q in [1, 16, 100, 1000]:
        X_q = repeated_queries(X_quality, q)
        # One query-shape warm-up; first-query latency was already measured.
        adapter.predict_proba(X_q)
        synchronize(adapter.uses_cuda)
        values = []
        for _ in range(timing_repeats):
            _, elapsed = timed_call(
                lambda X_q=X_q: adapter.predict_proba(X_q),
                cuda=adapter.uses_cuda,
            )
            values.append(elapsed)
        warm[q] = float(np.median(values))

    gpu_peak_predict = (
        int(torch.cuda.max_memory_allocated()) if adapter.uses_cuda else 0
    )
    rss_after_predict = process.memory_info().rss

    total = {
        q: selection_seconds + fit_seconds + warm[q] for q in [1, 16, 100, 1000]
    }
    return ResultRow(
        dataset=bundle.name,
        dataset_source=bundle.source,
        model=adapter.name,
        selection=selection,
        requested_k=requested_k,
        actual_k=len(selected_idx),
        seed=seed,
        n_train_full=len(bundle.y_train),
        n_test_quality=len(y_quality),
        n_features=bundle.X_train.shape[1],
        n_classes=len(np.unique(bundle.y_train)),
        selection_seconds=selection_seconds,
        fit_seconds=fit_seconds,
        first_query_seconds=first_seconds,
        quality_predict_seconds=quality_seconds,
        warm_q1_seconds=warm[1],
        warm_q16_seconds=warm[16],
        warm_q100_seconds=warm[100],
        warm_q1000_seconds=warm[1000],
        total_q1_seconds=total[1],
        total_q16_seconds=total[16],
        total_q100_seconds=total[100],
        total_q1000_seconds=total[1000],
        accuracy=accuracy,
        roc_auc=auc,
        log_loss=loss,
        gpu_peak_fit_bytes=gpu_peak_fit,
        gpu_peak_predict_bytes=gpu_peak_predict,
        gpu_allocated_after_fit_bytes=gpu_after_fit,
        rss_before_fit_bytes=rss_before_fit,
        rss_after_fit_bytes=rss_after_fit,
        rss_after_predict_bytes=rss_after_predict,
        status="ok",
    )


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available() and any(
        model in {"tabicl", "tabdpt"} for model in args.models
    ):
        raise RuntimeError("CUDA is required for the selected TFM pilot.")

    if args.smoke:
        args.datasets = ["breast_cancer"]
        args.budgets = ["16", "full"]
        args.selections = ["stratified"]
        args.timing_repeats = 1
        args.quality_limit = 32

    if args.overwrite:
        for path in [args.output, args.metadata, args.errors]:
            if path.exists():
                path.unlink()

    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(
        json.dumps(environment_metadata(args), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    datasets = build_datasets()
    unknown = sorted(set(args.datasets) - set(datasets))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    completed = load_completed(args.output)
    print(
        f"Starting/resuming sweep: {len(completed)} completed conditions, "
        f"output={args.output}",
        flush=True,
    )

    for model_key in args.models:
        for seed in args.seeds:
            set_global_seed(seed)
            print(f"\nLoading {model_key} (seed={seed})", flush=True)
            adapter = MODEL_FACTORIES[model_key](seed)
            warm_bundle = datasets["breast_cancer"]
            warm_idx = select_stratified(warm_bundle.y_train, 32, seed)
            load_seconds = adapter.warm_load(
                warm_bundle.X_train[warm_idx],
                warm_bundle.y_train[warm_idx],
            )
            print(
                f"Loaded/warmed {adapter.name} in {load_seconds:.3f}s",
                flush=True,
            )

            for dataset_name in args.datasets:
                bundle = datasets[dataset_name]
                plan = selection_plan(
                    len(bundle.y_train), args.budgets, args.selections
                )
                print(
                    f"{adapter.name}: {dataset_name} "
                    f"(N={len(bundle.y_train)}, F={bundle.X_train.shape[1]}), "
                    f"{len(plan)} conditions",
                    flush=True,
                )
                for requested_k, selection, actual_k in plan:
                    key = condition_key(
                        dataset_name,
                        adapter.name,
                        selection,
                        requested_k,
                        seed,
                    )
                    if key in completed:
                        continue
                    label = (
                        f"{adapter.name}/{dataset_name}/"
                        f"{selection}/K={requested_k}/seed={seed}"
                    )
                    try:
                        row = run_condition(
                            bundle,
                            adapter,
                            requested_k,
                            selection,
                            actual_k,
                            seed,
                            args.timing_repeats,
                            args.quality_limit,
                        )
                        append_result(args.output, row)
                        completed.add(key)
                        print(
                            f"  OK {label}: AUC={row.roc_auc:.4f}, "
                            f"fit={row.fit_seconds:.3f}s, "
                            f"warmQ100={row.warm_q100_seconds:.3f}s",
                            flush=True,
                        )
                    except Exception as exc:
                        payload = {
                            "condition": label,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                            "time_utc": time.strftime(
                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                            ),
                        }
                        append_error(args.errors, payload)
                        print(f"  ERROR {label}: {exc}", flush=True)
                        gc.collect()
                        if adapter.uses_cuda:
                            torch.cuda.empty_cache()

    print(f"Sweep complete: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

