#!/usr/bin/env python3
"""Context-capacity x active-depth pilot for TabDPT.

This experiment executes a strict prefix of the released 32-layer TabDPT
checkpoint. It measures real active compute, but it is intentionally a
zero-shot early-exit diagnostic: the intermediate exits were not trained as
standalone students. A held-out slice of each training split is used for
temperature calibration and budget selection; the original test split remains
untouched.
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
from typing import Iterable

import numpy as np
import pandas as pd
import psutil
import sklearn
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
from torch import nn

from benchmark_context_sweep import (
    DatasetBundle,
    build_datasets,
    class_allocations,
    predictive_metrics,
    repeated_queries,
    synchronize,
    timed_call,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results" / "context_depth_grid_raw.csv"
DEFAULT_METADATA = ROOT / "results" / "context_depth_grid_metadata.json"
DEFAULT_ERRORS = ROOT / "results" / "context_depth_grid_errors.jsonl"
MODEL_NAME = "tabdpt_prefix_early_exit"


@dataclass
class ResultRow:
    dataset: str
    dataset_source: str
    model: str
    selection: str
    requested_k: str
    actual_k: int
    depth: int
    full_depth: int
    depth_fraction: float
    seed: int
    n_context_pool: int
    n_validation_available: int
    n_validation_used: int
    n_test_quality: int
    n_features: int
    n_classes: int
    installed_parameters: int
    active_parameters: int
    active_parameter_fraction: float
    checkpoint_bytes: int
    selection_seconds: float
    fit_seconds: float
    first_query_seconds: float
    validation_predict_seconds: float
    temperature_fit_seconds: float
    quality_predict_seconds: float
    warm_q1_seconds: float
    warm_q100_seconds: float
    warm_q1000_seconds: float
    cold_first_seconds: float
    ready_total_q1_seconds: float
    ready_total_q100_seconds: float
    ready_total_q1000_seconds: float
    calibrated_total_q1_seconds: float
    calibrated_total_q100_seconds: float
    calibrated_total_q1000_seconds: float
    temperature: float
    validation_accuracy_raw: float
    validation_roc_auc_raw: float
    validation_log_loss_raw: float
    validation_accuracy_calibrated: float
    validation_roc_auc_calibrated: float
    validation_log_loss_calibrated: float
    test_accuracy_raw: float
    test_roc_auc_raw: float
    test_log_loss_raw: float
    test_accuracy_calibrated: float
    test_roc_auc_calibrated: float
    test_log_loss_calibrated: float
    gpu_peak_predict_bytes: int
    gpu_allocated_bytes: int
    rss_after_predict_bytes: int
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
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
        default=["64", "128", "256", "512", "1024", "2048", "full"],
    )
    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=[24, 28, 30, 31, 32],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-limit", type=int, default=512)
    parser.add_argument("--quality-limit", type=int, default=1000)
    parser.add_argument("--timing-repeats", type=int, default=2)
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
    torch.cuda.manual_seed_all(seed)


def development_split(
    bundle: DatasetBundle,
    validation_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_pool, X_validation, y_pool, y_validation = train_test_split(
        bundle.X_train,
        bundle.y_train,
        test_size=validation_fraction,
        stratify=bundle.y_train,
        random_state=3031,
    )
    return (
        np.ascontiguousarray(X_pool, dtype=np.float32),
        np.ascontiguousarray(X_validation, dtype=np.float32),
        np.ascontiguousarray(y_pool),
        np.ascontiguousarray(y_validation),
    )


def fixed_subset(
    X: np.ndarray,
    y: np.ndarray,
    limit: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if len(y) <= limit:
        return X, y
    rng = np.random.default_rng(seed)
    # Use a per-class fixed ordering and allocation to preserve rare classes.
    allocation = class_allocations(y, limit)
    selected: list[np.ndarray] = []
    for label, count in allocation.items():
        candidates = np.flatnonzero(y == label)
        selected.append(rng.permutation(candidates)[:count])
    indices = np.sort(np.concatenate(selected))
    return X[indices], y[indices]


def nested_stratified_indices(y: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Select nested class-stratified prefixes for all increasing K."""
    allocation = class_allocations(y, k)
    selected: list[np.ndarray] = []
    for offset, (label, count) in enumerate(allocation.items()):
        candidates = np.flatnonzero(y == label)
        rng = np.random.default_rng(seed + 104729 * (offset + 1))
        selected.append(rng.permutation(candidates)[:count])
    return np.sort(np.concatenate(selected))


def validate_nesting(y: np.ndarray, budgets: Iterable[int], seed: int) -> None:
    previous: set[int] = set()
    for k in sorted(budgets):
        selected = set(nested_stratified_indices(y, k, seed).tolist())
        if not previous.issubset(selected):
            raise AssertionError(f"Contexts are not nested at K={k}")
        previous = selected


def selection_plan(n_pool: int, budgets: Iterable[str]) -> list[tuple[str, int]]:
    plan: list[tuple[str, int]] = []
    seen: set[int] = set()
    for requested in budgets:
        actual = n_pool if requested == "full" else int(requested)
        if actual >= n_pool:
            actual = n_pool
            requested = "full"
        if actual not in seen:
            plan.append((requested, actual))
            seen.add(actual)
    return plan


class PrefixTabDPT:
    def __init__(self) -> None:
        from tabdpt import TabDPTClassifier

        self.estimator = TabDPTClassifier(
            device="cuda",
            use_flash=False,
            compile=False,
            context_reduction="subsample-balanced",
            verbose=False,
        )
        self.full_layers = tuple(self.estimator.model.transformer_encoder)
        self.full_y_encoders = tuple(self.estimator.model.y_encoders)
        self.full_depth = len(self.full_layers)
        self.installed_parameters = sum(
            parameter.numel() for parameter in self.estimator.model.parameters()
        )
        self.checkpoint_bytes = os.path.getsize(self.estimator.path)
        self.depth = self.full_depth
        self.classes = np.empty(0)

    def set_depth(self, depth: int) -> None:
        if not 1 <= depth <= self.full_depth:
            raise ValueError(f"depth must be in [1,{self.full_depth}], got {depth}")
        self.estimator.model.transformer_encoder = nn.ModuleList(
            list(self.full_layers[:depth])
        )
        self.estimator.model.y_encoders = nn.ModuleList(
            list(self.full_y_encoders[:depth])
        )
        self.estimator.model.nlayers = depth
        self.depth = depth

    @property
    def active_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.estimator.model.parameters())

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self.classes = np.unique(y)
        contiguous_y = np.searchsorted(self.classes, y)
        self.estimator.fit(X, contiguous_y)

    def predict_log_probs(self, X: np.ndarray, seed: int) -> np.ndarray:
        values = self.estimator.predict_proba(
            X,
            context_size=None,
            batch_size=max(1, len(X)),
            return_logits=True,
            seed=seed,
        )
        return np.asarray(values, dtype=np.float64)


def probabilities(log_probs: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = log_probs / temperature
    scaled -= logsumexp(scaled, axis=1, keepdims=True)
    return np.exp(scaled)


def fit_temperature(log_probs: np.ndarray, y: np.ndarray) -> float:
    rows = np.arange(len(y))

    def objective(log_temperature: float) -> float:
        scaled = log_probs / math.exp(log_temperature)
        log_normalizer = logsumexp(scaled, axis=1)
        return float(np.mean(log_normalizer - scaled[rows, y]))

    result = minimize_scalar(
        objective,
        method="bounded",
        bounds=(-5.0, 5.0),
        options={"xatol": 1e-4, "maxiter": 100},
    )
    return float(math.exp(result.x)) if result.success else 1.0


def evaluate_metrics(
    y: np.ndarray,
    log_probs: np.ndarray,
    temperature: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    raw = predictive_metrics(y, probabilities(log_probs))
    calibrated = predictive_metrics(y, probabilities(log_probs, temperature))
    return raw, calibrated


def condition_key(
    dataset: str,
    requested_k: str,
    depth: int,
    seed: int,
) -> tuple[str, str, int, int]:
    return dataset, requested_k, depth, seed


def load_completed(path: Path) -> set[tuple[str, str, int, int]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, dtype={"requested_k": str})
    return {
        condition_key(
            str(row.dataset),
            str(row.requested_k),
            int(row.depth),
            int(row.seed),
        )
        for row in frame.itertuples(index=False)
    }


def append_result(path: Path, row: ResultRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(row)]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
    )


def append_error(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def run_condition(
    *,
    bundle: DatasetBundle,
    adapter: PrefixTabDPT,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    requested_k: str,
    actual_k: int,
    depth: int,
    seed: int,
    quality_limit: int,
    timing_repeats: int,
) -> ResultRow:
    process = psutil.Process()
    set_global_seed(seed)
    adapter.set_depth(depth)

    selection_start = time.perf_counter()
    if requested_k == "full":
        selected = np.arange(len(y_pool))
    else:
        selected = nested_stratified_indices(y_pool, actual_k, seed)
    selection_seconds = time.perf_counter() - selection_start
    X_context = np.ascontiguousarray(X_pool[selected], dtype=np.float32)
    y_context = np.ascontiguousarray(y_pool[selected])

    X_quality, y_quality = fixed_subset(
        bundle.X_test,
        bundle.y_test,
        quality_limit,
        seed=4040,
    )

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    _, fit_seconds = timed_call(
        lambda: (adapter.fit(X_context, y_context), np.empty(0))[1],
        cuda=True,
    )
    if len(adapter.classes) != len(np.unique(y_pool)):
        raise ValueError("Selected context omitted at least one dataset class")

    _, first_query_seconds = timed_call(
        lambda: adapter.predict_log_probs(X_quality[:1], seed),
        cuda=True,
    )
    validation_log_probs, validation_predict_seconds = timed_call(
        lambda: adapter.predict_log_probs(X_validation, seed),
        cuda=True,
    )
    calibration_start = time.perf_counter()
    temperature = fit_temperature(validation_log_probs, y_validation)
    temperature_fit_seconds = time.perf_counter() - calibration_start

    quality_log_probs, quality_predict_seconds = timed_call(
        lambda: adapter.predict_log_probs(X_quality, seed),
        cuda=True,
    )
    validation_raw, validation_calibrated = evaluate_metrics(
        y_validation,
        validation_log_probs,
        temperature,
    )
    test_raw, test_calibrated = evaluate_metrics(
        y_quality,
        quality_log_probs,
        temperature,
    )

    warm: dict[int, float] = {}
    for q in [1, 100, 1000]:
        X_q = repeated_queries(X_quality, q)
        adapter.predict_log_probs(X_q, seed)
        synchronize(True)
        repetitions: list[float] = []
        for _ in range(timing_repeats):
            _, elapsed = timed_call(
                lambda X_q=X_q: adapter.predict_log_probs(X_q, seed),
                cuda=True,
            )
            repetitions.append(elapsed)
        warm[q] = float(np.median(repetitions))

    cold_first = selection_seconds + fit_seconds + first_query_seconds
    ready_total = {
        q: selection_seconds + fit_seconds + warm[q] for q in warm
    }
    calibrated_total = {
        q: (
            selection_seconds
            + fit_seconds
            + validation_predict_seconds
            + temperature_fit_seconds
            + warm[q]
        )
        for q in warm
    }
    return ResultRow(
        dataset=bundle.name,
        dataset_source=bundle.source,
        model=MODEL_NAME,
        selection="nested_stratified",
        requested_k=requested_k,
        actual_k=len(selected),
        depth=depth,
        full_depth=adapter.full_depth,
        depth_fraction=depth / adapter.full_depth,
        seed=seed,
        n_context_pool=len(y_pool),
        n_validation_available=len(y_validation),
        n_validation_used=len(y_validation),
        n_test_quality=len(y_quality),
        n_features=X_pool.shape[1],
        n_classes=len(np.unique(y_pool)),
        installed_parameters=adapter.installed_parameters,
        active_parameters=adapter.active_parameters,
        active_parameter_fraction=(
            adapter.active_parameters / adapter.installed_parameters
        ),
        checkpoint_bytes=adapter.checkpoint_bytes,
        selection_seconds=selection_seconds,
        fit_seconds=fit_seconds,
        first_query_seconds=first_query_seconds,
        validation_predict_seconds=validation_predict_seconds,
        temperature_fit_seconds=temperature_fit_seconds,
        quality_predict_seconds=quality_predict_seconds,
        warm_q1_seconds=warm[1],
        warm_q100_seconds=warm[100],
        warm_q1000_seconds=warm[1000],
        cold_first_seconds=cold_first,
        ready_total_q1_seconds=ready_total[1],
        ready_total_q100_seconds=ready_total[100],
        ready_total_q1000_seconds=ready_total[1000],
        calibrated_total_q1_seconds=calibrated_total[1],
        calibrated_total_q100_seconds=calibrated_total[100],
        calibrated_total_q1000_seconds=calibrated_total[1000],
        temperature=temperature,
        validation_accuracy_raw=validation_raw[0],
        validation_roc_auc_raw=validation_raw[1],
        validation_log_loss_raw=validation_raw[2],
        validation_accuracy_calibrated=validation_calibrated[0],
        validation_roc_auc_calibrated=validation_calibrated[1],
        validation_log_loss_calibrated=validation_calibrated[2],
        test_accuracy_raw=test_raw[0],
        test_roc_auc_raw=test_raw[1],
        test_log_loss_raw=test_raw[2],
        test_accuracy_calibrated=test_calibrated[0],
        test_roc_auc_calibrated=test_calibrated[1],
        test_log_loss_calibrated=test_calibrated[2],
        gpu_peak_predict_bytes=int(torch.cuda.max_memory_allocated()),
        gpu_allocated_bytes=int(torch.cuda.memory_allocated()),
        rss_after_predict_bytes=process.memory_info().rss,
        status="ok",
    )


def metadata(args: argparse.Namespace, adapter: PrefixTabDPT) -> dict:
    packages: dict[str, str] = {}
    for name in ["torch", "numpy", "pandas", "sklearn", "scipy", "tabdpt"]:
        module = __import__(name)
        packages[name] = getattr(module, "__version__", "unknown")
    return {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command_args": vars(args)
        | {
            "output": str(args.output),
            "metadata": str(args.metadata),
            "errors": str(args.errors),
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": psutil.virtual_memory().total,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_capability": torch.cuda.get_device_capability(0),
        "packages": packages,
        "protocol": {
            "checkpoint_layers": adapter.full_depth,
            "installed_parameters": adapter.installed_parameters,
            "checkpoint_bytes": adapter.checkpoint_bytes,
            "depth_control": "strict prefix; no exit-head training or fine-tuning",
            "selector": "nested class-stratified real rows",
            "validation_split_seed": 3031,
            "temperature_calibration": "one scalar fitted on held-out training slice",
            "test_set_used_for_selection": False,
            "flash_attention": False,
            "torch_compile": False,
            "timing_repeats": args.timing_repeats,
        },
    }


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    if args.smoke:
        args.datasets = ["breast_cancer"]
        args.budgets = ["64", "full"]
        args.depths = [30, 32]
        args.seeds = [42]
        args.validation_limit = 64
        args.quality_limit = 64
        args.timing_repeats = 1

    if args.overwrite:
        for path in [args.output, args.metadata, args.errors]:
            if path.exists():
                path.unlink()

    datasets = build_datasets()
    unknown = sorted(set(args.datasets) - set(datasets))
    if unknown:
        raise ValueError(f"Unknown datasets: {unknown}")

    set_global_seed(args.seeds[0])
    print("Loading TabDPT checkpoint...", flush=True)
    adapter = PrefixTabDPT()
    if max(args.depths) > adapter.full_depth:
        raise ValueError(
            f"Requested depth exceeds checkpoint depth {adapter.full_depth}"
        )

    # Warm kernels before recording conditions.
    warm = datasets["breast_cancer"]
    warm_idx = nested_stratified_indices(warm.y_train, 64, args.seeds[0])
    adapter.set_depth(adapter.full_depth)
    adapter.fit(warm.X_train[warm_idx], warm.y_train[warm_idx])
    adapter.predict_log_probs(warm.X_test[:16], args.seeds[0])
    synchronize(True)

    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.write_text(
        json.dumps(metadata(args, adapter), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    completed = load_completed(args.output)
    print(
        f"Starting/resuming grid: {len(completed)} completed conditions, "
        f"installed={adapter.installed_parameters:,} parameters",
        flush=True,
    )

    for dataset_name in args.datasets:
        bundle = datasets[dataset_name]
        X_pool, X_validation_all, y_pool, y_validation_all = development_split(
            bundle,
            args.validation_fraction,
        )
        X_validation, y_validation = fixed_subset(
            X_validation_all,
            y_validation_all,
            args.validation_limit,
            seed=5050,
        )
        plan = selection_plan(len(y_pool), args.budgets)
        finite_budgets = [actual for requested, actual in plan if requested != "full"]
        for seed in args.seeds:
            validate_nesting(y_pool, finite_budgets, seed)
        print(
            f"\n{dataset_name}: pool={len(y_pool)}, validation={len(y_validation)}, "
            f"test={min(len(bundle.y_test), args.quality_limit)}, "
            f"{len(plan) * len(args.depths) * len(args.seeds)} conditions",
            flush=True,
        )

        for seed in args.seeds:
            for requested_k, actual_k in plan:
                for depth in args.depths:
                    key = condition_key(dataset_name, requested_k, depth, seed)
                    if key in completed:
                        continue
                    label = (
                        f"{dataset_name}/K={requested_k}/depth={depth}/seed={seed}"
                    )
                    try:
                        row = run_condition(
                            bundle=bundle,
                            adapter=adapter,
                            X_pool=X_pool,
                            y_pool=y_pool,
                            X_validation=X_validation,
                            y_validation=y_validation,
                            requested_k=requested_k,
                            actual_k=actual_k,
                            depth=depth,
                            seed=seed,
                            quality_limit=args.quality_limit,
                            timing_repeats=args.timing_repeats,
                        )
                        append_result(args.output, row)
                        completed.add(key)
                        print(
                            f"  OK {label}: "
                            f"valAUC={row.validation_roc_auc_calibrated:.4f}, "
                            f"testAUC={row.test_roc_auc_calibrated:.4f}, "
                            f"warmQ100={row.warm_q100_seconds:.4f}s",
                            flush=True,
                        )
                    except Exception as exc:
                        append_error(
                            args.errors,
                            {
                                "condition": label,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "traceback": traceback.format_exc(),
                                "time_utc": time.strftime(
                                    "%Y-%m-%dT%H:%M:%SZ",
                                    time.gmtime(),
                                ),
                            },
                        )
                        print(f"  ERROR {label}: {exc}", flush=True)
                        gc.collect()
                        torch.cuda.empty_cache()

    print(f"Grid complete: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
