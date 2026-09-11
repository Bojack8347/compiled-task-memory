#!/usr/bin/env python3
"""E4a pilot: compiled latent context versus row selection at matched K,
with a sharded-compilation merge probe (early E5 signal).

Every arm runs through the same validated token-level forward path of the
frozen TabDPT checkpoint (BF16 + Flash attention, per the E1c decision), so
quality and latency are directly comparable:

- full:                 all pool rows as raw context (reference).
- strat_rows:           nested class-stratified K rows, context-derived
                        normalization stats (the deployable baseline used in
                        the earlier pilots).
- strat_rows_poolnorm:  same K rows, pool-derived normalization stats
                        (isolates the statistics effect from learning).
- kmeans_rows:          class-conditional k-means medoid rows (geometric
                        control), context-derived stats.
- latent_joint:         K latent slots optimized on the full pool (per-task
                        compiled context; ICD-style but in token space).
- latent_shard*_*:      pool split into S shards; K/S slots compiled per
                        shard fully independently; serving context is the
                        union (fixed total K). Merge probe.
- latent_shard4_concat: per-shard K slots, concatenated (4K serving tokens);
                        the TACO chunk-and-stitch analogue.
- latent_shuffled:      negative control, slots optimized against shuffled
                        pool labels.

Latent slots live in the post-enc_norm token space (512-d) with fixed class
scalars, so K latent slots cost exactly what K raw rows cost at serving time.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

from benchmark_context_sweep import (
    DatasetBundle,
    build_datasets,
    class_allocations,
    predictive_metrics,
    select_kmeans_medoid,
    synchronize,
    timed_call,
)
from benchmark_context_depth_grid import (
    development_split,
    evaluate_metrics,
    fit_temperature,
    fixed_subset,
    nested_stratified_indices,
    set_global_seed,
)
from latent_context_runtime import TabDPTLatentRuntime
from tabdpt.utils import generate_random_permutation, pad_x

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "results" / "latent_context_raw.csv"
DEFAULT_METADATA = ROOT / "results" / "latent_context_metadata.json"
DEFAULT_ERRORS = ROOT / "results" / "latent_context_errors.jsonl"
DEFAULT_HISTORY = ROOT / "results" / "latent_context_compile_history.jsonl"

LATENT_STEPS = 400
LATENT_LR = 3e-2
LATENT_BATCH = 512
PRECISION = "bf16_flash"


@dataclass
class ResultRow:
    dataset: str
    method: str
    requested_k: str
    serving_slots: int
    n_shards: int
    shard_mode: str
    seed: int
    n_context_pool: int
    n_validation_used: int
    n_test_quality: int
    n_features: int
    n_classes: int
    selection_seconds: float
    compile_seconds: float
    compile_parallel_seconds: float
    optimize_steps: int
    final_train_nll: float
    task_state_bytes: int
    first_query_seconds: float
    warm_q1_seconds: float
    warm_q100_seconds: float
    warm_q1000_seconds: float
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
    parser.add_argument("--budgets", nargs="+", type=int, default=[16, 64, 128, 256])
    parser.add_argument("--shard-budgets", nargs="+", type=int, default=[64, 128])
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--validation-limit", type=int, default=512)
    parser.add_argument("--quality-limit", type=int, default=1000)
    parser.add_argument("--timing-repeats", type=int, default=2)
    parser.add_argument("--latent-steps", type=int, default=LATENT_STEPS)
    parser.add_argument("--latent-lr", type=float, default=LATENT_LR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


# ----------------------------------------------------------------------
# sharding
# ----------------------------------------------------------------------
def balanced_shards(y: np.ndarray, n_shards: int, seed: int) -> list[np.ndarray]:
    """Class-stratified round-robin assignment into equal shards."""
    rng = np.random.default_rng(seed + 7717)
    buckets: list[list[int]] = [[] for _ in range(n_shards)]
    cursor = 0
    for label in np.unique(y):
        members = rng.permutation(np.flatnonzero(y == label))
        for index in members:
            buckets[cursor % n_shards].append(int(index))
            cursor += 1
    return [np.sort(np.asarray(b, dtype=int)) for b in buckets]


def class_split_shards(y: np.ndarray, n_shards: int) -> list[np.ndarray]:
    """Assign whole classes to shards greedily by row count (disjoint labels)."""
    labels, counts = np.unique(y, return_counts=True)
    order = np.argsort(-counts)
    shard_labels: list[list[int]] = [[] for _ in range(n_shards)]
    shard_load = np.zeros(n_shards, dtype=int)
    for position in order:
        target = int(np.argmin(shard_load))
        shard_labels[target].append(int(labels[position]))
        shard_load[target] += int(counts[position])
    shards = []
    for members in shard_labels:
        mask = np.isin(y, members)
        shards.append(np.flatnonzero(mask))
    return [s for s in shards if len(s) > 0]


def shard_slot_quotas(shards: list[np.ndarray], total_slots: int) -> list[int]:
    quotas = [total_slots // len(shards)] * len(shards)
    for i in range(total_slots - sum(quotas)):
        quotas[i] += 1
    return [min(q, len(s)) for q, s in zip(quotas, shards)]


# ----------------------------------------------------------------------
# per-(dataset, seed) prepared tensors
# ----------------------------------------------------------------------
class ConditionData:
    def __init__(
        self,
        runtime: TabDPTLatentRuntime,
        bundle: DatasetBundle,
        seed: int,
        validation_fraction: float,
        validation_limit: int,
        quality_limit: int,
    ) -> None:
        from sklearn.preprocessing import StandardScaler

        self.frame_preprocessor = None
        if getattr(bundle, "raw_X_train", None) is not None:
            from sklearn.model_selection import train_test_split
            from frame_preprocessing import fit_frame_preprocessor
            pool_idx, val_idx = train_test_split(
                np.arange(len(bundle.y_train)), test_size=validation_fraction,
                stratify=bundle.y_train, random_state=3031)
            max_features = getattr(bundle.preprocessor, "max_features", 100)
            self.frame_preprocessor = fit_frame_preprocessor(
                bundle.raw_X_train.iloc[pool_idx], max_features=max_features)
            X_pool = self.frame_preprocessor.transform(bundle.raw_X_train.iloc[pool_idx])
            X_val_all = self.frame_preprocessor.transform(bundle.raw_X_train.iloc[val_idx])
            X_test_all = self.frame_preprocessor.transform(bundle.raw_X_test)
            y_pool, y_val_all = bundle.y_train[pool_idx], bundle.y_train[val_idx]
        else:
            X_pool, X_val_all, y_pool, y_val_all = development_split(
                bundle, validation_fraction)
            X_test_all = bundle.X_test
        X_val, y_val = fixed_subset(X_val_all, y_val_all, validation_limit, seed=5050)
        X_test, y_test = fixed_subset(
            X_test_all, bundle.y_test, quality_limit, seed=4040
        )
        self.y_pool = y_pool
        self.y_val = y_val
        self.y_test = y_test
        self.n_classes = len(np.unique(y_pool))
        self.n_features = X_pool.shape[1]

        scaler = StandardScaler().fit(X_pool)
        perm = generate_random_permutation(self.n_features, seed).numpy()

        def prepare(X: np.ndarray) -> torch.Tensor:
            arr = scaler.transform(X).astype(np.float32)[:, perm]
            return torch.from_numpy(arr).to(runtime.device)

        self.X_pool_dev = prepare(X_pool)
        self.X_val_dev = prepare(X_val)
        self.X_test_dev = prepare(X_test)
        self.runtime = runtime

        stacked = pad_x(
            torch.cat([self.X_pool_dev, self.X_val_dev, self.X_test_dev]),
            runtime.max_features,
        )
        norm = runtime.model_preprocess(stacked, stats_rows=len(y_pool))
        tokens = runtime.encode_rows(norm)
        n_pool, n_val = len(y_pool), len(y_val)
        self.pool_tokens = tokens[:n_pool].contiguous()
        self.val_tokens = tokens[n_pool : n_pool + n_val].contiguous()
        self.test_tokens = tokens[n_pool + n_val :].contiguous()
        self.pool_y_dev = torch.from_numpy(y_pool.astype(np.float32)).to(
            runtime.device
        )

    def ctxnorm_tokens(
        self, selected: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tokens where normalization statistics come from the K rows only."""
        runtime = self.runtime
        k = len(selected)
        stacked = pad_x(
            torch.cat(
                [self.X_pool_dev[selected], self.X_val_dev, self.X_test_dev]
            ),
            runtime.max_features,
        )
        norm = runtime.model_preprocess(stacked, stats_rows=k)
        tokens = runtime.encode_rows(norm)
        n_val = self.val_tokens.shape[0]
        return (
            tokens[:k].contiguous(),
            tokens[k : k + n_val].contiguous(),
            tokens[k + n_val :].contiguous(),
        )


# ----------------------------------------------------------------------
# bookkeeping
# ----------------------------------------------------------------------
def condition_key(dataset: str, method: str, requested_k: str, seed: int):
    return dataset, method, requested_k, seed


def load_completed(path: Path) -> set:
    if not path.exists():
        return set()
    frame = pd.read_csv(path, dtype={"requested_k": str})
    return {
        condition_key(str(r.dataset), str(r.method), str(r.requested_k), int(r.seed))
        for r in frame.itertuples(index=False)
    }


def append_result(path: Path, row: ResultRow) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([asdict(row)]).to_csv(
        path, mode="a", header=not path.exists(), index=False
    )


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


# ----------------------------------------------------------------------
# evaluation of one prepared context
# ----------------------------------------------------------------------
def evaluate_context(
    runtime: TabDPTLatentRuntime,
    data: ConditionData,
    ctx_tokens: torch.Tensor,
    ctx_y: torch.Tensor,
    val_tokens: torch.Tensor,
    test_tokens: torch.Tensor,
    timing_repeats: int,
) -> dict:
    n_classes = data.n_classes
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    _, first_query_seconds = timed_call(
        lambda: runtime.forward_tokens(
            ctx_tokens, ctx_y, test_tokens[:1], n_classes, precision=PRECISION
        ),
        cuda=True,
    )
    val_log_probs = (
        runtime.forward_tokens(
            ctx_tokens, ctx_y, val_tokens, n_classes, precision=PRECISION
        )
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    temperature = fit_temperature(val_log_probs, data.y_val)
    test_log_probs = (
        runtime.forward_tokens(
            ctx_tokens, ctx_y, test_tokens, n_classes, precision=PRECISION
        )
        .cpu()
        .numpy()
        .astype(np.float64)
    )
    validation_raw, validation_cal = evaluate_metrics(
        data.y_val, val_log_probs, temperature
    )
    test_raw, test_cal = evaluate_metrics(data.y_test, test_log_probs, temperature)

    warm: dict[int, float] = {}
    for q in (1, 100, 1000):
        if len(test_tokens) >= q:
            queries = test_tokens[:q]
        else:
            reps = int(np.ceil(q / len(test_tokens)))
            queries = test_tokens.repeat(reps, 1)[:q]
        runtime.forward_tokens(
            ctx_tokens, ctx_y, queries, n_classes, precision=PRECISION
        )
        synchronize(True)
        times = []
        for _ in range(timing_repeats):
            _, elapsed = timed_call(
                lambda queries=queries: runtime.forward_tokens(
                    ctx_tokens, ctx_y, queries, n_classes, precision=PRECISION
                ),
                cuda=True,
            )
            times.append(elapsed)
        warm[q] = float(np.median(times))

    return {
        "first_query_seconds": first_query_seconds,
        "warm": warm,
        "temperature": temperature,
        "validation_raw": validation_raw,
        "validation_cal": validation_cal,
        "test_raw": test_raw,
        "test_cal": test_cal,
        "gpu_peak": int(torch.cuda.max_memory_allocated()),
    }


def make_row(
    *,
    bundle: DatasetBundle,
    data: ConditionData,
    method: str,
    requested_k: str,
    serving_slots: int,
    n_shards: int,
    shard_mode: str,
    seed: int,
    selection_seconds: float,
    compile_seconds: float,
    compile_parallel_seconds: float,
    optimize_steps: int,
    final_train_nll: float,
    task_state_bytes: int,
    evaluation: dict,
) -> ResultRow:
    process = psutil.Process()
    return ResultRow(
        dataset=bundle.name,
        method=method,
        requested_k=requested_k,
        serving_slots=serving_slots,
        n_shards=n_shards,
        shard_mode=shard_mode,
        seed=seed,
        n_context_pool=len(data.y_pool),
        n_validation_used=len(data.y_val),
        n_test_quality=len(data.y_test),
        n_features=data.n_features,
        n_classes=data.n_classes,
        selection_seconds=selection_seconds,
        compile_seconds=compile_seconds,
        compile_parallel_seconds=compile_parallel_seconds,
        optimize_steps=optimize_steps,
        final_train_nll=final_train_nll,
        task_state_bytes=task_state_bytes,
        first_query_seconds=evaluation["first_query_seconds"],
        warm_q1_seconds=evaluation["warm"][1],
        warm_q100_seconds=evaluation["warm"][100],
        warm_q1000_seconds=evaluation["warm"][1000],
        temperature=evaluation["temperature"],
        validation_accuracy_raw=evaluation["validation_raw"][0],
        validation_roc_auc_raw=evaluation["validation_raw"][1],
        validation_log_loss_raw=evaluation["validation_raw"][2],
        validation_accuracy_calibrated=evaluation["validation_cal"][0],
        validation_roc_auc_calibrated=evaluation["validation_cal"][1],
        validation_log_loss_calibrated=evaluation["validation_cal"][2],
        test_accuracy_raw=evaluation["test_raw"][0],
        test_roc_auc_raw=evaluation["test_raw"][1],
        test_log_loss_raw=evaluation["test_raw"][2],
        test_accuracy_calibrated=evaluation["test_cal"][0],
        test_roc_auc_calibrated=evaluation["test_cal"][1],
        test_log_loss_calibrated=evaluation["test_cal"][2],
        gpu_peak_predict_bytes=evaluation["gpu_peak"],
        rss_after_predict_bytes=process.memory_info().rss,
        status="ok",
    )


def rows_state_bytes(k: int, n_features: int) -> int:
    return int(k * (n_features + 1) * 4)


def latent_state_bytes(slots: int, d: int) -> int:
    return int(slots * (d + 1) * 4)


# ----------------------------------------------------------------------
# main grid
# ----------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if args.smoke:
        args.datasets = ["breast_cancer"]
        args.budgets = [16, 64]
        args.shard_budgets = [64]
        args.seeds = [42]
        args.latent_steps = 60
        args.output = ROOT / "results" / "smoke_latent_context_raw.csv"
        args.metadata = ROOT / "results" / "smoke_latent_context_metadata.json"
        args.errors = ROOT / "results" / "smoke_latent_context_errors.jsonl"
        args.history = ROOT / "results" / "smoke_latent_context_history.jsonl"

    if args.overwrite:
        for path in (args.output, args.metadata, args.errors, args.history):
            if path.exists():
                path.unlink()

    datasets = build_datasets()
    set_global_seed(args.seeds[0])
    print("Loading TabDPT checkpoint...", flush=True)
    runtime = TabDPTLatentRuntime()

    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    packages = {}
    for name in ["torch", "numpy", "pandas", "sklearn", "scipy", "tabdpt"]:
        module = __import__(name)
        packages[name] = getattr(module, "__version__", "unknown")
    args.metadata.write_text(
        json.dumps(
            {
                "created_at_utc": time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                ),
                "command_args": {
                    k: str(v) for k, v in vars(args).items()
                },
                "platform": platform.platform(),
                "python": platform.python_version(),
                "gpu": torch.cuda.get_device_name(0),
                "packages": packages,
                "protocol": {
                    "precision": PRECISION,
                    "latent_steps": args.latent_steps,
                    "latent_lr": args.latent_lr,
                    "latent_batch": LATENT_BATCH,
                    "latent_objective": "pool NLL, fixed step budget, final iterate",
                    "latent_space": "post enc_norm token space (512-d) + fixed class scalar",
                    "no_validation_selection_for_latents": True,
                    "temperature_calibration": "single scalar on held-out training slice",
                    "test_set_used_for_selection": False,
                    "validation_split_seed": 3031,
                    "shard_normalization": (
                        "global pool moments (exactly mergeable statistics); "
                        "slot optimization strictly per shard"
                    ),
                },
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    completed = load_completed(args.output)
    print(f"Resuming with {len(completed)} completed conditions", flush=True)

    for dataset_name in args.datasets:
        bundle = datasets[dataset_name]
        for seed in args.seeds:
            set_global_seed(seed)
            data = ConditionData(
                runtime,
                bundle,
                seed,
                args.validation_fraction,
                args.validation_limit,
                args.quality_limit,
            )
            n_pool = len(data.y_pool)
            d = runtime.d
            print(
                f"\n{dataset_name}/seed={seed}: pool={n_pool}, "
                f"C={data.n_classes}, F={data.n_features}",
                flush=True,
            )

            def run_and_record(
                method: str,
                requested_k: str,
                builder,
            ) -> None:
                key = condition_key(dataset_name, method, requested_k, seed)
                if key in completed:
                    return
                label = f"{dataset_name}/{method}/K={requested_k}/seed={seed}"
                try:
                    set_global_seed(seed)
                    payload = builder()
                    evaluation = evaluate_context(
                        runtime,
                        data,
                        payload["ctx_tokens"],
                        payload["ctx_y"],
                        payload.get("val_tokens", data.val_tokens),
                        payload.get("test_tokens", data.test_tokens),
                        args.timing_repeats,
                    )
                    row = make_row(
                        bundle=bundle,
                        data=data,
                        method=method,
                        requested_k=requested_k,
                        serving_slots=payload["ctx_tokens"].shape[0],
                        n_shards=payload.get("n_shards", 1),
                        shard_mode=payload.get("shard_mode", "none"),
                        seed=seed,
                        selection_seconds=payload.get("selection_seconds", 0.0),
                        compile_seconds=payload.get("compile_seconds", 0.0),
                        compile_parallel_seconds=payload.get(
                            "compile_parallel_seconds", 0.0
                        ),
                        optimize_steps=payload.get("optimize_steps", 0),
                        final_train_nll=payload.get(
                            "final_train_nll", float("nan")
                        ),
                        task_state_bytes=payload["task_state_bytes"],
                        evaluation=evaluation,
                    )
                    append_result(args.output, row)
                    completed.add(key)
                    print(
                        f"  OK {label}: slots={row.serving_slots} "
                        f"testAUC={row.test_roc_auc_calibrated:.4f} "
                        f"testNLL={row.test_log_loss_calibrated:.4f} "
                        f"warmQ100={row.warm_q100_seconds*1e3:.2f}ms "
                        f"compile={row.compile_seconds:.1f}s",
                        flush=True,
                    )
                except Exception as exc:
                    append_jsonl(
                        args.errors,
                        {
                            "condition": label,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        },
                    )
                    print(f"  ERROR {label}: {exc}", flush=True)
                    gc.collect()
                    torch.cuda.empty_cache()

            def compile_on_subset(
                subset: np.ndarray,
                slots: int,
                compile_seed: int,
                labels_override: np.ndarray | None = None,
            ):
                y_subset = (
                    data.y_pool[subset]
                    if labels_override is None
                    else labels_override[subset]
                )
                local_init = nested_stratified_indices(
                    y_subset, slots, compile_seed
                )
                subset_tokens = data.pool_tokens[subset]
                subset_y = torch.from_numpy(
                    y_subset.astype(np.float32)
                ).to(runtime.device)
                result = runtime.compile_latents(
                    subset_tokens,
                    subset_y,
                    local_init,
                    data.n_classes,
                    steps=args.latent_steps,
                    lr=args.latent_lr,
                    batch_size=LATENT_BATCH,
                    seed=compile_seed,
                    precision=PRECISION,
                    eval_every=max(50, args.latent_steps // 8),
                    eval_tokens=data.val_tokens,
                    eval_y=torch.from_numpy(
                        data.y_val.astype(np.int64)
                    ).to(runtime.device),
                )
                return result

            # ---------------- full-context reference ----------------
            run_and_record(
                "full",
                "full",
                lambda: {
                    "ctx_tokens": data.pool_tokens,
                    "ctx_y": data.pool_y_dev,
                    "task_state_bytes": rows_state_bytes(
                        n_pool, data.n_features
                    ),
                },
            )

            # ---------------- matched-K arms ----------------
            for k in args.budgets:
                if k >= n_pool:
                    continue
                requested = str(k)

                def strat_ctxnorm(k=k):
                    t0 = time.perf_counter()
                    sel = nested_stratified_indices(data.y_pool, k, seed)
                    sel_seconds = time.perf_counter() - t0
                    ctx, val_tok, test_tok = data.ctxnorm_tokens(sel)
                    return {
                        "ctx_tokens": ctx,
                        "ctx_y": data.pool_y_dev[sel],
                        "val_tokens": val_tok,
                        "test_tokens": test_tok,
                        "selection_seconds": sel_seconds,
                        "task_state_bytes": rows_state_bytes(
                            k, data.n_features
                        ),
                    }

                run_and_record("strat_rows", requested, strat_ctxnorm)

                def strat_poolnorm(k=k):
                    t0 = time.perf_counter()
                    sel = nested_stratified_indices(data.y_pool, k, seed)
                    sel_seconds = time.perf_counter() - t0
                    return {
                        "ctx_tokens": data.pool_tokens[sel],
                        "ctx_y": data.pool_y_dev[sel],
                        "selection_seconds": sel_seconds,
                        "task_state_bytes": rows_state_bytes(
                            k, data.n_features
                        ),
                    }

                run_and_record("strat_rows_poolnorm", requested, strat_poolnorm)

                def kmeans_ctxnorm(k=k):
                    X_pool_np = data.X_pool_dev.cpu().numpy()
                    t0 = time.perf_counter()
                    sel = select_kmeans_medoid(X_pool_np, data.y_pool, k, seed)
                    sel_seconds = time.perf_counter() - t0
                    ctx, val_tok, test_tok = data.ctxnorm_tokens(sel)
                    return {
                        "ctx_tokens": ctx,
                        "ctx_y": data.pool_y_dev[sel],
                        "val_tokens": val_tok,
                        "test_tokens": test_tok,
                        "selection_seconds": sel_seconds,
                        "task_state_bytes": rows_state_bytes(
                            k, data.n_features
                        ),
                    }

                run_and_record("kmeans_rows", requested, kmeans_ctxnorm)

                def latent_joint(k=k):
                    result = compile_on_subset(
                        np.arange(n_pool), k, seed * 1000 + k
                    )
                    append_jsonl(
                        args.history,
                        {
                            "dataset": dataset_name,
                            "method": "latent_joint",
                            "k": k,
                            "seed": seed,
                            "history": result.history,
                        },
                    )
                    return {
                        "ctx_tokens": result.tokens,
                        "ctx_y": result.slot_labels,
                        "compile_seconds": result.optimize_seconds,
                        "compile_parallel_seconds": result.optimize_seconds,
                        "optimize_steps": result.steps,
                        "final_train_nll": result.final_train_nll,
                        "task_state_bytes": latent_state_bytes(k, d),
                    }

                run_and_record("latent_joint", requested, latent_joint)

            # ---------------- shard merge probes ----------------
            shard_specs: list[tuple[str, int, str, int]] = []
            for k in args.shard_budgets:
                if k >= n_pool:
                    continue
                shard_specs.append((f"latent_shard2_balanced", 2, "balanced", k))
                shard_specs.append((f"latent_shard4_balanced", 4, "balanced", k))
                if k == min(args.shard_budgets):
                    shard_specs.append(
                        (f"latent_shard2_classsplit", 2, "classsplit", k)
                    )

            for method, n_shards, mode, k in shard_specs:
                def sharded(k=k, n_shards=n_shards, mode=mode):
                    if mode == "balanced":
                        shards = balanced_shards(data.y_pool, n_shards, seed)
                    else:
                        shards = class_split_shards(data.y_pool, n_shards)
                    quotas = shard_slot_quotas(shards, k)
                    tokens_list, labels_list = [], []
                    times = []
                    train_nll = []
                    for shard_index, (shard, quota) in enumerate(
                        zip(shards, quotas)
                    ):
                        if quota == 0:
                            continue
                        result = compile_on_subset(
                            shard,
                            quota,
                            seed * 1000 + k + 17 * (shard_index + 1),
                        )
                        tokens_list.append(result.tokens)
                        labels_list.append(result.slot_labels)
                        times.append(result.optimize_seconds)
                        train_nll.append(result.final_train_nll)
                    ctx = torch.cat(tokens_list, dim=0)
                    return {
                        "ctx_tokens": ctx,
                        "ctx_y": torch.cat(labels_list, dim=0),
                        "n_shards": n_shards,
                        "shard_mode": mode,
                        "compile_seconds": float(sum(times)),
                        "compile_parallel_seconds": float(max(times)),
                        "optimize_steps": args.latent_steps,
                        "final_train_nll": float(np.mean(train_nll)),
                        "task_state_bytes": latent_state_bytes(
                            ctx.shape[0], d
                        ),
                    }

                run_and_record(method, str(k), sharded)

            # concat arm: per-shard K slots, serving 4K tokens (chunk-and-stitch)
            concat_k = min(args.shard_budgets)
            if concat_k < n_pool:
                def concat4(k=concat_k):
                    shards = balanced_shards(data.y_pool, 4, seed)
                    tokens_list, labels_list, times = [], [], []
                    for shard_index, shard in enumerate(shards):
                        quota = min(k, len(shard))
                        result = compile_on_subset(
                            shard, quota, seed * 1000 + k + 917 * (shard_index + 1)
                        )
                        tokens_list.append(result.tokens)
                        labels_list.append(result.slot_labels)
                        times.append(result.optimize_seconds)
                    ctx = torch.cat(tokens_list, dim=0)
                    return {
                        "ctx_tokens": ctx,
                        "ctx_y": torch.cat(labels_list, dim=0),
                        "n_shards": 4,
                        "shard_mode": "balanced_concat",
                        "compile_seconds": float(sum(times)),
                        "compile_parallel_seconds": float(max(times)),
                        "optimize_steps": args.latent_steps,
                        "task_state_bytes": latent_state_bytes(ctx.shape[0], d),
                    }

                run_and_record("latent_shard4_concat", str(concat_k), concat4)

            # negative control: labels shuffled for compilation (seed 42 only)
            if seed == 42 and 64 < n_pool:
                def shuffled(k=64):
                    rng = np.random.default_rng(seed + 31337)
                    y_shuffled = rng.permutation(data.y_pool)
                    result = compile_on_subset(
                        np.arange(n_pool),
                        k,
                        seed * 1000 + 555,
                        labels_override=y_shuffled,
                    )
                    return {
                        "ctx_tokens": result.tokens,
                        "ctx_y": result.slot_labels,
                        "compile_seconds": result.optimize_seconds,
                        "compile_parallel_seconds": result.optimize_seconds,
                        "optimize_steps": result.steps,
                        "final_train_nll": result.final_train_nll,
                        "task_state_bytes": latent_state_bytes(k, d),
                    }

                run_and_record("latent_shuffled", "64", shuffled)

            del data
            gc.collect()
            torch.cuda.empty_cache()

    print(f"\nGrid complete: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
