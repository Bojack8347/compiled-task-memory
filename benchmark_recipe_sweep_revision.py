#!/usr/bin/env python3
"""Does the teacher advantage survive giving each objective its own best recipe?

The matched-context factorial fixes steps=100 and lr=0.03 for every arm. A
reviewer can therefore object that CE+KL only wins because CE at that recipe
overfits, and that a shorter or gentler CE schedule would close the gap. This
harness answers that directly: it sweeps optimization steps and learning rate
for BOTH objectives, selects each arm's recipe on the held-out 15% validation
partition, and reports the corresponding test AUC. The comparison of interest
is then best-CE versus best-CE+KL, not one shared recipe.

Everything else is inherited from the matched-context protocol so the two are
comparable: same checkpoint, same fold-0 tasks, same seeds, same 85/15 split,
same train-only preprocessing, same warm start, same minibatch stream, same
2-fold OOF teacher, same evaluation temperature. Cached teachers, initial rows
and split indices are reused from the source protocol when present and are
verified against a freshly recomputed split before use.

Minibatches are nested by construction: a run of S steps consumes the first S
draws of one seeded stream, so slicing a long stream reproduces a short run
exactly. The cosine schedule is NOT nested (T_max = S), so every step budget is
a separate optimization run rather than a checkpoint of a longer one.

Run with .venv_tt/bin/python (the TuneTables environment), from the repo root:
    .venv_tt/bin/python benchmark_recipe_sweep_revision.py [--shard i --num-shards n]

Timing columns here are diagnostic only: shards may share the GPU.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from benchmark_context_depth_grid import fixed_subset
from benchmark_context_sweep import predictive_metrics
from benchmark_matched_context_revision import fitted_arrays, oof_teacher, set_seed
from tabarena_suite import build_tabarena_datasets
from tunetables_matched_runtime import (
    DEFAULT_CHECKPOINT, FrozenTuneTablesRuntime, checkpoint_sha256,
    compile_context, stratified_indices,
)

ROOT = Path(__file__).resolve().parent
SOURCE_PROTOCOL = ROOT / "results/review_revision/matched_context/da511c696d054bb4"
FIELDS = ["protocol_id", "dataset", "fold", "seed", "space", "kl_weight", "budget", "steps",
          "learning_rate", "n_train", "n_validation", "n_test", "n_features", "n_classes",
          "fit_seconds", "teacher_seconds", "val_auc", "val_acc", "val_logloss",
          "test_auc", "test_acc", "test_logloss", "initial_loss", "final_loss",
          "teacher_source", "initial_source"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    p.add_argument("--steps-grid", nargs="+", type=int, default=[25, 50, 100, 200, 400])
    p.add_argument("--lr-grid", nargs="+", type=float, default=[0.01, 0.03, 0.1])
    p.add_argument("--spaces", nargs="+", default=["feature", "embedding"])
    p.add_argument("--kl-weights", nargs="+", type=float, default=[0.0, 1.0])
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--max-train", type=int, default=16000)
    p.add_argument("--test-cap", type=int, default=2000)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--source-protocol", type=Path, default=SOURCE_PROTOCOL)
    p.add_argument("--output-dir", type=Path,
                   default=ROOT / "results/review_revision/recipe_sweep")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    return p.parse_args()


def elapsed_call(function, device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    value = function()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return value, time.perf_counter() - start


def metrics(y_true, probabilities):
    """Returns (acc, auc, logloss); AUC is nan when a split lacks a class."""
    try:
        return predictive_metrics(y_true, probabilities)
    except Exception:
        return float("nan"), float("nan"), float("nan")


def main() -> int:
    args = parse_args()
    torch.set_num_threads(4)
    max_steps = max(args.steps_grid)
    protocol = {
        "version": "recipe_sweep_best_vs_best_v1",
        "purpose": "per-objective selection of steps and learning rate on the held-out 15% partition",
        "source_protocol": args.source_protocol.name,
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
        "fold": args.fold, "max_train": args.max_train, "test_cap": args.test_cap,
        "budget": args.budget, "batch_size": args.batch_size,
        "seeds": sorted(args.seeds), "steps_grid": sorted(args.steps_grid),
        "lr_grid": sorted(args.lr_grid), "spaces": sorted(args.spaces),
        "kl_weights": sorted(args.kl_weights),
        "validation_fraction": .15, "validation_seed_offset": 171,
        "selection": "argmax validation AUC within (dataset, seed, space, kl_weight); test AUC reported at that recipe",
        "optimizer": "Adam, cosine decay to .05*lr over the run's own step budget, clip_grad_norm1, no early stop",
        "minibatches": "one seeded stream (seed+481); a run of S steps uses its first S draws",
        "teacher": "2-fold stratified OOF, reused from the source protocol when the split matches",
        "evaluation_temperature": .8,
        "timing_status": "diagnostic only; shards may share the GPU",
        "source_sha256": {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in
                          ["benchmark_recipe_sweep_revision.py", "tunetables_matched_runtime.py",
                           "benchmark_matched_context_revision.py", "frame_preprocessing.py"]},
        "torch": torch.__version__, "numpy": np.__version__,
    }
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_dir / protocol_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    table_path = output / f"results_shard{args.shard}.csv"

    done = set()
    if table_path.exists():
        for r in pd.read_csv(table_path).itertuples():
            done.add((r.dataset, int(r.seed), r.space, float(r.kl_weight),
                      float(r.learning_rate), int(r.steps)))

    bundles = build_tabarena_datasets(subset=args.datasets, fold=args.fold,
                                      max_train=args.max_train, verbose=False)
    names = sorted(bundles)
    names = [n for i, n in enumerate(names) if i % args.num_shards == args.shard]
    runtime = FrozenTuneTablesRuntime(args.checkpoint, args.device)
    print(f"Protocol {protocol_id} shard {args.shard}/{args.num_shards}: "
          f"{len(names)} datasets, {len(done)} rows already done -> {table_path}", flush=True)

    errors = 0
    for name in names:
        bundle = bundles[name]
        for seed in args.seeds:
            try:
                set_seed(seed)
                y_all = np.asarray(bundle.y_train, dtype=np.int64)
                n_classes = len(np.unique(y_all))
                fit_indices, val_indices = train_test_split(
                    np.arange(len(y_all)), test_size=.15, random_state=seed + 171, stratify=y_all)
                test_indices, test_y = fixed_subset(np.arange(len(bundle.y_test)), bundle.y_test,
                                                    args.test_cap, 4040)
                test_frame = bundle.raw_X_test.iloc[test_indices]
                (train_np, all_np, test_np), _, _ = fitted_arrays(
                    bundle.raw_X_train.iloc[fit_indices], bundle.raw_X_train, test_frame)
                X = runtime.tensor(train_np)
                queries = runtime.tensor(test_np)
                val_queries = runtime.tensor(all_np[val_indices])
                val_y = y_all[val_indices]
                y_np = y_all[fit_indices]
                y = runtime.tensor(y_np, torch.long)

                # Reuse the source protocol's cached teacher and warm start when the
                # split it was computed under is identical to the one recomputed here.
                cell = args.source_protocol / "artifacts" / name / str(seed)
                teacher_np, teacher_seconds, teacher_source = None, 0., "recomputed"
                split_file = cell / "split_indices.npz"
                teacher_file = cell / "oof_teacher.npz"
                if split_file.exists() and teacher_file.exists():
                    saved = np.load(split_file)
                    if (np.array_equal(saved["fit"], fit_indices)
                            and np.array_equal(saved["validation"], val_indices)):
                        data = np.load(teacher_file)
                        if data["probabilities"].shape == (len(y_np), n_classes):
                            teacher_np = data["probabilities"]
                            teacher_seconds = float(data["teacher_seconds"])
                            teacher_source = "source_protocol_cache"
                if teacher_np is None:
                    (teacher_np, _, _), teacher_seconds = elapsed_call(
                        lambda: oof_teacher(runtime, bundle.raw_X_train.iloc[fit_indices]
                                            .reset_index(drop=True), y_np, seed, n_classes),
                        args.device)
                teacher = runtime.tensor(teacher_np)

                initial_file = cell / f"initial_K{args.budget}.npy"
                initial = stratified_indices(y_np, args.budget, seed)
                initial_source = "recomputed"
                if initial_file.exists() and np.array_equal(np.load(initial_file), initial):
                    initial_source = "source_protocol_cache"

                rng = np.random.default_rng(seed + 481)
                all_batches = [rng.choice(len(y), min(args.batch_size, len(y)), replace=False)
                               for _ in range(max_steps)]

                base = dict(protocol_id=protocol_id, dataset=name, fold=args.fold, seed=seed,
                            budget=args.budget, n_train=len(y_np), n_validation=len(val_indices),
                            n_test=len(test_y), n_features=int(X.shape[1]), n_classes=n_classes,
                            teacher_source=teacher_source, initial_source=initial_source)

                for space in args.spaces:
                    for weight in args.kl_weights:
                        for lr in args.lr_grid:
                            for steps in sorted(args.steps_grid):
                                key = (name, seed, space, float(weight), float(lr), int(steps))
                                if key in done:
                                    continue
                                (values, labels, losses), fit_seconds = elapsed_call(
                                    lambda: compile_context(runtime, X, y, teacher, initial,
                                                            all_batches[:steps], space, weight, lr),
                                    args.device)
                                val_p = runtime.predict(values, labels, val_queries, n_classes, space)
                                test_p = runtime.predict(values, labels, queries, n_classes, space)
                                v_acc, v_auc, v_ll = metrics(val_y, val_p.cpu().numpy())
                                t_acc, t_auc, t_ll = metrics(test_y, test_p.cpu().numpy())
                                row = {**base, "space": space, "kl_weight": float(weight),
                                       "steps": int(steps), "learning_rate": float(lr),
                                       "fit_seconds": fit_seconds,
                                       "teacher_seconds": teacher_seconds if weight else 0.,
                                       "val_auc": v_auc, "val_acc": v_acc, "val_logloss": v_ll,
                                       "test_auc": t_auc, "test_acc": t_acc, "test_logloss": t_ll,
                                       **(losses or {})}
                                new_file = not table_path.exists()
                                with table_path.open("a", newline="") as handle:
                                    writer = csv.DictWriter(handle, fieldnames=FIELDS)
                                    if new_file:
                                        writer.writeheader()
                                    writer.writerow(row)
                                    handle.flush()
                                    os.fsync(handle.fileno())
                                done.add(key)
                                del values, labels
                print(f"OK {name} s{seed}: {len(args.spaces)}x{len(args.kl_weights)}x"
                      f"{len(args.lr_grid)}x{len(args.steps_grid)} cells "
                      f"(teacher={teacher_source})", flush=True)
                del X, queries, val_queries, teacher
            except Exception as exc:
                errors += 1
                with (output / f"errors_shard{args.shard}.jsonl").open("a") as handle:
                    handle.write(json.dumps({"dataset": name, "seed": seed, "error": repr(exc),
                                             "traceback": traceback.format_exc()}) + "\n")
                print(f"ERROR {name} s{seed}: {exc}", flush=True)
            finally:
                gc.collect()
                if str(args.device).startswith("cuda"):
                    torch.cuda.empty_cache()
    print(f"Shard {args.shard} complete: {len(done)} rows, {errors} failed cells", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
