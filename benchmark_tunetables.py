#!/usr/bin/env python3
"""TuneTables (Feuer et al., 2024) as a real baseline, run from the authors'
released code (github.com/penfever/TuneTables, bundled TabPFN v1 checkpoint
`prior_diff_real_checkpoint_n_0_epoch_42.cpkt`).

This is the nearest prior method to ours: per-dataset prompt tuning of a frozen
PFN, where `tuned_prompt_size` is exactly our budget K. We run it on the same
35 TabArena fold-0 tasks, the same DatasetBundle every other arm receives, and
the same class-preserving 2,000-row test cap (seed 4040), scoring OvR-macro AUC
with `predictive_metrics` like every other arm.

Arms:
  tunetables_pt10   : the authors' default prompt size (10)
  tunetables_pt512  : matched to our headline budget K=512

Run with the TuneTables environment, from the repo root:
    .venv_tt/bin/python benchmark_tunetables.py [--smoke] [--sizes 10 512]

Environment notes (all recorded in the release):
  * TuneTables is installed in a separate venv (.venv_tt) that sees the main
    venv's torch/numpy via a .pth file; its own pins (numpy<=1.26, sklearn<=1.4)
    are not satisfiable alongside the backbones we compare against.
  * Two upstream compatibility patches were needed and are shipped as a diff:
    (a) `layer.py` imported `Optional` from `torch.nn.modules.transformer`,
        which torch >= 2.2 no longer re-exports (it is imported from typing
        two lines below, so the fix is to drop it from that import);
    (b) `train.py` read the worker count as `num_workers` while the config
        plumbing supplies `workers`, so `--workers` was dead and a crashing
        loader worker could not be disabled.
  Neither patch touches the method, the objective, or any hyperparameter.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
from release_paths import tunetables_package, tunetables_checkpoint
SCRATCH = Path(os.environ.get("TT_SCRATCH", str(ROOT / ".cache/tunetables")))
TT_PKG = tunetables_package()
CKPT = tunetables_checkpoint()
OUTPUT = ROOT / "results" / "tunetables_raw.csv"
ERRORS = ROOT / "results" / "tunetables_errors.jsonl"
LOGDIR = SCRATCH / "tt_logs"
SEEDS = [41, 42, 43]
TEST_CAP, TEST_CAP_SEED = 2000, 4040

# `tunetables` ships bare `priors`/`utils` imports that only resolve when its
# own package directory is on sys.path.
sys.path.insert(0, str(TT_PKG))

from benchmark_context_depth_grid import fixed_subset, set_global_seed  # noqa: E402
from benchmark_context_sweep import predictive_metrics, repeated_queries, timed_call  # noqa: E402
from tabarena_suite import build_tabarena_datasets  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=int, default=[10, 512],
                   help="tuned_prompt_size values (our K)")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def tt_args(prompt_size: int, seed: int) -> dict:
    """The authors' released defaults verbatim, with only budget/seed/paths set.

    Layering: the training CLI's defaults fill fields that
    `TuneTablesClassifier.get_default_config` does not set (its released
    wrapper omits a few that `reload_config` reads, e.g. `linear`), then that
    method's own values are applied on top so the recipe is theirs, not ours.
    """
    sys.argv = ["benchmark_tunetables"]
    from tunetables.train_loop import parse_args as tt_parse_args
    from tunetables.scripts.transformer_prediction_interface import TuneTablesClassifier

    base = {k: v for k, v in vars(tt_parse_args()).items()}

    class _Args:
        pass

    released = TuneTablesClassifier.get_default_config(None, _Args())
    base.update({k: v for k, v in vars(released).items()})

    # only budget, seed, paths and logging are ours
    base.update(dict(
        tuned_prompt_size=prompt_size, seed=seed, workers=0, data_path="",
        resume=str(CKPT), save_path=str(LOGDIR), wandb_log=False, verbose=False,
    ))
    return base


def main() -> int:
    args = parse_args()
    if args.overwrite:
        for f in (OUTPUT, ERRORS):
            if f.exists():
                f.unlink()
    LOGDIR.mkdir(parents=True, exist_ok=True)
    if not CKPT.exists():
        raise SystemExit(f"TuneTables checkpoint not found at {CKPT}")

    from tunetables.scripts.transformer_prediction_interface import TuneTablesClassifier

    datasets = build_tabarena_datasets(verbose=False)
    names = sorted(datasets)
    seeds = args.seeds
    if args.smoke:
        names, seeds = names[:1], seeds[:1]
    print(f"{len(names)} datasets x {len(args.sizes)} sizes x {len(seeds)} seeds",
          flush=True)

    rows, done = [], set()
    if OUTPUT.exists() and not args.overwrite:
        rows = pd.read_csv(OUTPUT).to_dict("records")
        done = {(r["dataset"], r["arm"], r["seed"]) for r in rows}

    for name in names:
        bundle = datasets[name]
        X_test_np, y_test = fixed_subset(bundle.X_test, bundle.y_test,
                                         TEST_CAP, seed=TEST_CAP_SEED)
        X_test_np = np.ascontiguousarray(X_test_np, np.float32)
        n_classes = len(np.unique(bundle.y_train))
        for size in args.sizes:
            arm = f"tunetables_pt{size}"
            for seed in seeds:
                if (name, arm, seed) in done:
                    continue
                label = f"{name}/{arm}/s{seed}"
                try:
                    set_global_seed(seed)
                    clf = TuneTablesClassifier(user_args=tt_args(size, seed))
                    t0 = time.perf_counter()
                    clf.fit(bundle.X_train, bundle.y_train)
                    fit_seconds = time.perf_counter() - t0
                    # TuneTables' released `predict_proba` re-runs its whole data
                    # pipeline on the query set (it re-splits internally), so a
                    # single-row call is impossible by construction and the
                    # steady-state number below includes query preprocessing.
                    first = float("nan")
                    proba, _ = timed_call(
                        lambda: clf.predict_proba(X_test_np), cuda=True)
                    Xq = repeated_queries(X_test_np, 1000)
                    times = []
                    for _ in range(2):
                        _, el = timed_call(
                            lambda: clf.predict_proba(Xq), cuda=True)
                        times.append(el)
                    proba = np.asarray(proba, np.float64)[:len(y_test), :n_classes]
                    proba = np.clip(proba, 1e-9, 1.0)
                    proba /= proba.sum(1, keepdims=True)
                    acc, auc, ll = predictive_metrics(y_test, proba)
                    rows.append({
                        "dataset": name, "arm": arm, "prompt_size": size,
                        "seed": seed, "n_train": int(len(bundle.y_train)),
                        "n_classes": int(n_classes),
                        "fit_seconds": fit_seconds, "first_seconds": first,
                        "subsequent_seconds": float(np.median(times)),
                        "test_auc": auc, "test_acc": acc, "test_logloss": ll})
                    done.add((name, arm, seed))
                    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
                    print(f"  OK {label}: AUC={auc:.4f} fit={fit_seconds:.0f}s "
                          f"serve={np.median(times)*1e3:.0f} ms/1k", flush=True)
                    del clf
                except Exception as exc:
                    with ERRORS.open("a") as h:
                        h.write(json.dumps({
                            "condition": label, "error": str(exc),
                            "traceback": traceback.format_exc()}) + "\n")
                    print(f"  ERROR {label}: {exc}", flush=True)
                gc.collect()
                try:
                    import torch
                    torch.cuda.empty_cache()
                except Exception:
                    pass
    print(f"Done: {OUTPUT} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
