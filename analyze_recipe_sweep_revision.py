#!/usr/bin/env python3
"""Best-versus-best analysis of the steps/learning-rate sweep.

The question is whether the teacher advantage survives when each objective is
allowed its own optimization recipe. For every (dataset, seed, space,
objective) we select the (steps, learning rate) with the highest AUC on the
held-out 15% validation partition, then report the test AUC at that recipe.
Selection never sees test labels, and both objectives are selected the same way.

Reported contrasts, each a paired dataset-level bootstrap (canonical
implementation in dataset_statistics.py):
  locked      CE+KL - CE at the manuscript recipe (steps=100, lr=0.03)
  best        CE+KL - CE, each at its own validation-selected recipe
  ce_gain     best CE - locked CE (what tuning alone buys the CE arm)
  klgain      best CE+KL - locked CE+KL

Run with the MAIN venv:
    .venv/bin/python analyze_recipe_sweep_revision.py [--sweep-dir DIR] [--json OUT]
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_statistics import bootstrap_delta

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "results/review_revision/recipe_sweep"
LOCKED_STEPS, LOCKED_LR = 100, 0.03


def load(sweep_dir: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(sweep_dir / "*" / "results_shard*.csv")))
    if not files:
        raise SystemExit(f"No sweep results under {sweep_dir}")
    frame = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    frame = frame.drop_duplicates(
        subset=["dataset", "seed", "space", "kl_weight", "learning_rate", "steps"])
    return frame


def selected(frame: pd.DataFrame, how: str) -> pd.DataFrame:
    """One row per (dataset, seed, space, kl_weight)."""
    keys = ["dataset", "seed", "space", "kl_weight"]
    if how == "locked":
        picked = frame[(frame.steps == LOCKED_STEPS)
                       & (np.isclose(frame.learning_rate, LOCKED_LR))]
        return picked.set_index(keys).sort_index()
    valid = frame[np.isfinite(frame.val_auc)]
    idx = valid.groupby(keys).val_auc.idxmax()
    return valid.loc[idx].set_index(keys).sort_index()


def contrast(a: pd.DataFrame, b: pd.DataFrame, space: str, label: str) -> dict | None:
    """Paired a - b on test AUC, restricted to one context space."""
    aa = a.xs(space, level="space").xs(1.0, level="kl_weight").test_auc
    bb = b.xs(space, level="space").xs(0.0, level="kl_weight").test_auc
    joined = pd.concat([aa.rename("a"), bb.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < 2:
        return None
    out = bootstrap_delta(joined["a"] - joined["b"])
    out["label"], out["space"] = label, space
    return out


def same_arm(a: pd.DataFrame, b: pd.DataFrame, space: str, weight: float,
             label: str) -> dict | None:
    aa = a.xs(space, level="space").xs(weight, level="kl_weight").test_auc
    bb = b.xs(space, level="space").xs(weight, level="kl_weight").test_auc
    joined = pd.concat([aa.rename("a"), bb.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < 2:
        return None
    out = bootstrap_delta(joined["a"] - joined["b"])
    out["label"], out["space"] = label, space
    return out


def line(tag: str, r: dict | None) -> str:
    if r is None:
        return f"  {tag:34s} insufficient data"
    lo, hi = r["ci95_points"]
    return (f"  {tag:34s} {r['mean_delta_points']:+6.2f} [{lo:+.2f},{hi:+.2f}] "
            f"median {r['median_delta_points']:+6.2f}  win {r['dataset_win_fraction']:.0%}  "
            f"n={r['n_datasets']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    frame = load(args.sweep_dir)
    cells = frame.groupby(["dataset", "seed"]).size()
    expected = (frame.space.nunique() * frame.kl_weight.nunique()
                * frame.learning_rate.nunique() * frame.steps.nunique())
    complete = cells[cells >= expected].index
    print(f"{len(frame)} rows; {frame.dataset.nunique()} datasets; "
          f"{len(complete)}/{len(cells)} (dataset,seed) cells complete at {expected} recipes each")
    frame = frame.set_index(["dataset", "seed"]).loc[complete].reset_index()
    print(f"analysing {frame.dataset.nunique()} datasets with complete cells\n")

    best, lock = selected(frame, "best"), selected(frame, "locked")
    report = {"n_rows": int(len(frame)), "datasets": sorted(frame.dataset.unique()),
              "steps_grid": sorted(frame.steps.unique().tolist()),
              "lr_grid": sorted(frame.learning_rate.unique().tolist()), "contrasts": []}

    for space in sorted(frame.space.unique()):
        print(f"=== {space} space ===")
        rows = [("locked  CE+KL - CE", contrast(lock, lock, space, f"locked_{space}")),
                ("best    CE+KL - CE", contrast(best, best, space, f"best_{space}")),
                ("ce_gain best CE - locked CE",
                 same_arm(best, lock, space, 0.0, f"ce_tuning_gain_{space}")),
                ("klgain  best CE+KL - locked CE+KL",
                 same_arm(best, lock, space, 1.0, f"kl_tuning_gain_{space}"))]
        for tag, r in rows:
            print(line(tag, r))
            if r is not None:
                report["contrasts"].append(r)
        print()

    print("=== selected recipes (share of dataset-seed cells) ===")
    for space in sorted(frame.space.unique()):
        for weight in sorted(frame.kl_weight.unique()):
            sub = best.xs(space, level="space").xs(weight, level="kl_weight")
            if not len(sub):
                continue
            steps = sub.steps.value_counts(normalize=True).sort_index()
            lrs = sub.learning_rate.value_counts(normalize=True).sort_index()
            name = "CE+KL" if weight else "CE   "
            print(f"  {space:9s} {name}  steps " +
                  " ".join(f"{int(k)}:{v:.0%}" for k, v in steps.items()) +
                  "   lr " + " ".join(f"{k:g}:{v:.0%}" for k, v in lrs.items()) +
                  f"   median steps {sub.steps.median():.0f}")
    print()

    print("=== mean test AUC by steps at lr=0.03 (all datasets, both objectives) ===")
    at_lr = frame[np.isclose(frame.learning_rate, LOCKED_LR)]
    table = (at_lr.groupby(["space", "kl_weight", "steps"])
             .test_auc.mean().unstack("steps").round(4))
    print(table.to_string())

    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
