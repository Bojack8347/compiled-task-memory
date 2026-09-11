#!/usr/bin/env python3
"""Large-N regime: where compression stops being optional.

Everything so far is capped at 16k training rows — the regime where tuned
trees win and full context is affordable. This benchmark scales the training
pool (16k -> 64k -> 256k -> full) on four large OpenML datasets and measures,
per cell:

  ours_128_s50      : compiled slots — compile cost is O(1) in N (fixed
                      512-row loss batches), serving fixed at 128 tokens
  rows_128          : stratified rows control
  tabdpt_full       : uncached full-context serving via the shared runtime
                      (the per-batch recompute cost that grows with N)
  kv_dense          : exact KV-cached serving (only N <= 64k — the cache is
                      O(N*L*d): ~38 GB at 581k, itself the scaling argument)
  xgb_default, catboost_default (CPU deployment reference)

Metrics: test AUC (4k stratified holdout), prep/fit seconds, subsequent
1000-query seconds, state bytes. Single seed (42): at these scales
seed noise is second-order; noted in the write-up.
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark_context_sweep import DatasetBundle, predictive_metrics, timed_call
from benchmark_context_depth_grid import (
    fit_temperature,
    fixed_subset,
    nested_stratified_indices,
    probabilities,
    set_global_seed,
)
from benchmark_latent_context import ConditionData
from latent_context_runtime import TabDPTLatentRuntime
from frame_preprocessing import make_frame_bundle, processed_cache_dir, read_frame_bundle, refit_bundle
from sparse_context_runtime import SparseContextServer

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "results" / "large_n_cache"
DEFAULT_OUTPUT = ROOT / "results" / "large_n_raw.csv"
DEFAULT_ERRORS = ROOT / "results" / "large_n_errors.jsonl"
SEED = 42
LARGE_DATASETS = [
    (1596, "covertype"),
    (1169, "airlines"),
    (23512, "higgs98k"),
    (41150, "miniboone"),
]
N_LEVELS = [16000, 64000, 256000, None]  # None = all available


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERRORS)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_large(verbose=True, *, subset=None, test_size=8000, max_features=None) -> dict[str, DatasetBundle]:
    cache_dir = processed_cache_dir("large_n", test_size=test_size, max_features=max_features,
                                    min_class_count=50, split_seed=2027,
                                    datasets=LARGE_DATASETS,
                                    subset=sorted(set(subset)) if subset is not None else None)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split
    for data_id, name in LARGE_DATASETS:
        if subset is not None and name not in subset:
            continue
        path = cache_dir / f"{name}.pkl"
        if path.exists():
            out[name] = read_frame_bundle(path)
            continue
        try:
            fetched = fetch_openml(data_id=data_id, as_frame=True,
                                   data_home=str(ROOT / ".cache" / "sklearn"), parser="auto")
            frame = fetched.frame
            target = fetched.target_names[0]
            frame = frame.dropna(subset=[target])
            y, _ = pd.factorize(frame[target])
            X = frame.drop(columns=[target])
            labels, counts = np.unique(y, return_counts=True)
            mask = np.isin(y, labels[counts >= 50])
            X, y = X.loc[mask], np.searchsorted(np.unique(y[mask]), y[mask])
            X_train, X_test, y_train, y_test = train_test_split(
                X, y.astype(np.int64), test_size=test_size, stratify=y, random_state=2027)
            bundle = make_frame_bundle(name, X_train, X_test, y_train, y_test,
                                       f"openml:{data_id}", max_features=max_features)
            path.write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
            out[name] = bundle
            if verbose:
                print(f"  {name}: train={len(y_train)} F={bundle.X_train.shape[1]} "
                      f"C={len(np.unique(y_train))}", flush=True)
        except Exception as exc:
            print(f"  SKIP {name}: {exc}", flush=True)
    if subset is not None and set(subset) - set(out):
        raise ValueError(f"Requested large tasks unavailable: {sorted(set(subset) - set(out))}")
    return out


def main() -> int:
    args = parse_args()
    if args.overwrite:
        for path in (args.output, args.errors):
            if path.exists():
                path.unlink()
    datasets = load_large()
    if args.smoke:
        datasets = {k: datasets[k] for k in list(datasets)[:1]}
    set_global_seed(SEED)
    runtime = TabDPTLatentRuntime()
    server = SparseContextServer(runtime)
    rows_out: list[dict] = []
    done = set()
    if args.output.exists() and not args.overwrite:
        rows_out = pd.read_csv(args.output).to_dict("records")
        done = {(r["dataset"], r["n_pool"], r["arm"]) for r in rows_out}

    for name in sorted(datasets):
        bundle = datasets[name]
        max_n = len(bundle.y_train)
        levels = sorted({min(n or max_n, max_n) for n in N_LEVELS})
        if args.smoke:
            levels = levels[:2]
        for n_pool in levels:
            sub_bundle = bundle
            if n_pool < max_n:
                idx = nested_stratified_indices(bundle.y_train, n_pool, SEED)
                sub_bundle = refit_bundle(bundle, idx, max_features=None)
            X_test_np, y_test = fixed_subset(sub_bundle.X_test, sub_bundle.y_test, 4000,
                                             seed=4040)
            print(f"\n=== {name} N={n_pool} ===", flush=True)
            try:
                set_global_seed(SEED)
                data = ConditionData(runtime, sub_bundle, SEED, 0.05, 512, 4000)
            except Exception as exc:
                print(f"  SETUP ERROR: {exc}", flush=True)
                continue
            n_classes = data.n_classes

            def emit(arm, out):
                if (name, n_pool, arm) in done:
                    return
                acc, auc, ll = predictive_metrics(
                    y_test[: len(out["proba"])], out["proba"])
                rows_out.append({
                    "dataset": name, "n_pool": n_pool, "arm": arm,
                    "fit_seconds": out.get("fit_seconds", 0.0),
                    "subsequent_seconds": out.get("subseq_seconds", float("nan")),
                    "state_bytes": out.get("state_bytes", -1),
                    "test_auc": auc, "test_acc": acc, "test_logloss": ll,
                })
                done.add((name, n_pool, arm))
                pd.DataFrame(rows_out).to_csv(args.output, index=False)
                print(f"  OK {arm}: AUC={auc:.4f} "
                      f"fit={out.get('fit_seconds', 0):.1f}s "
                      f"subseq={out.get('subseq_seconds', float('nan'))*1e3:.0f}ms",
                      flush=True)

            def runtime_eval(ctx, ctx_y, fit_seconds, state_bytes):
                val_lp = runtime.forward_tokens(
                    ctx, ctx_y, data.val_tokens, n_classes
                ).cpu().numpy().astype(np.float64)
                temp = fit_temperature(val_lp, data.y_val)
                test_lp = runtime.forward_tokens(
                    ctx, ctx_y, data.test_tokens, n_classes
                ).cpu().numpy().astype(np.float64)
                queries = data.test_tokens[:1000]
                runtime.forward_tokens(ctx, ctx_y, queries, n_classes)
                times = []
                for _ in range(2):
                    _, el = timed_call(lambda: runtime.forward_tokens(
                        ctx, ctx_y, queries, n_classes), cuda=True)
                    times.append(el)
                return {"proba": probabilities(test_lp, temp),
                        "fit_seconds": fit_seconds,
                        "subseq_seconds": float(np.median(times)),
                        "state_bytes": state_bytes}

            try:
                if (name, n_pool, "ours_128_s50") not in done:
                    set_global_seed(SEED)
                    t0 = time.perf_counter()
                    init = nested_stratified_indices(data.y_pool, 128, SEED)
                    result = runtime.compile_latents(
                        data.pool_tokens, data.pool_y_dev, init, n_classes,
                        steps=50, lr=3e-2, batch_size=512, seed=SEED,
                        eval_every=0)
                    torch.cuda.synchronize()
                    emit("ours_128_s50", runtime_eval(
                        result.tokens, result.slot_labels,
                        time.perf_counter() - t0,
                        128 * (bundle.X_train.shape[1] + 1) * 4))
                if (name, n_pool, "rows_128") not in done:
                    sel = nested_stratified_indices(data.y_pool, 128, SEED)
                    sel_t = torch.as_tensor(sel, device=runtime.device)
                    emit("rows_128", runtime_eval(
                        data.pool_tokens[sel_t], data.pool_y_dev[sel_t], 0.0,
                        128 * (bundle.X_train.shape[1] + 1) * 4))
                if (name, n_pool, "tabdpt_full") not in done:
                    emit("tabdpt_full", runtime_eval(
                        data.pool_tokens, data.pool_y_dev, 0.0,
                        n_pool * (bundle.X_train.shape[1] + 1) * 4))
                if n_pool <= 64000 and (name, n_pool, "kv_dense") not in done:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, cache_seconds = timed_call(
                            lambda: server.build_cache(
                                data.pool_tokens, data.pool_y_dev), cuda=True)

                    def serve(tokens):
                        with torch.autocast(device_type="cuda",
                                            dtype=torch.bfloat16):
                            lp, _ = server.query_forward(tokens, n_classes)
                        return lp.float().cpu().numpy().astype(np.float64)

                    val_lp = serve(data.val_tokens)
                    temp = fit_temperature(val_lp, data.y_val)
                    test_lp = serve(data.test_tokens)
                    serve(data.test_tokens[:1000])
                    times = []
                    for _ in range(2):
                        _, el = timed_call(
                            lambda: serve(data.test_tokens[:1000]), cuda=True)
                        times.append(el)
                    emit("kv_dense", {
                        "proba": probabilities(test_lp, temp),
                        "fit_seconds": cache_seconds,
                        "subseq_seconds": float(np.median(times)),
                        "state_bytes": server.cache_bytes()})

                for kind, arm in (("xgb", "xgb_default"), ("cat", "catboost_default")):
                    if (name, n_pool, arm) in done:
                        continue
                    if kind == "xgb":
                        from xgboost import XGBClassifier
                        model = XGBClassifier(n_estimators=300,
                                              tree_method="hist", n_jobs=10,
                                              random_state=SEED)
                    else:
                        from catboost import CatBoostClassifier
                        model = CatBoostClassifier(iterations=300,
                                                   verbose=False,
                                                   random_seed=SEED,
                                                   thread_count=10)
                    Xp = sub_bundle.X_train
                    yp = sub_bundle.y_train
                    _, fit_seconds = timed_call(
                        lambda: (model.fit(Xp, yp), np.empty(0))[1], cuda=False)
                    proba, _ = timed_call(
                        lambda: model.predict_proba(X_test_np), cuda=False)
                    times = []
                    for _ in range(2):
                        _, el = timed_call(lambda: model.predict_proba(
                            X_test_np[:1000]), cuda=False)
                        times.append(el)
                    emit(arm, {"proba": np.asarray(proba),
                               "fit_seconds": fit_seconds,
                               "subseq_seconds": float(np.median(times)),
                               "state_bytes": -1})
            except Exception as exc:
                with args.errors.open("a") as handle:
                    handle.write(json.dumps({
                        "condition": f"{name}/{n_pool}", "error": str(exc),
                        "traceback": traceback.format_exc()}) + "\n")
                print(f"  ERROR: {exc}", flush=True)
            del data
            gc.collect(); torch.cuda.empty_cache()
    print(f"\nDone: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
