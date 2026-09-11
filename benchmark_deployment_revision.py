#!/usr/bin/env python3
"""Combined KL+nested+merge+delete deployment workload on real TabArena tasks.

Fixed fold-0 training-only calibration rows are nondeletable and excluded from
all learning contexts. Four independent arriving shards share only this fixed
preprocessor and class vocabulary. All raw-query serving times include feature
transformation and encoding. Delete timers include rebuilding the root.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from deployment_memory_revision import (
    CalibrationEncoder, DeploymentMemory, compile_leaf,
    ordered_stratified_indices, synchronize, tensor_bytes,
)
from latent_context_runtime import TabDPTLatentRuntime
from sparse_context_runtime import SparseContextServer
from tabarena_suite import build_tabarena_datasets


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--max-datasets", type=int, default=8)
    p.add_argument("--min-train", type=int, default=4000)
    p.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    p.add_argument("--orders", nargs="+", default=["iid", "classsorted"])
    p.add_argument("--levels", nargs="+", type=int, default=[128, 256, 512])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--calibration-rows", type=int, default=512)
    p.add_argument("--test-cap", type=int, default=2000)
    p.add_argument("--timing-repeats", type=int, default=3)
    p.add_argument("--output-dir", type=Path,
                   default=Path("results/review_revision/deployment"))
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--max-train", type=int, default=None,
                   help="Cap training rows (stratified, seed 2027). Default: the suite's own cap.")
    p.add_argument("--large-tables", action="store_true",
                   help="Load the large-table bundles (covertype/airlines/higgs98k/miniboone) "
                        "instead of the TabArena suite, to measure the storage crossover.")
    return p.parse_args()


def scores(log_probs, y, n_classes):
    p = log_probs.detach().float().cpu().exp().numpy()
    p = p / p.sum(axis=1, keepdims=True)
    valid = []
    for c in range(n_classes):
        binary = np.asarray(y) == c
        if binary.any() and (~binary).any():
            valid.append(roc_auc_score(binary, p[:, c]))
    auc = float(np.mean(valid)) if valid else float("nan")
    return {"auc": auc, "accuracy": float(accuracy_score(y, p.argmax(1))),
            "log_loss": float(log_loss(y, p, labels=np.arange(n_classes))),
            "auc_classes_evaluable": len(valid)}


def measure(predict, frame, repeats):
    # Each timed call starts from raw values. Exactly 1,000 rows are presented;
    # repetition of a small test set is used only for timing, never for quality.
    one = frame.iloc[:1]
    thousand = frame.iloc[np.arange(1000) % len(frame)]
    result = {}
    for name, query in [("batch1_seconds", one),
                        ("batch1000_seconds", thousand)]:
        predict(query)
        synchronize()
        times = []
        for _ in range(repeats):
            synchronize()
            start = time.perf_counter()
            predict(query)
            synchronize()
            times.append(time.perf_counter()-start)
        result[name] = float(np.median(times))
    return result


def evaluate(predict, test_frame, y_test, n_classes, repeats,
             prequential_frame=None, prequential_y=None):
    result = scores(predict(test_frame), y_test, n_classes)
    result.update(measure(predict, test_frame, repeats))
    if prequential_frame is not None:
        preq = scores(predict(prequential_frame), prequential_y, n_classes)
        result["prequential_auc"] = preq["auc"]
        result["prequential_log_loss"] = preq["log_loss"]
        result["prequential_auc_classes_evaluable"] = preq["auc_classes_evaluable"]
    return result


def select_test(y, cap):
    if len(y) <= cap:
        return np.arange(len(y))
    chosen, _ = train_test_split(np.arange(len(y)), train_size=cap,
                                 stratify=y, random_state=4040)
    return np.sort(chosen)


def verify_artifact(memory, runtime, probe, path, deleted_id):
    original = {k: memory.predict(probe, runtime, k) for k in memory.levels}
    payload_bytes = memory.export(path)
    # Only held-out test values and expected outputs enter the probe file.
    with path.with_suffix(".probe.pkl").open("wb") as f:
        pickle.dump({"raw_test_frame": probe, "expected_log_probs": {
            k: p.detach().cpu().numpy() for k, p in original.items()}}, f, protocol=5)
    # Reconstruct exclusively from the file and the shared frozen backbone.
    loaded = DeploymentMemory.load(path, runtime.device)
    assert deleted_id not in loaded.leaves
    assert all(leaf != deleted_id for leaf, _ in loaded.root_lineage)
    errors = {str(k): float((loaded.predict(probe, runtime, k)-p).abs().max())
              for k, p in original.items()}
    if max(errors.values()) > 1e-6:
        raise AssertionError(f"Export/reload prediction drift: {errors}")
    # Independent reconstruction from the surviving leaves in reverse arrival
    # order checks that deletion leaves no stale root or ordering dependence.
    rebuilt = DeploymentMemory(loaded.encoder, loaded.n_classes, loaded.levels,
                               loaded.merge_seed)
    for leaf in reversed(list(loaded.leaves.values())):
        rebuilt.add(leaf.cpu_copy())
    if not torch.equal(rebuilt.root_tokens, loaded.root_tokens.cpu()):
        raise AssertionError("Surviving-leaf reconstruction differs")
    assert rebuilt.root_lineage == loaded.root_lineage
    return {"artifact_bytes": payload_bytes, "export_reload_max_logprob_error":
            max(errors.values()), "surviving_leaf_reconstruction_equal": True,
            "deleted_leaf_absent": True, "audit_scope":
            "exact root reconstruction from independent surviving leaves under fixed calibration; no privacy claim"}


def subsample_bundle(bundle, max_train, seed=2027):
    """Class-stratified training cap that keeps the raw frame and labels aligned."""
    y = np.asarray(bundle.y_train)
    if max_train is None or len(y) <= max_train:
        return bundle
    keep, _ = train_test_split(np.arange(len(y)), train_size=max_train,
                               stratify=y, random_state=seed)
    keep = np.sort(keep)
    return replace(bundle, y_train=y[keep],
                   X_train=None if bundle.X_train is None else bundle.X_train[keep],
                   raw_X_train=bundle.raw_X_train.iloc[keep].reset_index(drop=True))


def run_condition(args, runtime, name, bundle, seed, order, emit):
    raw_train = bundle.raw_X_train
    raw_test = bundle.raw_X_test
    if raw_train is None or raw_test is None:
        raise ValueError("Raw frames are required; processed arrays are forbidden")
    y_all = bundle.y_train
    all_indices = np.arange(len(y_all))
    # Natural-group orders take their calibration rows and arriving blocks from the
    # pre-locked manifest instead of a fresh stratified split, so whole real groups
    # stay intact and the quarantined calibration remainder never enters a leaf.
    natural = order in ("grouped", "groupediid")
    partition_provenance = quarantine = locked_blocks = None
    if natural:
        from grouped_merge_confirmation_partition import (
            load_locked_candidates, partition_for_dataset)
        record = next((r for r in load_locked_candidates()["candidate_records"]
                       if r["dataset"] == name), None)
        if record is None:
            raise ValueError(f"{name} is not in the locked natural-group manifest")
        calibration, locked_blocks, quarantine, partition_provenance = partition_for_dataset(
            bundle, record, seed, "grouped" if order == "grouped" else "iid")
        pool = np.sort(np.concatenate(locked_blocks))
    else:
        calibration, pool = train_test_split(
            all_indices, train_size=args.calibration_rows,
            stratify=y_all, random_state=2027)
        calibration = np.sort(calibration)
    class_vocabulary = np.unique(y_all[calibration])
    if not np.array_equal(class_vocabulary, np.unique(y_all)):
        raise ValueError("Calibration must cover the complete class vocabulary")
    if not np.array_equal(class_vocabulary, np.arange(len(class_vocabulary))):
        raise ValueError("Class codes must be consecutive, starting at zero")
    n_classes = len(class_vocabulary)
    runtime._deployment_n_classes = n_classes
    synchronize()
    start = time.perf_counter()
    encoder = CalibrationEncoder.fit(raw_train.iloc[calibration], runtime)
    synchronize()
    preprocessing_seconds = time.perf_counter()-start
    rng = np.random.default_rng(seed)
    if natural:
        batches = [np.asarray(b) for b in locked_blocks]
        if len(batches) != args.shards:
            raise ValueError("Locked natural-group blocks do not match the shard count")
    elif order == "iid":
        batches = np.array_split(rng.permutation(pool), args.shards)
    elif order == "classsorted":
        arrival = pool[np.argsort(y_all[pool]+rng.uniform(0, .5, len(pool)))]
        batches = np.array_split(arrival, args.shards)
    else:
        raise ValueError(order)
    if min(map(len, batches)) < max(args.levels):
        raise ValueError("Insufficient rows for full-budget independent shards")
    test_idx = select_test(bundle.y_test, args.test_cap)
    test_frame, y_test = raw_test.iloc[test_idx], bundle.y_test[test_idx]
    memory = DeploymentMemory(encoder, n_classes, args.levels, merge_seed=seed)
    live = {}
    fingerprints = {}
    common = {"dataset": name, "seed": seed, "order": order,
              "steps": args.steps, "kl_weight": 1., "n_classes": n_classes,
              "n_calibration": len(calibration),
              "calibration_digest": hashlib.sha256(calibration.tobytes()).hexdigest(),
              "calibration_fit_seconds": preprocessing_seconds,
              "n_test": len(y_test), "preprocessing_bytes": encoder.state_bytes,
              "n_quarantined": 0 if quarantine is None else int(len(quarantine)),
              "protocol": ("locked-natural-group-blocks-v1" if natural
                           else "fixed-calibration-isolated-KL-nested-v1")}


    def eval_state(event, step, update_stats, next_batch=None):
        retained = np.concatenate([live[k] for k in sorted(live)])
        retained_frame = raw_train.iloc[retained]
        retained_y = y_all[retained]
        raw_retained_bytes = len(pickle.dumps(retained_frame, protocol=5)) + retained_y.nbytes
        preq_frame = None if next_batch is None else raw_train.iloc[next_batch]
        preq_y = None if next_batch is None else y_all[next_batch]
        base = {**common, "event": event, "step": step,
                "n_retained_rows": len(retained), **memory.state_accounting()}

        def record(arm, k, predictor, extra):
            metrics = evaluate(predictor, test_frame, y_test, n_classes,
                               args.timing_repeats, preq_frame, preq_y)
            emit({**base, "arm": arm, "k": k, **metrics, **extra})

        for k in args.levels:
            record("compiled_tree", k,
                   lambda frame, k=k: memory.predict(frame, runtime, k),
                   {**update_stats, "serving_context_bytes":
                    k*(runtime.d+1)*4, "retained_raw_bytes": 0})

        # Matched K selected rows, retaining source rows to permit exact refill.
        synchronize()
        start = time.perf_counter()
        chosen = ordered_stratified_indices(retained_y, max(args.levels), seed)
        selected_tokens = encoder.encode(retained_frame.iloc[chosen], runtime)
        selected_labels = torch.as_tensor(retained_y[chosen], device=runtime.device,
                                           dtype=torch.float32)
        synchronize()
        rows_update_seconds = time.perf_counter()-start
        for k in args.levels:
            def rows_predict(frame, k=k):
                return runtime.forward_tokens(selected_tokens[:k], selected_labels[:k],
                    encoder.encode(frame, runtime), n_classes)
            record("selected_rows", k, rows_predict,
                   {"update_seconds": rows_update_seconds,
                    "serving_context_bytes": k*(runtime.d+1)*4,
                    "retained_raw_bytes": raw_retained_bytes,
                    "leaf_tensor_bytes": 0, "n_leaves": 0,
                    "root_tensor_bytes": max(args.levels)*(runtime.d+1)*4,
                    "artifact_bytes": float("nan"),
                    "retained_tensor_and_preprocessing_bytes":
                    max(args.levels)*(runtime.d+1)*4+encoder.state_bytes})

        del selected_tokens, selected_labels
        # Time full-row encoding independently: the full-context baseline does
        # not pay for the preceding selected-row baseline's sampling work.
        server = SparseContextServer(runtime)
        synchronize()
        full_update_start = time.perf_counter()
        tokens = encoder.encode(retained_frame, runtime)
        labels = torch.as_tensor(retained_y, device=runtime.device, dtype=torch.float32)
        synchronize()
        full_encoding_seconds = time.perf_counter()-full_update_start
        start = time.perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            server.build_cache(tokens, labels)
        synchronize()
        cache_build_seconds = time.perf_counter()-start
        def full_predict(frame):
            encoded = encoder.encode(frame, runtime)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return server.query_forward(encoded, n_classes)[0].float()
        record("cached_full_context", 0, full_predict,
               {"update_seconds": cache_build_seconds+full_encoding_seconds,
                "encoding_seconds": full_encoding_seconds,
                "cache_build_seconds": cache_build_seconds,
                "serving_context_bytes": server.cache_bytes(),
                "retained_raw_bytes": raw_retained_bytes,
                "leaf_tensor_bytes": 0, "n_leaves": 0, "root_tensor_bytes": 0,
                "artifact_bytes": float("nan"),
                "retained_tensor_and_preprocessing_bytes": server.cache_bytes()+
                tensor_bytes(tokens)+tensor_bytes(labels)+encoder.state_bytes})
        del server, tokens, labels

        # Retained-data upper bound receives the identical KL+nested recipe.
        joint, joint_stats = compile_leaf(
            runtime, encoder, retained_frame, retained_y, leaf_id="joint",
            seed=seed*10000+9000+step, levels=tuple(args.levels), steps=args.steps)
        for k in args.levels:
            def joint_predict(frame, k=k):
                return runtime.forward_tokens(joint.tokens[:k], joint.labels[:k],
                    encoder.encode(frame, runtime), n_classes)
            record("retained_data_recompile", k, joint_predict,
                   {**joint_stats, "update_seconds": joint_stats["compile_seconds"],
                    "serving_context_bytes": k*(runtime.d+1)*4,
                    "retained_raw_bytes": raw_retained_bytes,
                    "leaf_tensor_bytes": 0, "n_leaves": 0,
                    "root_tensor_bytes": tensor_bytes(joint.tokens)+tensor_bytes(joint.labels),
                    "artifact_bytes": float("nan"),
                    "retained_tensor_and_preprocessing_bytes":
                    tensor_bytes(joint.tokens)+tensor_bytes(joint.labels)+encoder.state_bytes})

    for step, batch in enumerate(batches):
        leaf_id = f"batch-{step}"
        leaf, stats = compile_leaf(
            runtime, encoder, raw_train.iloc[batch], y_all[batch],
            leaf_id=leaf_id, seed=seed*10000+step, levels=tuple(args.levels),
            steps=args.steps)
        merge_seconds = memory.add(leaf)
        live[leaf_id] = batch
        fingerprints[leaf_id] = leaf.fingerprint()
        stats.update({"merge_seconds": merge_seconds,
                      "update_seconds": stats["compile_seconds"]+merge_seconds})
        eval_state("arrival", step, stats,
                   batches[step+1] if step+1 < len(batches) else None)

    deleted_id = "batch-0"
    delete_seconds = memory.delete(deleted_id)
    del live[deleted_id]
    for leaf_id, leaf in memory.leaves.items():
        if leaf.fingerprint() != fingerprints[leaf_id]:
            raise AssertionError("Surviving leaf changed during deletion")
    artifact_path = args.output_dir/"artifacts"/f"{name}-{order}-{seed}.pkl"
    audit = verify_artifact(memory, runtime, test_frame.iloc[:32], artifact_path,
                            deleted_id)
    eval_state("delete_batch0", args.shards,
               {"delete_to_ready_seconds": delete_seconds,
                "update_seconds": delete_seconds, **audit})
    return {**common, **audit, "condition_complete": True,
            "partition_provenance": partition_provenance,
            "leaf_fingerprints": {k: v for k, v in fingerprints.items()
                                  if k != deleted_id}}


def write_rows_atomic(rows, path):
    """Never expose a truncated ledger while replacing all accumulated rows."""
    temporary = path.with_suffix(path.suffix+".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)


def append_audit_atomic(record, path):
    records = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                old = json.loads(line)
            except json.JSONDecodeError:
                continue
            records[(old["dataset"], old["seed"], old["order"])] = old
    records[(record["dataset"], record["seed"], record["order"])] = record
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text("".join(json.dumps(r)+"\n" for r in records.values()))
    os.replace(temporary, path)


def validated_completed_conditions(rows, audit_path, output_dir, args):
    """An audit marker is valid only with every finite cell and both exports."""
    expected = set()
    for step in range(args.shards+1):
        event = "arrival" if step < args.shards else "delete_batch0"
        for arm in ["compiled_tree", "selected_rows", "retained_data_recompile"]:
            expected.update((event, step, arm, k) for k in args.levels)
        expected.add((event, step, "cached_full_context", 0))
    grouped = {}
    for row in rows:
        key = (row["dataset"], row["seed"], row["order"])
        grouped.setdefault(key, []).append(row)
    complete = set()
    if not audit_path.exists():
        return complete
    for line in audit_path.read_text().splitlines():
        try:
            audit = json.loads(line)
        except json.JSONDecodeError:
            # A crash can interrupt the final append; the condition reruns.
            continue
        if not audit.get("condition_complete"):
            continue
        key = (audit["dataset"], audit["seed"], audit["order"])
        cells = grouped.get(key, [])
        observed = {(r["event"], r["step"], r["arm"], r["k"]) for r in cells}
        artifact = output_dir/"artifacts"/f"{key[0]}-{key[2]}-{key[1]}.pkl"
        if (len(cells) == len(expected) and observed == expected
                and all(np.isfinite(r["auc"]) for r in cells)
                and artifact.exists() and artifact.with_suffix(".probe.pkl").exists()):
            complete.add(key)
    return complete


def main():
    args = options()
    if args.smoke:
        args.max_datasets = 1
        args.seeds = [42]
        args.orders = ["iid"]
        args.steps = 3
        args.test_cap = 128
        args.timing_repeats = 1
    args.levels = sorted(set(args.levels))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table_path = args.output_dir/"deployment_raw.csv"
    audit_path = args.output_dir/"deployment_audit.jsonl"
    error_path = args.output_dir/"deployment_errors.jsonl"
    if args.large_tables:
        from benchmark_large_n import load_large
        datasets = load_large(verbose=False, subset=args.datasets)
    elif args.max_train is not None:
        datasets = build_tabarena_datasets(subset=args.datasets, max_train=args.max_train,
                                           verbose=False)
    else:
        datasets = build_tabarena_datasets(subset=args.datasets, verbose=False)
    if args.max_train is not None:
        datasets = {k: subsample_bundle(b, args.max_train) for k, b in datasets.items()}
    names = [n for n in sorted(datasets) if len(datasets[n].y_train) >= args.min_train]
    names = names[:args.max_datasets]
    if not names:
        raise ValueError("No eligible real tasks")
    if args.datasets is None and len(names) != args.max_datasets:
        raise ValueError("Incomplete eligible cohort; refusing a smaller experiment")
    metadata = {"arguments": {k: str(v) if isinstance(v, Path) else v
                               for k, v in vars(args).items()},
                "datasets": names, "command": sys.argv, "torch": torch.__version__,
                "guarantee": "structural whole-shard removal with fixed calibration",
                "timing": "raw query->transform->encode->prediction; GPU synchronized",
                "limitations": ["Calibration rows are nondeletable and not learning context",
                  "Root context fixed K; total leaf state and rebuild scale with live shards",
                  "No privacy or individual-row unlearning guarantee",
                  "Prequential AUC averages only classes with both outcomes present"]}
    metadata["source_sha256"] = {name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in ["deployment_memory_revision.py", "benchmark_deployment_revision.py",
                     "frame_preprocessing.py", "latent_context_runtime.py"]}
    metadata_path = args.output_dir/"deployment_metadata.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        for key in ["arguments", "datasets", "source_sha256"]:
            if previous.get(key) != metadata.get(key):
                raise ValueError(f"Refusing to resume a different protocol ({key}); use a new output directory")
    metadata_path.write_text(json.dumps(metadata, indent=2))
    rows = pd.read_csv(table_path).to_dict("records") if table_path.exists() else []
    complete = validated_completed_conditions(rows, audit_path, args.output_dir, args)
    print(f"Deployment combined recipe: {names}; seeds={args.seeds}; orders={args.orders}", flush=True)
    runtime = TabDPTLatentRuntime()
    failures = 0
    for name in names:
        for seed in args.seeds:
            for order in args.orders:
                if (name, seed, order) in complete:
                    continue
                # Resume a condition atomically: discard its incomplete rows.
                rows = [r for r in rows if (r["dataset"], r["seed"], r["order"])
                        != (name, seed, order)]
                def emit(row):
                    rows.append(row)
                    write_rows_atomic(rows, table_path)
                    print(f"{name}/{seed}/{order}/{row['event']}/{row['step']} "
                          f"{row['arm']} K={row['k']} AUC={row['auc']:.4f} "
                          f"serve={row['batch1000_seconds']*1000:.1f}ms", flush=True)
                try:
                    audit = run_condition(args, runtime, name, datasets[name],
                                          seed, order, emit)
                    append_audit_atomic(audit, audit_path)
                except Exception as exc:
                    failures += 1
                    with error_path.open("a") as f:
                        f.write(json.dumps({"dataset": name, "seed": seed,
                            "order": order, "error": str(exc),
                            "traceback": traceback.format_exc()})+"\n")
                    traceback.print_exc()
                gc.collect()
                torch.cuda.empty_cache()
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
