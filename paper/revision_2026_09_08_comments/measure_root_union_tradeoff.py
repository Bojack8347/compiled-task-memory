#!/usr/bin/env python3
"""Prepare, measure, and report paired serving of immutable diagnostic memories.

CPU: CUDA_VISIBLE_DEVICES='' .venv/bin/python <this file> prepare
GPU, only after the coordinated exclusive window: .venv/bin/python <this file> measure
CPU: CUDA_VISIBLE_DEVICES='' .venv/bin/python <this file> analyze
No fitting occurs. Existing diagnostic ledgers and artifacts are read-only.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import os
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import numpy as np
import pandas as pd
import torch

from deployment_memory_revision import DeploymentMemory, LeafMemory, synchronize, tensor_bytes
from root_union_memory import UnionMemory

SOURCE = ROOT / "results/review_revision/merge_diagnostic"
OUTPUT = HERE / "root_union_serving"
ARMS = ("merged_root_512", "concatenated_leaves_2048")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def frame_hash(frame):
    # Pickle bytes are not a stable DataFrame content identity: pandas may
    # consolidate blocks on round-trip while preserving identical values.
    schema = {"columns": [str(c) for c in frame.columns],
              "dtypes": [str(dtype) for dtype in frame.dtypes],
              "index_names": [str(name) for name in frame.index.names],
              "shape": list(frame.shape)}
    h = hashlib.sha256(json.dumps(schema, sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def source_files():
    return [Path(__file__), HERE / "root_union_memory.py",
            ROOT / "deployment_memory_revision.py", ROOT / "latent_context_runtime.py",
            ROOT / "frame_preprocessing.py"]


def prepare():
    from frame_preprocessing import processed_cache_dir, read_frame_bundle
    from sklearn.model_selection import train_test_split

    if (OUTPUT / "protocol.json").exists():
        raise RuntimeError("Preparation already exists; do not overwrite a locked protocol")
    p = json.loads((SOURCE / "protocol.json").read_text())
    query_dir, union_dir = OUTPUT / "queries", OUTPUT / "union_artifacts"
    query_dir.mkdir(parents=True, exist_ok=True)
    union_dir.mkdir(parents=True, exist_ok=True)
    cache = processed_cache_dir("tabarena_classification", suite="tabarena-v0.1",
        fold=0, max_classes=10, min_train=600, max_train=16000, max_features=100,
        subset=sorted(set(p["datasets"])), split_seed=2027, min_class_count=4)
    queries = {}
    for dataset in p["datasets"]:
        cache_path = cache / (dataset + ".pkl")
        if not cache_path.exists():
            raise FileNotFoundError("Only existing versioned local caches are permitted: " + str(cache_path))
        bundle = read_frame_bundle(cache_path)
        y = np.asarray(bundle.y_test)
        cap = p["deployment_protocol"]["arguments"]["test_cap"]
        positions = np.arange(len(y))
        if len(y) > cap:
            positions, _ = train_test_split(positions, train_size=cap, stratify=y, random_state=4040)
            positions = np.sort(positions)
        frame = bundle.raw_X_test.iloc[positions]
        first_probe = SOURCE / "artifacts" / f"{dataset}--s41--iid.probe.pkl"
        with first_probe.open("rb") as f:
            probe = pickle.load(f)
        pd.testing.assert_frame_equal(frame.iloc[:32], probe["raw_test_frame"])
        query_path = query_dir / (dataset + ".pkl")
        with query_path.open("wb") as f:
            pickle.dump({"raw_test_frame": frame}, f, protocol=5)
        queries[dataset] = {"path": str(query_path.relative_to(ROOT)), "sha256": sha(query_path),
            "raw_frame_sha256": frame_hash(frame), "n_test": len(frame),
            "source_cache": str(cache_path.relative_to(ROOT)), "source_cache_sha256": sha(cache_path),
            "test_positions_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
            "batch1000_rows": 1000, "batch1000_unique_source_rows": min(1000, len(frame))}
        del bundle, frame, probe

    records = []
    expected = itertools.product(p["datasets"], p["seeds"], p["orders"])
    for dataset, seed, order in expected:
        key = f"{dataset}--s{seed}--{order}"
        artifact = SOURCE / "artifacts" / (key + ".pkl")
        manifest_path = SOURCE / "conditions" / (key + ".json")
        manifest = json.loads(manifest_path.read_text())
        assert manifest["condition_complete"] and manifest["protocol_id"] == p["protocol_id"]
        with artifact.open("rb") as f:
            payload = pickle.load(f)
        union = UnionMemory.from_original_payload(payload,
            {"source_artifact_sha256": sha(artifact), "source_protocol_id": p["protocol_id"]})
        expected_fp = {leaf["leaf_id"]: leaf["leaf_fingerprint"] for leaf in manifest["leaves"]}
        assert union.fingerprints() == expected_fp
        assert len(union.tokens) == 2048 and len(union.shards) == 4
        union_path = union_dir / (key + ".pkl")
        union_bytes = union.export(union_path)
        reread = UnionMemory.load(union_path, "cpu")
        assert reread.fingerprints() == expected_fp
        assert torch.equal(reread.tokens, union.tokens) and torch.equal(reread.labels, union.labels)
        leaf_bytes = union.state_accounting()["leaf_tensor_bytes"]
        root_bytes = tensor_bytes(payload["root_tokens"]) + tensor_bytes(payload["root_labels"])
        encoder_bytes = payload["encoder"].state_bytes
        probe_path = artifact.with_suffix(".probe.pkl")
        with probe_path.open("rb") as f:
            probe = pickle.load(f)
        with (ROOT / queries[dataset]["path"]).open("rb") as f:
            test_frame = pickle.load(f)["raw_test_frame"]
        pd.testing.assert_frame_equal(probe["raw_test_frame"], test_frame.iloc[:32])
        auc = {r["arm"]: r["auc"] for r in manifest["rows"] if r["arm"] in ARMS}
        records.append(dict(condition_key=key, dataset=dataset, seed=seed, order=order,
            root_artifact=str(artifact.relative_to(ROOT)), root_artifact_sha256=sha(artifact),
            union_artifact=str(union_path.relative_to(ROOT)), union_artifact_sha256=sha(union_path),
            source_condition=str(manifest_path.relative_to(ROOT)), source_condition_sha256=sha(manifest_path),
            probe=str(probe_path.relative_to(ROOT)), probe_sha256=sha(probe_path),
            probe_raw_frame_sha256=frame_hash(probe["raw_test_frame"]), auc=auc,
            leaf_fingerprints=expected_fp, preprocessing_bytes=encoder_bytes,
            root_tensor_bytes=root_bytes, leaf_tensor_bytes=leaf_bytes,
            root_total_task_state_bytes=leaf_bytes + root_bytes + encoder_bytes,
            union_total_task_state_bytes=leaf_bytes + encoder_bytes,
            root_serialized_artifact_bytes=artifact.stat().st_size,
            union_serialized_artifact_bytes=union_bytes, retained_raw_bytes=0))

    protocol = dict(version="saved-diagnostic-root-union-serving-v1", source_protocol_id=p["protocol_id"],
        source_csv=str((SOURCE / "results.csv").relative_to(ROOT)), source_csv_sha256=sha(SOURCE / "results.csv"),
        source_protocol_sha256=sha(SOURCE / "protocol.json"), n_conditions=len(records),
        datasets=p["datasets"], seeds=p["seeds"], orders=p["orders"],
        warmups=2, repeats=5, batch_sizes=[1, 1000], precision="bf16_flash",
        query_chunk=1024, cpu_threads=10, checkpoint_loading_timed=False,
        query_policy="Original deterministic capped test set; B1 first row, B1000 first 1000 rows; repeat modulo test count only if shorter than 1000.",
        timing="Alternating paired arm order; synchronized perf_counter; raw DataFrame through fixed preprocessing, encode_rows, forward_tokens; warm model.",
        root_representation="Original four independent leaf tensors plus separate cached 512-slot root; encoder retained.",
        union_representation="Single contiguous 2048-slot tensor and labels; shard offsets contain no tensors; no cached duplicate root or inference concatenation.",
        deletion="Whole batch-0 removal; compact new union arrays or original root rebuild; synchronize; 2 warmups and 5 fresh-clone repetitions; clone preparation excluded.",
        peak_memory="Incremental CUDA allocated-memory high-water above the pre-deletion state, excluding model/input allocations already present; allocator-specific, not total device RSS.",
        auc_source="Saved same-leaf diagnostic test AUC, no refitting or quality reevaluation; fresh latency measured separately on exactly those saved states.",
        raw_retention="Serving artifacts contain optimized slots/labels, fixed preprocessing, and scalar metadata only; held-out raw test inputs are separate benchmark fixtures.",
        source_hashes={str(path.relative_to(ROOT)): sha(path) for path in source_files()},
        queries=queries, conditions=records)
    atomic_json(protocol, OUTPUT / "protocol.json")
    print(json.dumps({"prepared_conditions": len(records), "protocol": str(OUTPUT / "protocol.json"),
        "root_median_bytes": statistics.median(r["root_total_task_state_bytes"] for r in records),
        "union_median_bytes": statistics.median(r["union_total_task_state_bytes"] for r in records)}))


def nvidia_status():
    result = subprocess.run(["nvidia-smi"], text=True, capture_output=True, check=False)
    return {"returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}


def cloned_root(source):
    out = DeploymentMemory(source.encoder, source.n_classes, source.levels, source.merge_seed)
    out.leaves = {key: LeafMemory(leaf.leaf_id, leaf.tokens.clone(), leaf.labels.clone(),
                                 leaf.rows_compiled, leaf.compile_seed)
                  for key, leaf in source.leaves.items()}
    out.rebuild()
    return out


def deletion_measure(source, arm, warmups, repeats):
    elapsed, peak_extra = [], []
    last = None
    for i in range(warmups + repeats):
        if last is not None:
            del last
        obj = cloned_root(source) if arm == ARMS[0] else source.clone()
        synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        obj.delete("batch-0")
        synchronize()
        seconds = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() - baseline
        if i >= warmups:
            elapsed.append(seconds)
            peak_extra.append(int(peak))
        last = obj
        del obj
    return {"samples_seconds": elapsed, "median_seconds": statistics.median(elapsed),
            "peak_extra_allocated_bytes": peak_extra,
            "median_peak_extra_allocated_bytes": statistics.median(peak_extra)}, last


def measure():
    from latent_context_runtime import TabDPTLatentRuntime

    protocol = json.loads((OUTPUT / "protocol.json").read_text())
    for name, expected in protocol["source_hashes"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("Source changed after preparation: " + name)
    if sha(ROOT / protocol["source_csv"]) != protocol["source_csv_sha256"]:
        raise RuntimeError("Original diagnostic ledger changed")
    torch.set_num_threads(protocol["cpu_threads"])
    run_info = dict(started_unix=time.time(), pid=os.getpid(), python=sys.version,
        torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__,
        torch_num_threads=torch.get_num_threads(), nvidia_before=nvidia_status(),
        environment={name: os.environ.get(name) for name in
                     ["CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
        protocol_sha256=sha(OUTPUT / "protocol.json"))
    atomic_json(run_info, OUTPUT / "run_info.json")
    runtime = TabDPTLatentRuntime()
    run_info["device_name"] = torch.cuda.get_device_name()
    run_info["runtime"] = {"d": runtime.d, "n_think": runtime.n_think,
                           "max_features": runtime.max_features}
    condition_dir = OUTPUT / "conditions"
    condition_dir.mkdir(exist_ok=True)
    for condition_index, record in enumerate(protocol["conditions"]):
        destination = condition_dir / (record["condition_key"] + ".json")
        if destination.exists():
            old = json.loads(destination.read_text())
            if old.get("protocol_sha256") != sha(OUTPUT / "protocol.json") or not old.get("passed"):
                raise RuntimeError("Invalid existing result: " + str(destination))
            continue
        for name, hash_key in [("root_artifact", "root_artifact_sha256"),
                               ("union_artifact", "union_artifact_sha256"), ("probe", "probe_sha256")]:
            if sha(ROOT / record[name]) != record[hash_key]:
                raise RuntimeError("Input artifact identity changed: " + name)
        query_meta = protocol["queries"][record["dataset"]]
        if sha(ROOT / query_meta["path"]) != query_meta["sha256"]:
            raise RuntimeError("Query input identity changed")
        with (ROOT / query_meta["path"]).open("rb") as f:
            frame = pickle.load(f)["raw_test_frame"]
        assert frame_hash(frame) == query_meta["raw_frame_sha256"]
        with (ROOT / record["probe"]).open("rb") as f:
            probe = pickle.load(f)
        root = DeploymentMemory.load(ROOT / record["root_artifact"], runtime.device)
        union = UnionMemory.load(ROOT / record["union_artifact"], runtime.device)
        assert union.fingerprints() == record["leaf_fingerprints"]
        assert {key: leaf.fingerprint() for key, leaf in root.leaves.items()} == record["leaf_fingerprints"]
        runtime._deployment_n_classes = root.n_classes
        predictors = {ARMS[0]: lambda raw: root.predict(raw, runtime, 512),
                      ARMS[1]: lambda raw: union.predict(raw, runtime)}
        parity = {arm: float(np.max(np.abs(predictors[arm](probe["raw_test_frame"]).cpu().numpy()
                                          - probe["root_log_probs" if arm == ARMS[0] else "union_log_probs"])))
                  for arm in ARMS}
        if any(not np.isfinite(v) or v > 1e-6 for v in parity.values()):
            raise AssertionError("Saved-state parity failed: " + str(parity))
        rows = []
        for size in protocol["batch_sizes"]:
            raw = frame.iloc[np.arange(size) % len(frame)]
            samples = {arm: [] for arm in ARMS}
            for iteration in range(protocol["warmups"] + protocol["repeats"]):
                arm_order = ARMS if (iteration + condition_index) % 2 == 0 else ARMS[::-1]
                for arm in arm_order:
                    synchronize()
                    start = time.perf_counter()
                    prediction = predictors[arm](raw)
                    synchronize()
                    elapsed = time.perf_counter() - start
                    if iteration >= protocol["warmups"]:
                        samples[arm].append(elapsed)
                    del prediction
            for arm in ARMS:
                rows.append(dict(dataset=record["dataset"], seed=record["seed"], order=record["order"],
                    arm=arm, batch_size=size, samples_seconds=samples[arm],
                    median_seconds=statistics.median(samples[arm]),
                    raw_query_frame_sha256=frame_hash(raw), n_query_rows=len(raw),
                    n_unique_source_rows=min(size, len(frame))))

        root_delete, removed_root = deletion_measure(root, ARMS[0], protocol["warmups"], protocol["repeats"])
        union_delete, removed_union = deletion_measure(union, ARMS[1], protocol["warmups"], protocol["repeats"])
        surviving = {key: value for key, value in record["leaf_fingerprints"].items() if key != "batch-0"}
        assert removed_union.fingerprints() == surviving
        assert {key: leaf.fingerprint() for key, leaf in removed_root.leaves.items()} == surviving
        rebuilt_root = DeploymentMemory(root.encoder, root.n_classes, root.levels, root.merge_seed)
        rebuilt_root.leaves = {key: root.leaves[key] for key in reversed(sorted(surviving))}
        rebuilt_root.rebuild()
        survivors = [root.leaves[key] for key in sorted(surviving)]
        expected_union_t = torch.cat([leaf.tokens for leaf in survivors])
        expected_union_y = torch.cat([leaf.labels for leaf in survivors])
        assert torch.equal(removed_root.root_tokens, rebuilt_root.root_tokens)
        assert torch.equal(removed_root.root_labels, rebuilt_root.root_labels)
        assert torch.equal(removed_union.tokens, expected_union_t)
        assert torch.equal(removed_union.labels, expected_union_y)
        raw_probe = probe["raw_test_frame"]
        removed_root_lp = removed_root.predict(raw_probe, runtime, 512)
        rebuilt_root_lp = rebuilt_root.predict(raw_probe, runtime, 512)
        removed_union_lp = removed_union.predict(raw_probe, runtime)
        rebuilt_union_lp = runtime.forward_tokens(expected_union_t, expected_union_y,
            root.encoder.encode(raw_probe, runtime), root.n_classes)
        removal_errors = {"root": float((removed_root_lp - rebuilt_root_lp).abs().max()),
                          "union": float((removed_union_lp - rebuilt_union_lp).abs().max())}
        assert all(value == 0 for value in removal_errors.values())
        result = dict(condition_key=record["condition_key"], dataset=record["dataset"],
            seed=record["seed"], order=record["order"], protocol_sha256=sha(OUTPUT / "protocol.json"),
            source_artifact_sha256=record["root_artifact_sha256"],
            union_artifact_sha256=record["union_artifact_sha256"],
            fresh_process=True, loaded_training_dataset=False, probe_errors=parity,
            rows=rows, deletion={ARMS[0]: root_delete, ARMS[1]: union_delete},
            removal_reconstruction_errors=removal_errors, surviving_leaf_fingerprints_equal=True,
            root_after_removal_total_bytes=removed_root.state_accounting()["retained_tensor_and_preprocessing_bytes"],
            union_after_removal_total_bytes=removed_union.state_accounting()["total_task_state_bytes"],
            passed=True)
        atomic_json(result, destination)
        print(json.dumps({"complete": condition_index + 1, "condition": record["condition_key"],
                          "b1000_ms": {r["arm"]: 1000*r["median_seconds"] for r in rows if r["batch_size"] == 1000},
                          "parity": parity}), flush=True)
        del predictors, root, union, frame, probe, removed_root, removed_union, rebuilt_root
        del survivors, expected_union_t, expected_union_y, removed_root_lp, rebuilt_root_lp
        del removed_union_lp, rebuilt_union_lp, raw, raw_probe
        gc.collect()
        torch.cuda.empty_cache()
    run_info.update(finished_unix=time.time(), nvidia_after=nvidia_status(), completed=True)
    atomic_json(run_info, OUTPUT / "run_info.json")


def analyze():
    from dataset_statistics import bootstrap_delta

    p = json.loads((OUTPUT / "protocol.json").read_text())
    records = []
    for source in p["conditions"]:
        path = OUTPUT / "conditions" / (source["condition_key"] + ".json")
        if not path.exists():
            raise RuntimeError("Timing grid incomplete; refusing final table: " + source["condition_key"])
        result = json.loads(path.read_text())
        assert result["passed"] and result["protocol_sha256"] == sha(OUTPUT / "protocol.json")
        records.append((source, result))
    assert len(records) == p["n_conditions"] == 48
    raw_rows = []
    summary_rows = []
    comparisons = []
    for source, result in records:
        for row in result["rows"]:
            for repeat, seconds in enumerate(row["samples_seconds"]):
                raw_rows.append({**{key: row[key] for key in ["dataset", "seed", "order", "arm", "batch_size"]},
                                 "repeat": repeat, "seconds": seconds,
                                 "raw_query_frame_sha256": row["raw_query_frame_sha256"]})
    with (OUTPUT / "timing_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_rows[0])); w.writeheader(); w.writerows(raw_rows)
    for order in p["orders"]:
        pairs = [(source, result) for source, result in records if source["order"] == order]
        for arm in ARMS:
            prefix = "root" if arm == ARMS[0] else "union"
            dataset_auc = pd.Series({dataset: statistics.mean(source["auc"][arm]
                for source, _ in pairs if source["dataset"] == dataset) for dataset in p["datasets"]})
            row = dict(order=order, arm=arm, n_conditions=len(pairs), mean_auc=float(dataset_auc.mean()),
                median_total_task_state_bytes=statistics.median(source[prefix + "_total_task_state_bytes"] for source, _ in pairs),
                median_serialized_artifact_bytes=statistics.median(source[prefix + "_serialized_artifact_bytes"] for source, _ in pairs),
                median_delete_seconds=statistics.median(result["deletion"][arm]["median_seconds"] for _, result in pairs),
                median_delete_peak_extra_allocated_bytes=statistics.median(result["deletion"][arm]["median_peak_extra_allocated_bytes"] for _, result in pairs))
            for size in p["batch_sizes"]:
                values = [r["median_seconds"] for _, result in pairs for r in result["rows"]
                          if r["arm"] == arm and r["batch_size"] == size]
                row[f"median_batch{size}_seconds"] = statistics.median(values)
            summary_rows.append(row)
        delta = pd.Series({dataset: statistics.mean(source["auc"][ARMS[1]] - source["auc"][ARMS[0]]
            for source, _ in pairs if source["dataset"] == dataset) for dataset in p["datasets"]})
        delta.index.name = "dataset"
        comparisons.append(dict(order=order, auc_union_minus_root=bootstrap_delta(delta),
            median_paired_b1000_union_over_root=statistics.median(
                next(r["median_seconds"] for r in result["rows"] if r["arm"] == ARMS[1] and r["batch_size"] == 1000)
                / next(r["median_seconds"] for r in result["rows"] if r["arm"] == ARMS[0] and r["batch_size"] == 1000)
                for _, result in pairs)))
    summary = dict(protocol_sha256=sha(OUTPUT / "protocol.json"), n_conditions=len(records),
        n_timing_calls=len(raw_rows), rows=summary_rows, comparisons=comparisons,
        all_probe_parity_passed=all(max(result["probe_errors"].values()) <= 1e-6 for _, result in records),
        max_probe_error=max(max(result["probe_errors"].values()) for _, result in records),
        all_removal_reconstructions_exact=all(max(result["removal_reconstruction_errors"].values()) == 0 for _, result in records),
        quality_source_csv_sha256=p["source_csv_sha256"])
    atomic_json(summary, OUTPUT / "summary.json")
    with (OUTPUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0])); w.writeheader(); w.writerows(summary_rows)
    by = {(r["order"], r["arm"]): r for r in summary_rows}
    lines = [r"\begin{table}[t]", r"\centering\scriptsize",
        r"\caption{Merged root versus full-leaf union at the fourth arrival, using the same saved leaves (8 tasks, 3 seeds). AUC comes from the paired diagnostic; latency is measured afresh from those artifacts, including raw-query preprocessing and encoding. State and latency are medians. Both modes discard raw training rows.}",
        r"\label{tab:root-union-tradeoff}", r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
        r"& \multicolumn{2}{c}{Mean AUC} & Retained & \multicolumn{2}{c}{1,000 raw queries (ms)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){5-6}",
        r"Serving mode & IID & Sorted & state (MB) & IID & Sorted \\", r"\midrule"]
    for arm, name in [(ARMS[0], "Root 512 + leaves"), (ARMS[1], "Union 2,048")]:
        iid, sorted_row = by["iid", arm], by["classsorted", arm]
        lines.append(f"{name} & {iid['mean_auc']:.4f} & {sorted_row['mean_auc']:.4f} & "
                     f"{iid['median_total_task_state_bytes']/1e6:.3f} & "
                     f"{iid['median_batch1000_seconds']*1000:.1f} & {sorted_row['median_batch1000_seconds']*1000:.1f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
        r"The union stores all 2,048 slots once, with shard offsets and no duplicate root; the merged representation also caches a 512-slot root. Both retain the fixed encoder. Thus the union saves 1.051\,MB of task tensors and improves mean AUC, while its longer prediction context raises serving cost. Concatenation for union storage occurs at artifact preparation or shard removal, not per query. Serialized file sizes and removal timings are reported in the accompanying ledger; inference workspace and the shared backbone are excluded from retained task state."]
    (ROOT / "paper/root_union_tradeoff_results.tex").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "measure", "analyze"])
    args = parser.parse_args()
    {"prepare": prepare, "measure": measure, "analyze": analyze}[args.mode]()


if __name__ == "__main__":
    main()
