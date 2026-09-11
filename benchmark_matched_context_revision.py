#!/usr/bin/env python3
"""Controlled context-optimization comparison on the actual TuneTables checkpoint.

Primary protocol: TabArena fold 0, K=512, 3 seeds, identical 85% training /
15% validation partition, train-fitted preprocessing, warm starts, minibatches,
100 Adam steps and learning rate 0.03 for the 2x2 space/objective factorial.
The separate released-recipe arm retains TuneTables' optimizer/early-stopping
defaults, with explicit common-preprocessing and fixed-split adapters. It is
not mislabeled an unmodified pipeline or part of the fixed-step factorial.

Run with .venv_tt/bin/python. Every output is protocol-versioned, resumable,
and separate from legacy results; test labels never enter model fitting.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import importlib
import json
import os
import pickle
from pathlib import Path
import random
import sys
import time
import traceback
from unittest import mock

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from benchmark_context_depth_grid import fixed_subset
from benchmark_context_sweep import predictive_metrics
from frame_preprocessing import FramePreprocessor, PREPROCESSING_VERSION
from tabarena_suite import build_tabarena_datasets
from tunetables_matched_runtime import (
    DEFAULT_CHECKPOINT, FrozenFeatureScaler, FrozenTuneTablesRuntime,
    checkpoint_sha256, compile_context, stratified_indices,
)

ROOT = Path(__file__).resolve().parent
FIELDS = ["protocol_id", "dataset", "fold", "seed", "arm", "space", "kl_weight", "budget",
          "n_train", "n_validation", "n_test", "n_features", "n_classes", "steps", "learning_rate",
          "fit_seconds", "teacher_seconds", "preprocess_seconds", "total_fit_seconds", "serving_seconds_1000", "temperature",
          "state_bytes", "test_auc", "test_acc", "test_logloss", "initial_loss", "final_loss"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[41, 42, 43])
    parser.add_argument("--sizes", nargs="+", type=int, default=[512])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=.03)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-train", type=int, default=16000)
    parser.add_argument("--test-cap", type=int, default=2000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--no-released", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/review_revision/matched_context")
    return parser.parse_args()


def synchronize(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def elapsed_call(function, device):
    synchronize(device)
    start = time.perf_counter()
    result = function()
    synchronize(device)
    return result, time.perf_counter() - start


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fitted_arrays(raw_train, *raw_queries):
    preprocessor = FramePreprocessor(max_features=100).fit(raw_train)
    train = preprocessor.transform(raw_train)
    scaler = FrozenFeatureScaler().fit(train)
    return (scaler.transform(train), *[scaler.transform(preprocessor.transform(frame)) for frame in raw_queries]), preprocessor, scaler


def oof_teacher(runtime, raw_train, y, seed, n_classes):
    """Each teacher's preprocessing and context use only its training fold."""
    probabilities = np.empty((len(y), n_classes), dtype=np.float32)
    assignments = np.full(len(y), -1, dtype=np.int16)
    splitter = StratifiedKFold(2, shuffle=True, random_state=seed + 7021)
    folds = []
    for fold_number, (context_indices, query_indices) in enumerate(splitter.split(raw_train, y)):
        assert not np.intersect1d(context_indices, query_indices).size
        arrays, _, _ = fitted_arrays(raw_train.iloc[context_indices], raw_train.iloc[query_indices])
        context, queries = map(runtime.tensor, arrays)
        cache = runtime.build_context_cache(context, runtime.tensor(y[context_indices], torch.long))
        probabilities[query_indices] = runtime.predict_cached(cache, queries, n_classes).cpu().numpy()
        assignments[query_indices] = fold_number
        folds.append({"fold": fold_number, "context_indices": context_indices.tolist(), "query_indices": query_indices.tolist()})
        del cache
    assert (assignments >= 0).all()
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities.sum(1), 1, atol=1e-5)
    return probabilities, assignments, folds


def released_recipe(runtime, X_all, y_all, train_indices, validation_indices, queries,
                    n_classes, budget, seed, artifact_dir):
    """Author code, author optimizer/stopping; controlled data adapter only.

    The wrapper normally makes an unstratified random internal split and fits
    query normalization independently. We replace that split with the shared
    one, disable its preprocessing, and predict directly with its learned model.
    The adaptation is stated in metadata and in the arm name.
    """
    from benchmark_tunetables import tt_args
    from tunetables.scripts.transformer_prediction_interface import TuneTablesClassifier
    from priors.real import TabularDataset
    argv_before = list(sys.argv)
    try:
        config = tt_args(budget, seed)
    finally:
        sys.argv = argv_before
    config.update(resume=str(runtime.checkpoint), save_path=str(artifact_dir),
                  do_preprocess=False, workers=0)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    (artifact_dir / "released_args.json").write_text(json.dumps(config, indent=2, default=str))
    original_init = TabularDataset.__init__
    train_module = importlib.import_module("tunetables.train")
    transformer_module = importlib.import_module("tunetables.transformer")
    original_loader = train_module.get_train_dataloader
    original_forward = transformer_module.TransformerModel.forward
    original_step = torch.optim.AdamW.step
    diagnostics = dict(training_batches=0, empty_query_batches=0,
                       supervised_query_rows=0, optimizer_steps=0, steps_with_nonzero_gradient=0,
                       actual_batch_size=None)

    def record_loader(*args, **kwargs):
        loader, length = original_loader(*args, **kwargs)
        diagnostics["actual_batch_size"] = int(loader.batch_size)
        return loader, length

    def record_forward(model, *args, **kwargs):
        result = original_forward(model, *args, **kwargs)
        if model.training and torch.is_grad_enabled():
            diagnostics["training_batches"] += 1
            diagnostics["empty_query_batches"] += int(len(result) == 0)
            diagnostics["supervised_query_rows"] += len(result)
        return result

    def record_step(optimizer, *args, **kwargs):
        diagnostics["optimizer_steps"] += 1
        nonzero = any(parameter.grad is not None and bool(torch.count_nonzero(parameter.grad).item())
                      for group in optimizer.param_groups for parameter in group["params"])
        diagnostics["steps_with_nonzero_gradient"] += int(nonzero)
        return original_step(optimizer, *args, **kwargs)

    def fixed_split_init(instance, *args, **kwargs):
        kwargs["split_indeces"] = [np.asarray(train_indices), np.asarray(validation_indices)]
        return original_init(instance, *args, **kwargs)

    set_seed(seed)
    with (artifact_dir / "author_fit.log").open("w") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            classifier = TuneTablesClassifier(user_args=config)
            # Inputs are finite, encoded, <=100 features. These flags avoid
            # applying a second pipeline to the already shared arrays.
            classifier.config["ohe"] = False
            classifier.config["do_impute"] = False
            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.object(TabularDataset, "__init__", fixed_split_init))
                stack.enter_context(mock.patch.object(train_module, "get_train_dataloader", record_loader))
                stack.enter_context(mock.patch.object(transformer_module.TransformerModel, "forward", record_forward))
                stack.enter_context(mock.patch.object(torch.optim.AdamW, "step", record_step))
                _, fit_seconds = elapsed_call(lambda: classifier.fit(X_all, y_all), runtime.device)
    (artifact_dir / "optimization_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))
    assert diagnostics["steps_with_nonzero_gradient"] > 0
    model = classifier.model.eval()
    assert model.prefix_size == budget
    # Check the released fit really preserved every original backbone weight.
    for key, tensor in runtime.model.state_dict().items():
        if key.startswith("criterion."):
            continue
        torch.testing.assert_close(model.state_dict()[key], tensor, rtol=0, atol=0)

    @torch.no_grad()
    def predict(query):
        batches = []
        for batch in query.split(512):
            x = runtime.pad(batch)
            y = torch.zeros(len(batch), device=runtime.device)
            # Native no-context (NC) evaluation: learned prompt, no retained real rows.
            logits = model((x, y), single_eval_pos=0)[:, :n_classes]
            batches.append((logits / .8).softmax(-1))
        return torch.cat(batches)

    predicted = predict(queries)
    # Check class order, temperature and learned prefix against shared runtime.
    with torch.no_grad():
        check_query = queries[:min(32, len(queries))]
        common_logits = runtime.forward_tokens(model.prefix_embedding.weight, runtime.tensor(model.prefix_y_embedding),
                                               check_query, n_classes)
        expected = (common_logits / .8).softmax(-1)
        actual = predict(check_query)
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-4)
        (artifact_dir / "prediction_parity.json").write_text(json.dumps({
            "max_probability_difference": float((actual - expected).abs().max()),
            "tolerance_atol": 5e-5, "tolerance_rtol": 5e-4, "backbone_weights_unchanged": True}, indent=2))
    # Shared kernel and temperature for all reported predictions and timings.
    values = model.prefix_embedding.weight.detach()
    labels = runtime.tensor(model.prefix_y_embedding, torch.long)
    predicted = runtime.predict(values, labels, queries, n_classes)
    repeated = queries.repeat((1000 + len(queries) - 1) // len(queries), 1)[:1000]
    _, serving_seconds = elapsed_call(lambda: runtime.predict(values, labels, repeated, n_classes), runtime.device)
    state_bytes = model.prefix_embedding.weight.numel() * model.prefix_embedding.weight.element_size()
    state_bytes += model.prefix_y_embedding.numel() * model.prefix_y_embedding.element_size()
    torch.save({"slots": model.prefix_embedding.weight.detach().cpu(),
                "labels": model.prefix_y_embedding.detach().cpu()}, artifact_dir / "memory.pt")
    del classifier, model
    return predicted, fit_seconds, serving_seconds, state_bytes


def main():
    args = parse_args()
    torch.set_num_threads(4)
    if args.steps < 0 or min(args.sizes) < 10:
        raise SystemExit("Nonnegative steps and budgets >=10 required")
    bundles = build_tabarena_datasets(subset=args.datasets, fold=args.fold, max_train=args.max_train, verbose=False)
    protocol = {
        "datasets": sorted(bundles), "seeds": sorted(args.seeds), "sizes": sorted(args.sizes),
        "include_released": not args.no_released,
        "version": "tunetables_v1_same_checkpoint_factorial_v1",
        "preprocessing_version": PREPROCESSING_VERSION,
        "checkpoint_sha256": checkpoint_sha256(args.checkpoint),
        "checkpoint_filename": args.checkpoint.name,
        "fold": args.fold, "max_train": args.max_train, "test_cap": args.test_cap,
        "validation_fraction": .15, "validation_seed_offset": 171,
        "steps": args.steps, "learning_rate": args.learning_rate, "batch_size": args.batch_size,
        "optimizer": "Adam, cosine decay to .05*lr, clip_grad_norm1, no early stop", "gradient_clip_norm": 1., "min_lr_fraction": .05, "evaluation_temperature": .8, "kl_weights": [0., 1.],
        "spaces": ["feature", "embedding"], "dtype": "float32", "device": args.device,
        "feature_scaler": "train mean/std(ddof1), clip[-10,10], multiply100/F, zero pad100",
        "teacher": "2-fold stratified OOF, all other-fold rows, fold-only frame preprocessing and scaling; exact context cache",
        "factorial_pool": "same stratified85% pool for every arm; heldout15% used only for released-code evaluation; released stopping monitors training loss",
        "released_recipe": "author optimizer/training/stopping defaults except K/seed/paths/workers, shared fixed split, preprocessing disabled; native NC prediction at temperature0.8 without real context",
        "fit_timing": "fit_seconds is optimizer/cache build only; total_fit_seconds adds teacher and shared preprocessing",
        "runtime_status": "potential concurrent GPU/CPU jobs; diagnostic timing, not publication speed comparison",
        "released_diagnostics": "training batch count, emptyquery count, queryrows, optimizersteps, nonzero-gradient steps; no change to uncorrected recipe",
        "serving": "steady-state1000 queries; full context exact representation cache, compiled slots uncached; one warmup",
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                          ["benchmark_matched_context_revision.py", "tunetables_matched_runtime.py", "frame_preprocessing.py"]},
        "torch": torch.__version__, "numpy": np.__version__,
    }
    protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    output = args.output_dir / protocol_id
    output.mkdir(parents=True, exist_ok=True)
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2))
    with (output / "invocations.jsonl").open("a") as handle:
        handle.write(json.dumps(vars(args), default=str) + "\n")
    table_path = output / "results.csv"
    done = set()
    if table_path.exists():
        existing = pd.read_csv(table_path)
        done = {(r.dataset, int(r.seed), r.arm, int(r.budget)) for r in existing.itertuples()}
    runtime = FrozenTuneTablesRuntime(args.checkpoint, args.device)
    print(f"Protocol {protocol_id}: {len(bundles)} datasets; output={output}", flush=True)
    errors = 0
    for name, bundle in sorted(bundles.items()):
        for seed in args.seeds:
            cell = output / "artifacts" / name / str(seed)
            cell.mkdir(parents=True, exist_ok=True)
            try:
                set_seed(seed)
                y_all = np.asarray(bundle.y_train, dtype=np.int64)
                n_classes = len(np.unique(y_all))
                assert np.array_equal(np.unique(y_all), np.arange(n_classes))
                fit_indices, val_indices = train_test_split(np.arange(len(y_all)), test_size=.15,
                                                           random_state=seed + 171, stratify=y_all)
                test_indices, test_y = fixed_subset(np.arange(len(bundle.y_test)), bundle.y_test, args.test_cap, 4040)
                test_frame = bundle.raw_X_test.iloc[test_indices]
                start = time.perf_counter()
                arrays, preprocessor, scaler = fitted_arrays(bundle.raw_X_train.iloc[fit_indices], bundle.raw_X_train, test_frame)
                train_np, all_np, test_np = arrays
                preprocess_seconds = time.perf_counter() - start
                X, queries = runtime.tensor(train_np), runtime.tensor(test_np)
                y_np = y_all[fit_indices]
                y = runtime.tensor(y_np, torch.long)
                raw_train = bundle.raw_X_train.iloc[fit_indices].reset_index(drop=True)
                data_digest = hashlib.sha256()
                for frame in (bundle.raw_X_train, bundle.raw_X_test):
                    data_digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
                data_digest.update(np.asarray(bundle.y_train).tobytes())
                data_digest.update(np.asarray(bundle.y_test).tobytes())
                fingerprint_path = cell / "dataset_sha256.txt"
                if fingerprint_path.exists():
                    assert fingerprint_path.read_text() == data_digest.hexdigest(), "Dataset changed: use a fresh protocol directory"
                else:
                    fingerprint_path.write_text(data_digest.hexdigest())
                np.savez(cell / "split_indices.npz", fit=fit_indices, validation=val_indices, test=test_indices)
                preprocess_bytes = pickle.dumps((preprocessor, scaler), protocol=pickle.HIGHEST_PROTOCOL)
                (cell / "preprocessing.pkl").write_bytes(preprocess_bytes)
                base = dict(protocol_id=protocol_id, dataset=name, fold=args.fold, seed=seed,
                            n_train=len(y), n_validation=len(val_indices), n_test=len(test_y),
                            n_features=X.shape[1], n_classes=n_classes, steps=args.steps,
                            learning_rate=args.learning_rate, preprocess_seconds=preprocess_seconds)

                def save(arm, budget, probabilities, fit_seconds, serving_seconds, state_bytes,
                         teacher_seconds=0., space="", kl_weight=0., losses=None):
                    accuracy, auc, logloss = predictive_metrics(test_y, probabilities.detach().cpu().numpy())
                    row = {**base, "arm": arm, "budget": budget, "space": space, "kl_weight": kl_weight,
                           "fit_seconds": fit_seconds, "teacher_seconds": teacher_seconds,
                           "total_fit_seconds": fit_seconds + teacher_seconds + preprocess_seconds,
                           "temperature": .8,
                           "serving_seconds_1000": serving_seconds, "state_bytes": state_bytes + len(preprocess_bytes),
                           "test_auc": auc, "test_acc": accuracy, "test_logloss": logloss, **(losses or {})}
                    if arm.startswith("tunetables_released"):
                        row.update(steps=None, learning_rate=.1)
                    elif arm in ("selected_rows", "full_context_cached"):
                        row.update(steps=0, learning_rate=None)
                    new_file = not table_path.exists()
                    with table_path.open("a", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=FIELDS)
                        if new_file:
                            writer.writeheader()
                        writer.writerow(row)
                        handle.flush()
                        os.fsync(handle.fileno())
                    done.add((name, seed, arm, budget))
                    print(f"OK {name} s{seed} {arm} K{budget}: AUC={auc:.4f} fit={fit_seconds:.2f}s teacher={teacher_seconds:.2f}s serve={1000*serving_seconds:.1f}ms", flush=True)

                repeated = queries.repeat((1000 + len(queries) - 1) // len(queries), 1)[:1000]
                if (name, seed, "full_context_cached", len(y)) not in done:
                    cache, fit_seconds = elapsed_call(lambda: runtime.build_context_cache(X, y), args.device)
                    predictions = runtime.predict_cached(cache, queries, n_classes)
                    _, seconds = elapsed_call(lambda: runtime.predict_cached(cache, repeated, n_classes), args.device)
                    save("full_context_cached", len(y), predictions, fit_seconds, seconds,
                         sum(t.numel() * t.element_size() for t in cache), space="rows")
                    del cache
                teacher_file = cell / "oof_teacher.npz"
                if teacher_file.exists():
                    data = np.load(teacher_file)
                    teacher_np, teacher_seconds = data["probabilities"], float(data["teacher_seconds"])
                    assert teacher_np.shape == (len(y), n_classes)
                else:
                    (teacher_np, assignments, folds), teacher_seconds = elapsed_call(
                        lambda: oof_teacher(runtime, raw_train, y_np, seed, n_classes), args.device)
                    np.savez(teacher_file, probabilities=teacher_np, assignments=assignments, teacher_seconds=teacher_seconds)
                    (cell / "teacher_folds.json").write_text(json.dumps(folds))
                teacher = runtime.tensor(teacher_np)
                rng = np.random.default_rng(seed + 481)
                batches = [rng.choice(len(y), min(args.batch_size, len(y)), replace=False) for _ in range(args.steps)]
                for budget in args.sizes:
                    initial = stratified_indices(y_np, budget, seed)
                    np.save(cell / f"initial_K{budget}.npy", initial)
                    if (name, seed, "selected_rows", budget) not in done:
                        values, labels = X[initial], y[initial]
                        predictions = runtime.predict(values, labels, queries, n_classes, "feature")
                        _, seconds = elapsed_call(lambda: runtime.predict(values, labels, repeated, n_classes, "feature"), args.device)
                        save("selected_rows", budget, predictions, 0., seconds,
                             values.numel() * values.element_size() + labels.numel() * labels.element_size(), space="rows")
                    for space in ("feature", "embedding"):
                        for weight in (0., 1.):
                            arm = f"{space}_" + ("ce_kl" if weight else "ce")
                            if (name, seed, arm, budget) in done:
                                continue
                            (values, labels, losses), fit_seconds = elapsed_call(
                                lambda: compile_context(runtime, X, y, teacher, initial, batches, space, weight, args.learning_rate), args.device)
                            predictions = runtime.predict(values, labels, queries, n_classes, space)
                            _, seconds = elapsed_call(lambda: runtime.predict(values, labels, repeated, n_classes, space), args.device)
                            torch.save({"values": values.cpu(), "labels": labels.cpu(), "space": space,
                                        "protocol_id": protocol_id}, cell / f"{arm}_K{budget}.pt")
                            save(arm, budget, predictions, fit_seconds, seconds,
                                 values.numel() * values.element_size() + labels.numel() * labels.element_size(),
                                 teacher_seconds if weight else 0., space, weight, losses)
                    arm = "tunetables_released_recipe_nc_common_preprocessing"
                    if not args.no_released and (name, seed, arm, budget) not in done:
                        predictions, fit_seconds, seconds, state_bytes = released_recipe(
                            runtime, all_np, y_all, fit_indices, val_indices, queries, n_classes,
                            budget, seed, cell / f"released_K{budget}")
                        save(arm, budget, predictions, fit_seconds, seconds, state_bytes, space="embedding")
                del X, queries, teacher
            except Exception as exc:
                errors += 1
                with (output / "errors.jsonl").open("a") as handle:
                    handle.write(json.dumps({"dataset": name, "seed": seed, "error": repr(exc),
                                             "traceback": traceback.format_exc()}) + "\n")
                print(f"ERROR {name} s{seed}: {exc}", flush=True)
            finally:
                gc.collect()
                if str(args.device).startswith("cuda"):
                    torch.cuda.empty_cache()
    print(f"Completed: {len(done)} rows, {errors} failed cells; {table_path}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
