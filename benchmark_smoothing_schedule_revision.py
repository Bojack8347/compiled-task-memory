#!/usr/bin/env python3
"""Complete the immutable embedding CE/CE+KL recipe sweep with uniform smoothing.

Run --smoke first, then run without flags using .venv_tt/bin/python. Only new
results/review_revision/smoothing_schedule artifacts are written. The original
sweep helper functions and optimizer are imported without modification.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pickle
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.model_selection import train_test_split

from benchmark_recipe_sweep_revision import (
    elapsed_call, fitted_arrays, fixed_subset, metrics, set_seed,
)
from label_smoothing_revision import confidence_matched_targets, gradient_check
from smoothing_schedule_protocol import (
    ROOT, REFERENCE, MATCHED, OUTPUT, STEPS, LRS, SEEDS, KEY, SOURCE_FILES,
    sha, array_sha, json_id, require, require_grid, validate_reference, source_artifact_manifest,
)
from tabarena_suite import build_tabarena_datasets
from tunetables_matched_runtime import FrozenTuneTablesRuntime, compile_context, stratified_indices

FIELDS = ["protocol_id", "dataset", "fold", "seed", "space", "objective", "budget", "steps",
          "learning_rate", "n_train", "n_validation", "n_test", "n_features", "n_classes",
          "alpha", "teacher_mean_correct_probability", "effective_mean_correct_probability",
          "fit_seconds", "prepare_seconds", "val_auc", "val_acc", "val_logloss",
          "test_auc", "test_acc", "test_logloss", "initial_loss", "final_loss",
          "teacher_source", "initial_source", "preparation_file", "preparation_sha256",
          "prediction_file", "prediction_sha256"]


def write_json_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(json.loads(path.read_text()) == data, f"Identity changed: {path}")
    else:
        with path.open("x") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())


def raw_sha(bundle):
    import hashlib
    h = hashlib.sha256()
    for frame in [bundle.raw_X_train, bundle.raw_X_test]:
        h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    h.update(np.asarray(bundle.y_train).tobytes())
    h.update(np.asarray(bundle.y_test).tobytes())
    return h.hexdigest()


def prepare(runtime, bundle, name, seed, reference):
    """Use the sweep's fresh preprocessing; verify every saved source identity."""
    set_seed(seed)
    cell = MATCHED / "artifacts" / name / str(seed)
    require((cell/"dataset_sha256.txt").read_text() == raw_sha(bundle), "Raw dataset changed")
    y_all = np.asarray(bundle.y_train, dtype=np.int64)
    n_classes = len(np.unique(y_all))
    fit, validation = train_test_split(np.arange(len(y_all)), test_size=.15,
                                      random_state=seed+171, stratify=y_all)
    test, test_y = fixed_subset(np.arange(len(bundle.y_test)), bundle.y_test, 2000, 4040)
    with np.load(cell/"split_indices.npz") as saved:
        for key, actual in [("fit", fit), ("validation", validation), ("test", test)]:
            np.testing.assert_array_equal(saved[key], actual)
    (train_np, all_np, test_np), _, _ = fitted_arrays(
        bundle.raw_X_train.iloc[fit], bundle.raw_X_train, bundle.raw_X_test.iloc[test])
    # Fresh refitting is what the immutable schedule sweep actually did.
    # Independently confirm its outputs match the original saved transform.
    with (cell/"preprocessing.pkl").open("rb") as handle:
        prep, scaler = pickle.load(handle)
    for actual, frame in [(train_np, bundle.raw_X_train.iloc[fit]),
                          (all_np, bundle.raw_X_train), (test_np, bundle.raw_X_test.iloc[test])]:
        np.testing.assert_array_equal(actual, scaler.transform(prep.transform(frame)))
    y_np = y_all[fit]
    with np.load(cell/"oof_teacher.npz") as saved:
        teacher_np = saved["probabilities"].copy()
    require(teacher_np.shape == (len(y_np), n_classes), "Teacher shape mismatch")
    initial = stratified_indices(y_np, 512, seed)
    np.testing.assert_array_equal(initial, np.load(cell/"initial_K512.npy"))
    rng = np.random.default_rng(seed+481)
    batches = [rng.choice(len(y_np), min(512, len(y_np)), replace=False) for _ in range(max(STEPS))]
    replacement, info = confidence_matched_targets(teacher_np, y_np)
    dims = dict(n_train=len(y_np), n_validation=len(validation), n_test=len(test_y),
                n_features=train_np.shape[1], n_classes=n_classes)
    rows = reference[(reference.dataset == name) & (reference.seed == seed)]
    for key, value in dims.items():
        require((rows[key] == value).all(), f"Reference dimensions differ: {name}/{seed}/{key}")
    fingerprints = {
        "dataset": name, "seed": seed, "source_protocol": MATCHED.name,
        "reference_protocol": REFERENCE.name, "raw_dataset": raw_sha(bundle),
        "prepared_train": array_sha(train_np), "prepared_validation": array_sha(all_np[validation]),
        "prepared_test": array_sha(test_np), "labels": array_sha(y_np),
        "validation_labels": array_sha(y_all[validation]), "test_labels": array_sha(test_y),
        "teacher": array_sha(teacher_np), "initial": array_sha(initial),
        "batches": array_sha(np.asarray(batches)), "replacement": array_sha(replacement),
        "batch_prefixes": {str(s): array_sha(np.asarray(batches[:s])) for s in STEPS},
        "source_artifacts": {str(p.relative_to(ROOT)): sha(p) for p in
                             [cell/f for f in ["dataset_sha256.txt", "split_indices.npz",
                                              "preprocessing.pkl", "oof_teacher.npz", "initial_K512.npy"]]},
        "preparation": "exact sweep helper fresh fit; array-equal to saved matched transform",
        "scoring": "raw FP32 probabilities; temperature=0.8; query batch_size=512",
        "control": info, "dimensions": dims,
    }
    return dict(X=runtime.tensor(train_np), y=runtime.tensor(y_np, torch.long),
                queries=runtime.tensor(test_np), validation=runtime.tensor(all_np[validation]),
                test_y=test_y, val_y=y_all[validation], teacher=runtime.tensor(teacher_np),
                replacement=runtime.tensor(replacement), initial=initial, batches=batches,
                info=info, fingerprints=fingerprints, dims=dims)


def fit(runtime, cell, steps, lr, teacher=None, weight=1.):
    return compile_context(runtime, cell["X"], cell["y"],
                           cell["replacement"] if teacher is None else teacher,
                           cell["initial"], cell["batches"][:steps], "embedding", weight, lr)


def explicit_control_fit(runtime, cell, steps=3, lr=.03):
    values = runtime.encode(cell["X"][cell["initial"]]).detach().clone().requires_grad_(True)
    labels = cell["y"][cell["initial"]]
    opt = torch.optim.Adam([values], lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=.05*lr)
    alpha = cell["info"]["alpha"]
    for indices in cell["batches"][:steps]:
        opt.zero_grad(set_to_none=True)
        logits = runtime.forward_tokens(values, labels, cell["X"][indices], cell["dims"]["n_classes"])
        target = (1-alpha)*F.one_hot(cell["y"][indices], logits.shape[-1]).to(logits)+alpha/logits.shape[-1]
        loss = -2*(target*logits.log_softmax(-1)).sum(-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([values], 1.)
        opt.step()
        schedule.step()
    return values.detach()


def smoke(runtime, bundles, reference, identities, artifact_identities):
    reports = []
    for name in ["credit-g", "maternal_health_risk"]:
        cell = prepare(runtime, bundles[name], name, 41, reference)
        slots = runtime.encode(cell["X"][cell["initial"]]).detach().clone().requires_grad_(True)
        sample = cell["batches"][0][:32]
        logits = runtime.forward_tokens(slots, cell["y"][cell["initial"]], cell["X"][sample], cell["dims"]["n_classes"])
        gradient = gradient_check(logits.log_softmax(-1), cell["y"][sample],
                                  cell["replacement"][sample], cell["info"]["alpha"], [slots])
        require(gradient["gradient_norm"] > 0, "Zero gradient")
        ordinary, _, _ = fit(runtime, cell, 3, .03)
        explicit = explicit_control_fit(runtime, cell)
        # Adam magnifies differences in near-zero coordinates from equivalent
        # FP32 reductions. Check overall parameter and prediction parity as well
        # as independently checked gradients; retain the worst coordinate.
        parameter_relative_l2 = float((ordinary-explicit).norm()/ordinary.norm())
        labels = cell["y"][cell["initial"]]
        ordinary_p = runtime.predict(ordinary, labels, cell["X"][sample], cell["dims"]["n_classes"])
        explicit_p = runtime.predict(explicit, labels, cell["X"][sample], cell["dims"]["n_classes"])
        prediction_max_delta = float((ordinary_p-explicit_p).abs().max())
        print(f"SMOKE {name}: parameter relL2={parameter_relative_l2:.3g}, "
              f"maxabs={float((ordinary-explicit).abs().max()):.3g}, prediction maxabs={prediction_max_delta:.3g}", flush=True)
        require(parameter_relative_l2 < 1e-5, "Optimizer parameter relative L2 differs")
        torch.testing.assert_close(ordinary_p, explicit_p, atol=2e-5, rtol=2e-5)
        replay = {}
        for weight in [0., 1.]:
            values, labels, _ = fit(runtime, cell, 25, .01, cell["teacher"], weight)
            observed = {}
            for split, queries, y in [("val", cell["validation"], cell["val_y"]),
                                       ("test", cell["queries"], cell["test_y"])]:
                probabilities = runtime.predict(values, labels, queries, cell["dims"]["n_classes"], "embedding")
                acc, auc, ll = metrics(y, probabilities.cpu().numpy())
                observed.update({f"{split}_acc": acc, f"{split}_auc": auc, f"{split}_logloss": ll})
            old = reference[(reference.dataset == name) & (reference.seed == 41) &
                            (reference.space == "embedding") & (reference.kl_weight == weight) &
                            (reference.steps == 25) & (reference.learning_rate == .01)].iloc[0]
            errors = {key: abs(value-float(old[key])) for key, value in observed.items()}
            require(max(errors.values()) <= 2e-5, f"Historical recipe replay failed: {errors}")
            replay[str(weight)] = errors
        require(all(not p.requires_grad and p.grad is None for p in runtime.model.parameters()), "Model mutated")
        reports.append({"dataset": name, "seed": 41, "gradient_identity": gradient,
                        "three_step_optimizer_max_abs_delta": float((ordinary-explicit).abs().max()),
                        "three_step_optimizer_relative_l2": parameter_relative_l2,
                        "three_step_prediction_max_abs_delta": prediction_max_delta,
                        "historical_recipe_replay_abs_delta": replay,
                        "preparation": cell["fingerprints"]})
        del cell, slots, ordinary, explicit, values, labels, logits
        gc.collect()
        torch.cuda.empty_cache()
    report = {"passed": True, "source_sha256": {f: sha(ROOT/f) for f in SOURCE_FILES},
              "reference_identities": identities, "source_artifact_identities": artifact_identities,
              "torch": torch.__version__, "numpy": np.__version__, "reports": reports}
    path = OUTPUT / "smoke" / f"{json_id(report)}.json"
    write_json_once(path, report)
    print(f"SMOKE PASSED {path}", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-report", type=str)
    args = ap.parse_args()
    torch.set_num_threads(4)
    original, matched, reference, checkpoint, identities = validate_reference()
    names = matched["datasets"]
    artifacts = source_artifact_manifest(names)
    runtime = FrozenTuneTablesRuntime(checkpoint, "cuda")
    if args.smoke:
        bundles = build_tabarena_datasets(subset=["credit-g", "maternal_health_risk"], fold=0,
                                          max_train=16000, verbose=False)
        smoke(runtime, bundles, reference, identities, artifacts)
        return 0
    candidates = sorted((OUTPUT/"smoke").glob("*.json"))
    require(bool(args.smoke_report) or len(candidates) == 1, "Pass an unambiguous --smoke-report")
    smoke_path = ROOT / args.smoke_report if args.smoke_report else candidates[0]
    proof = json.loads(smoke_path.read_text())
    require(proof["passed"] is True and proof["reference_identities"] == identities, "Smoke source mismatch")
    require(proof["source_artifact_identities"] == artifacts, "Smoke preparation artifacts changed")
    sources = {f: sha(ROOT/f) for f in SOURCE_FILES}
    require(proof["source_sha256"] == sources, "Runner changed after smoke; rerun smoke")
    require(proof["torch"] == torch.__version__ and proof["numpy"] == np.__version__, "Smoke environment changed")
    protocol = {
        "version": "confidence_matched_uniform_smoothing_embedding_schedule_v1",
        "datasets": names, "seeds": SEEDS, "steps_grid": STEPS, "lr_grid": LRS,
        "fold": 0, "budget": 512, "batch_size": 512, "max_train": 16000, "test_cap": 2000,
        "space": "embedding", "objective": "confidence_matched_ls", "expected_rows": 1575,
        "reference_protocol": REFERENCE.name, "source_protocol": MATCHED.name,
        "checkpoint_sha256": original["checkpoint_sha256"], "reference_identities": identities,
        "source_artifact_identities": artifacts, "source_sha256": sources,
        "inherited_source_sha256": original["source_sha256"],
        "smoke_report": str(smoke_path.relative_to(ROOT)), "smoke_sha256": sha(smoke_path),
        "alpha_rule": ".5*mean_training_OOF(1-q_y)/(1-1/C)",
        "objective_details": "2*CE((1-alpha)*onehot+alpha/C,p), implemented by unchanged CE+KL loop",
        "teacher_information": "one scalar correct-label confidence per dataset/seed training pool",
        "optimizer": original["optimizer"], "minibatches": original["minibatches"],
        "evaluation_temperature": .8, "evaluation_batch_size": 512, "dtype": "float32",
        "scoring": "raw FP32 runtime.predict probabilities, exact original sweep metrics helper",
        "scoring_comparison": "original mixed LS ledger used FP64 normalization; uniform-v1 primary common/raw_fp32 rescoring shares this raw convention",
        "selection": "argmax finite validation AUC per dataset/seed/objective; tie: lr ascending then steps ascending",
        "shared_schedule": {"steps": 100, "learning_rate": .03},
        "statistical_unit": "pair objectives by dataset/seed; average three seeds; bootstrap 35 datasets",
        "timing_status": "diagnostic only; no deployment/runtime claims", "torch": torch.__version__, "numpy": np.__version__,
    }
    pid = json_id(protocol)
    output = OUTPUT / pid
    write_json_once(output/"protocol.json", protocol)
    for file in SOURCE_FILES:
        dest = output/"source_snapshot"/file
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists(): require(sha(dest) == sources[file], "Source snapshot changed")
        else: dest.write_bytes((ROOT/file).read_bytes())
    table = output/"results.csv"
    done = set()
    if table.exists():
        prior = pd.read_csv(table)
        require(not prior.duplicated(KEY).any(), "Duplicate resume keys")
        require(set(prior.protocol_id) == {pid}, "Wrong resume protocol")
        for row in prior.itertuples():
            require(sha(output/row.preparation_file) == row.preparation_sha256, "Resume preparation changed")
            require(sha(output/row.prediction_file) == row.prediction_sha256, "Resume predictions changed")
            done.add((row.dataset, int(row.seed), float(row.learning_rate), int(row.steps)))
    bundles = build_tabarena_datasets(subset=names, fold=0, max_train=16000, verbose=False)
    require(sorted(bundles) == names, "Missing task bundles")
    print(f"PROTOCOL {pid}: {len(done)}/1575 rows complete; {table}", flush=True)
    started = time.perf_counter()
    errors = 0
    for name in names:
        for seed in SEEDS:
            if all((name, seed, lr, steps) in done for lr in LRS for steps in STEPS): continue
            try:
                cell, prepare_seconds = elapsed_call(lambda: prepare(runtime, bundles[name], name, seed, reference), "cuda")
                directory = output/"artifacts"/name/str(seed)
                preparation = directory/"preparation.json"
                write_json_once(preparation, cell["fingerprints"])
                prep_digest = sha(preparation)
                for lr in LRS:
                    for steps in STEPS:
                        key = (name, seed, lr, steps)
                        if key in done: continue
                        (values, labels, losses), seconds = elapsed_call(lambda: fit(runtime, cell, steps, lr), "cuda")
                        val = runtime.predict(values, labels, cell["validation"], cell["dims"]["n_classes"], "embedding").cpu().numpy()
                        test = runtime.predict(values, labels, cell["queries"], cell["dims"]["n_classes"], "embedding").cpu().numpy()
                        vacc, vauc, vll = metrics(cell["val_y"], val)
                        tacc, tauc, tll = metrics(cell["test_y"], test)
                        require(np.isfinite([vacc, vauc, vll, tacc, tauc, tll]).all(), "Nonfinite metrics")
                        prediction_file = directory/f"predictions_lr{lr:g}_steps{steps}.npz"
                        # An uncommitted prediction file can exist after interruption; only CSV-committed rows count.
                        np.savez_compressed(prediction_file, validation=val, test=test,
                                            validation_y=cell["val_y"], test_y=cell["test_y"])
                        row = dict(protocol_id=pid, dataset=name, fold=0, seed=seed, space="embedding",
                                   objective="confidence_matched_ls", budget=512, steps=steps, learning_rate=lr,
                                   **cell["dims"], **{k: cell["info"][k] for k in ["alpha", "teacher_mean_correct_probability",
                                                                             "effective_mean_correct_probability"]},
                                   fit_seconds=seconds, prepare_seconds=prepare_seconds,
                                   val_auc=vauc, val_acc=vacc, val_logloss=vll, test_auc=tauc, test_acc=tacc,
                                   test_logloss=tll, **losses, teacher_source="source_protocol_cache",
                                   initial_source="source_protocol_cache", preparation_file=str(preparation.relative_to(output)),
                                   preparation_sha256=prep_digest, prediction_file=str(prediction_file.relative_to(output)),
                                   prediction_sha256=sha(prediction_file))
                        fresh = not table.exists()
                        with table.open("a", newline="") as handle:
                            writer = csv.DictWriter(handle, fieldnames=FIELDS)
                            if fresh: writer.writeheader()
                            writer.writerow(row)
                            handle.flush()
                            os.fsync(handle.fileno())
                        done.add(key)
                        del values, labels, val, test
                print(f"OK {name} seed={seed} alpha={cell['info']['alpha']:.6f}: {len(done)}/1575; elapsed={time.perf_counter()-started:.1f}s", flush=True)
                del cell
            except Exception as exc:
                errors += 1
                detail = dict(dataset=name, seed=seed, error=repr(exc), traceback=traceback.format_exc())
                with (output/"errors.jsonl").open("a") as handle:
                    handle.write(json.dumps(detail)+"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                print(detail["traceback"], flush=True)
            finally:
                gc.collect()
                torch.cuda.empty_cache()
    frame = pd.read_csv(table)
    require_grid(frame, names)
    require(source_artifact_manifest(names) == artifacts, "Source preparation artifacts mutated")
    require(validate_reference()[-1] == identities, "Reference artifacts mutated")
    write_json_once(output/"completion.json", {"complete": True, "rows": len(frame), "protocol_id": pid,
                                              "results_sha256": sha(table), "source_immutability_verified": True})
    print(f"COMPLETE {len(frame)}/1575; {errors} failed cells; {output}", flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
