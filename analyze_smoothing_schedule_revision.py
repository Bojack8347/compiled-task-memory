#!/usr/bin/env python3
"""Strict complete-grid analysis of the separate confidence-matched LS sweep.

Use .venv/bin/python. Select on validation AUC, average three seeds within each
of 35 datasets, and use the canonical paired dataset percentile bootstrap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from dataset_statistics import bootstrap_delta
from smoothing_schedule_protocol import (
    ROOT, OUTPUT, REFERENCE, MATCHED, STEPS, LRS, SEEDS, KEY,
    sha, array_sha, json_id, require, require_grid, validate_reference, source_artifact_manifest,
)

ARMS = ["ce", "ce_kl", "confidence_matched_ls"]
METRICS = ["val_auc", "val_acc", "val_logloss", "test_auc", "test_acc", "test_logloss"]
UNIFORM = ROOT / "results/review_revision/label_smoothing/3439f509f6466f63/v1_uniform_rescoring"


def read_scores(path):
    # Highest-validation-AUC selection must preserve serialized binary64 values.
    # Pandas' default parser can collapse distinct values into an artificial tie.
    return pd.read_csv(path, float_precision="round_trip")


def strict_load(directory):
    protocol = json.loads((directory/"protocol.json").read_text())
    require(json_id(protocol) == directory.name, "Control protocol ID mismatch")
    require(protocol["version"] == "confidence_matched_uniform_smoothing_embedding_schedule_v1", "Unknown control protocol")
    original, matched, reference, checkpoint, identities = validate_reference()
    # The frozen protocol helper validates source identity and the complete grid;
    # parse score values faithfully here without modifying that locked helper.
    reference = pd.concat([read_scores(path) for path in sorted(REFERENCE.glob("results_shard*.csv"))], ignore_index=True)
    require(protocol["reference_identities"] == identities, "Original reference files changed")
    require(protocol["inherited_source_sha256"] == original["source_sha256"], "Inherited sources mismatch")
    require(protocol["source_artifact_identities"] == source_artifact_manifest(matched["datasets"]), "Source preparation files changed")
    require(protocol["checkpoint_sha256"] == original["checkpoint_sha256"], "Checkpoint mismatch")
    require(protocol["datasets"] == matched["datasets"] and protocol["seeds"] == SEEDS, "Cohort mismatch")
    require(protocol["steps_grid"] == STEPS and protocol["lr_grid"] == LRS, "Recipe grid mismatch")
    require(protocol["space"] == "embedding" and protocol["objective"] == ARMS[2], "Control arm mismatch")
    for name, digest in protocol["source_sha256"].items():
        require(sha(ROOT/name) == digest and sha(directory/"source_snapshot"/name) == digest, f"Control source changed: {name}")
    smoke = ROOT/protocol["smoke_report"]
    require(sha(smoke) == protocol["smoke_sha256"] and json.loads(smoke.read_text())["passed"], "Smoke evidence mismatch")
    completion = json.loads((directory/"completion.json").read_text())
    require(completion["complete"] and completion["rows"] == 1575 and completion["protocol_id"] == directory.name,
            "Incomplete control sweep")
    require(completion["source_immutability_verified"], "Missing final source audit")
    require(sha(directory/"results.csv") == completion["results_sha256"], "Completed control ledger changed")
    frame = read_scores(directory/"results.csv")
    require_grid(frame, protocol["datasets"])
    require(len(frame) == protocol["expected_rows"] == 1575, "Unexpected control count")
    for key, expected in {"protocol_id": directory.name, "fold": 0, "budget": 512, "space": "embedding",
                          "objective": ARMS[2], "teacher_source": "source_protocol_cache",
                          "initial_source": "source_protocol_cache"}.items():
        require((frame[key] == expected).all(), f"Control identity mismatch: {key}")
    require(np.isfinite(frame[METRICS+["alpha", "teacher_mean_correct_probability", "effective_mean_correct_probability",
                                     "fit_seconds", "prepare_seconds", "initial_loss", "final_loss"]].to_numpy()).all(),
            "Nonfinite control fields")
    require(frame.alpha.between(0, 1).all(), "Invalid alpha")
    require((frame.fit_seconds >= 0).all() and (frame.prepare_seconds >= 0).all(), "Invalid timing")
    for name in ["val_auc", "test_auc", "val_acc", "test_acc"]:
        require(frame[name].between(0, 1).all(), f"Invalid metric range: {name}")
    max_score_delta = 0.
    for (name, seed), group in frame.groupby(["dataset", "seed"], sort=True):
        require(group.preparation_file.nunique() == group.preparation_sha256.nunique() == 1, "Mixed preparation per cell")
        first = group.iloc[0]
        preparation = directory/first.preparation_file
        require(sha(preparation) == first.preparation_sha256, "Preparation evidence changed")
        prep = json.loads(preparation.read_text())
        require(prep["dataset"] == name and prep["seed"] == seed, "Preparation cell mismatch")
        require(prep["source_protocol"] == MATCHED.name and prep["reference_protocol"] == REFERENCE.name, "Preparation source mismatch")
        for path, digest in prep["source_artifacts"].items():
            require(protocol["source_artifact_identities"][path] == digest, "Preparation manifest mismatch")
        source = MATCHED/"artifacts"/name/str(seed)
        with np.load(source/"oof_teacher.npz") as saved:
            teacher = saved["probabilities"]
        require(array_sha(teacher) == prep["teacher"], "Teacher array identity mismatch")
        require(array_sha(np.load(source/"initial_K512.npy")) == prep["initial"], "Initialization identity mismatch")
        dimensions = prep["dimensions"]
        old = reference[(reference.dataset == name) & (reference.seed == seed)]
        for key, expected in dimensions.items():
            require((group[key] == expected).all() and (old[key] == expected).all(), f"Pairing dimensions differ: {key}")
        for key in ["alpha", "teacher_mean_correct_probability", "effective_mean_correct_probability"]:
            require(np.allclose(group[key], prep["control"][key], atol=1e-14, rtol=0), f"Control coefficient mismatch: {key}")
        c = dimensions["n_classes"]
        expected_alpha = .5*(1-first.teacher_mean_correct_probability)/(1-1/c)
        require(abs(first.alpha-expected_alpha) < 1e-14, "Alpha rule mismatch")
        require(abs(first.effective_mean_correct_probability-.5*(1+first.teacher_mean_correct_probability)) < 1e-14,
                "Effective confidence mismatch")
        for row in group.itertuples():
            path = directory/row.prediction_file
            require(sha(path) == row.prediction_sha256, "Prediction artifact changed")
            with np.load(path) as saved:
                for split, ykey, nkey in [("validation", "validation_y", "n_validation"), ("test", "test_y", "n_test")]:
                    p, y = saved[split], saved[ykey]
                    require(p.dtype == np.float32, "Prediction precision mismatch")
                    require(p.shape == (dimensions[nkey], c) and len(y) == dimensions[nkey], "Prediction shape mismatch")
                    require(np.isfinite(p).all() and (p >= 0).all(), "Invalid saved probabilities")
                    require(array_sha(y) == prep["validation_labels" if split == "validation" else "test_labels"], "Scoring labels changed")
                    np.testing.assert_allclose(p.sum(1), 1., atol=2e-6, rtol=0)
                    score = dict(acc=float(accuracy_score(y, p.argmax(1))),
                                 auc=float(roc_auc_score(y, p[:, 1]) if c == 2 else
                                           roc_auc_score(y, p, multi_class="ovr", average="macro", labels=np.arange(c))),
                                 logloss=float(log_loss(y, p, labels=np.arange(c))))
                    prefix = "val" if split == "validation" else "test"
                    for metric, value in score.items():
                        delta = abs(value-getattr(row, f"{prefix}_{metric}"))
                        require(delta < 2e-12, f"Prediction rescore mismatch: {name}/{seed}/{prefix}_{metric}")
                        max_score_delta = max(max_score_delta, delta)
    return protocol, frame, reference, {"complete_unique_grid": True, "source_identity": True,
        "control_rows": len(frame), "reference_rows": len(reference), "prepared_cells": 105,
        "rescored_prediction_artifacts": len(frame), "max_metric_rescore_absolute_delta": max_score_delta}


def selected(frame, how):
    keys = ["dataset", "seed", "objective"]
    require(not frame.duplicated(keys+["learning_rate", "steps"]).any(), "Duplicate selection recipes")
    require(np.isfinite(frame["val_auc"]).all(), "Nonfinite validation scores")
    if how == "shared":
        rows = frame[(frame.steps == 100) & (frame.learning_rate == .03)].copy()
    elif how == "validation_selected":
        # Stable deterministic tie breaking matches lr-then-steps source loop.
        rows = frame.sort_values(keys+["val_auc", "learning_rate", "steps"],
                                 ascending=[True, True, True, False, True, True], kind="stable")
        rows = rows.drop_duplicates(keys, keep="first")
    else:
        raise ValueError(f"Unknown selection method: {how}")
    require(not rows.duplicated(keys).any(), "Duplicate selected rows")
    require(len(rows) == frame[keys].drop_duplicates().shape[0], "Incomplete selection")
    return rows.set_index(keys).sort_index()


def paired_effect(picked, left, right):
    a = picked.xs(left, level="objective").test_auc
    b = picked.xs(right, level="objective").test_auc
    require(a.index.equals(b.index), "Arm pairing mismatch")
    return bootstrap_delta(a-b)


def selection_counts(best):
    out = {}
    for objective in ARMS:
        rows = best.xs(objective, level="objective")
        out[objective] = {"n": len(rows),
            "steps": {str(int(k)): int(v) for k, v in rows.steps.value_counts().sort_index().items()},
            "learning_rate": {str(float(k)): int(v) for k, v in rows.learning_rate.value_counts().sort_index().items()},
            "joint": [{"steps": int(s), "learning_rate": float(lr), "count": int(v)}
                      for (s, lr), v in rows.groupby(["steps", "learning_rate"]).size().items()]}
    return out


def continuity_check(shared):
    completion = json.loads((UNIFORM/"completion.json").read_text())
    require(completion["all_passed"] and completion["status"] == "complete", "Uniform rescoring incomplete")
    path = UNIFORM/"metrics.csv"
    require(sha(path) == completion["metrics_csv_sha256"], "Uniform rescoring ledger changed")
    old = read_scores(path)
    old = old[(old.family == "v1_embedding") & (old.runtime == "common") & (old.metric_convention == "raw_fp32")]
    require(not old.duplicated(["dataset", "seed", "objective"]).any() and len(old) == 315, "Uniform rescoring grid mismatch")
    old = old.set_index(["dataset", "seed", "objective"]).sort_index()
    require(old.index.equals(shared.index), "Uniform rescoring cohort mismatch")
    delta = shared.test_auc-old.test_auc
    return {"source": str(path.relative_to(ROOT)), "sha256": sha(path),
            "convention": "common runtime, raw FP32, batch size 512, temperature .8",
            "scope": "diagnostic continuity only; historical schedule CE/KL rows remain the primary paired reference",
            "max_shared_schedule_auc_absolute_difference": float(delta.abs().max()),
            "historical_shared_contrasts": {
                "teacher_minus_ls": paired_effect(old, "ce_kl", "confidence_matched_ls"),
                "ls_minus_ce": paired_effect(old, "confidence_matched_ls", "ce"),
                "teacher_minus_ce": paired_effect(old, "ce_kl", "ce")},
            "shared_auc_drift_by_objective": {
                arm: bootstrap_delta(delta.xs(arm, level="objective")) for arm in ARMS},
            "by_objective": {arm: {"max_abs_auc_difference": float(delta.xs(arm, level="objective").abs().max()),
                                     "mean_auc_difference_points": float(delta.xs(arm, level="objective").mean()*100),
                                     "cells_differing_more_than_1e_12": int((delta.xs(arm, level="objective").abs()>1e-12).sum())} for arm in ARMS}}


def analyze(directory):
    protocol, control, reference, audit = strict_load(directory)
    ref = reference[reference.space == "embedding"].copy()
    ref["objective"] = np.where(ref.kl_weight == 1., "ce_kl", "ce")
    columns = ["dataset", "seed", "objective", "steps", "learning_rate", *METRICS]
    frame = pd.concat([ref[columns], control[columns]], ignore_index=True)
    require_grid(frame, protocol["datasets"], extra={"objective": ARMS})
    shared, best = selected(frame, "shared"), selected(frame, "validation_selected")
    report = {"protocol_id": directory.name, "analysis_source_sha256": sha(Path(__file__)),
              "statistics_source_sha256": sha(ROOT/"dataset_statistics.py"),
              "datasets": protocol["datasets"], "n_datasets": 35, "n_seeds": 3,
              "expected_control_fits": 1575, "reference_embedding_fits": 3150,
              "selection": protocol["selection"], "csv_float_parsing": "round_trip; preserves serialized binary64 validation AUC before tie breaking", "shared_schedule": protocol["shared_schedule"],
              "bootstrap": {"unit": "dataset after averaging paired differences over three seeds", "resamples": 10000,
                            "seed": 2027, "interval": "unadjusted percentile 95%; not an equivalence test"},
              "audit": audit, "contrasts": {}, "mean_test_auc": {}, "tuning_gain": {},
              "selection_counts": selection_counts(best), "uniform_v1_continuity": continuity_check(shared)}
    dataset_rows = []
    for how, picked in [("shared", shared), ("validation_selected", best)]:
        report["contrasts"][how] = {"teacher_minus_ls": paired_effect(picked, "ce_kl", "confidence_matched_ls"),
                                     "ls_minus_ce": paired_effect(picked, "confidence_matched_ls", "ce"),
                                     "teacher_minus_ce": paired_effect(picked, "ce_kl", "ce")}
        per_dataset = picked.test_auc.groupby(["dataset", "objective"]).mean().unstack("objective")
        report["mean_test_auc"][how] = {arm: float(per_dataset[arm].mean()) for arm in ARMS}
        for dataset, row in per_dataset.iterrows():
            dataset_rows.append({"dataset": dataset, "selection": how,
                **{arm+"_test_auc": float(row[arm]) for arm in ARMS},
                "teacher_minus_ls_points": float((row.ce_kl-row.confidence_matched_ls)*100),
                "ls_minus_ce_points": float((row.confidence_matched_ls-row.ce)*100),
                "teacher_minus_ce_points": float((row.ce_kl-row.ce)*100)})
    for arm in ARMS:
        report["tuning_gain"][arm] = bootstrap_delta(best.xs(arm, level="objective").test_auc-
                                                     shared.xs(arm, level="objective").test_auc)
    alpha = control.drop_duplicates(["dataset", "seed"]).alpha
    report["alpha"] = {"n": len(alpha), "mean": float(alpha.mean()), "median": float(alpha.median()),
                       "minimum": float(alpha.min()), "maximum": float(alpha.max())}
    recipe_rows = []
    for (steps, lr), group in frame.groupby(["steps", "learning_rate"]):
        picked = group.set_index(["dataset", "seed", "objective"]).sort_index()
        recipe_rows.append({"steps": int(steps), "learning_rate": float(lr),
                            "teacher_minus_ls": paired_effect(picked, "ce_kl", "confidence_matched_ls"),
                            "ls_minus_ce": paired_effect(picked, "confidence_matched_ls", "ce")})
    report["per_shared_recipe"] = recipe_rows
    output = directory/"analysis"
    output.mkdir(exist_ok=True)
    best.reset_index().to_csv(output/"validation_selections.csv", index=False)
    pd.DataFrame(dataset_rows).to_csv(output/"dataset_contrasts.csv", index=False)
    control.drop_duplicates(["dataset", "seed"])[["dataset", "seed", "alpha", "teacher_mean_correct_probability",
                                                   "effective_mean_correct_probability"]].to_csv(output/"smoothing_coefficients.csv", index=False)
    (output/"analysis.json").write_text(json.dumps(report, indent=2)+"\n")
    lines = ["Confidence-matched uniform-smoothing embedding schedule sweep", "", 
             f"Protocol: {directory.name}. Complete: 1,575 LS fits; paired with 3,150 immutable embedding CE/CE+KL fits.",
             "35 fold-0 datasets, seeds 41–43; steps 25/50/100/200/400 × learning rate .01/.03/.1.",
             "Each objective selects its own recipe using validation AUC only; ties use increasing learning rate, then steps.",
             "Effects are AUC percentage points, averaging three paired seeds per dataset before 10,000 dataset bootstrap resamples.", "",
             "| Selection | Contrast | Mean Δ AUC (pp) | 95% CI | Dataset wins |",
             "|---|---|---:|---|---:|"]
    for how, contrasts in report["contrasts"].items():
        for name, result in contrasts.items():
            lo, hi = result["ci95_points"]
            lines.append(f"| {how} | {name} | {result['mean_delta_points']:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {result['dataset_win_fraction']:.1%} |")
    lines += ["", "Bootstrap intervals are unadjusted and do not establish equivalence when they cross zero.",
              "This result covers embedding contexts at K=512 and the specified schedule grid only.",
              "Raw FP32 common-runtime scoring matches the original recipe sweep and uniform-v1 rescoring's primary convention.",
              "The earlier mixed label-smoothing ledger normalized probabilities in FP64; it is not used as the schedule reference.",
              "Saved prediction artifacts were independently rescored, and all source/protocol/preparation identities were checked.",
              "", "Selection counts (105 dataset–seed cells per objective):"]
    for arm, counts in report["selection_counts"].items():
        lines.append(f"- {arm}: steps {counts['steps']}; learning rates {counts['learning_rate']}.")
    (output/"RESULTS.md").write_text("\n".join(lines)+"\n")
    artifacts = {str(path.relative_to(directory)): sha(path) for path in sorted(output.iterdir()) if path.name != "completion_audit.json"}
    (output/"completion_audit.json").write_text(json.dumps({**audit, "protocol_id": directory.name,
        "control_results_sha256": sha(directory/"results.csv"), "analysis_artifacts": artifacts}, indent=2)+"\n")
    print("\n".join(lines), flush=True)
    print(f"Analysis saved to {output}", flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep-dir", type=Path, default=OUTPUT/"815bc0dfe2a7989b")
    args = ap.parse_args()
    analyze(args.sweep_dir.resolve())


if __name__ == "__main__":
    main()
