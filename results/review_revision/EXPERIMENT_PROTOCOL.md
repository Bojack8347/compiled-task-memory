# Review revision experiments

These experiments address the requested same-checkpoint context-optimization comparison, train-only preprocessing correction, and combined deployment workload. They are distinct from the historical CSVs in `results/`; those numbers must not be relabeled as corrected results.

## Clean classification confirmation

Official TabArena v0.1 fold 0, all 35 eligible classification tasks, training cap 16,000, class-preserving test cap 2,000, seeds 41/42/43. Every model family receives the same full outer training pool. All frame preprocessing is fitted after the official split and training cap. No calibration holdout or temperature fitting is used in this new comparison. Imported source hashes are recorded in `clean_source_manifest.json`.

For each of TabDPT and TabICLv2, run full context, 512 selected rows, 512 label-only optimized slots, and 512 CE+KL optimized slots. Both optimization arms use 100 steps, the same initialization, and the same O(B) sampled minibatches. Teacher targets use two stratified folds at the ICL stage. This is 840 quality results. XGBoost (300 trees) and CatBoost (1,000 iterations), each at defaults and with 10-trial tuning, add 140 results; tree tuning refits the frame transformer within its own training holdout and refits the winner on the full outer split.

The clean quality and CPU-tree runs may overlap. Their recorded fit times are diagnostic, not evidence for an uncontended serving frontier. The change to an equal full training pool also means differences from historical means are not an isolated estimate of the effect of preprocessing leakage.

## Original TuneTables checkpoint comparison

Use the actual bundled TabPFN v1 checkpoint, its recorded SHA-256, K=512, all 35 tasks, seeds 41/42/43. Use the same stratified 85% learning pool and 15% validation partition for every arm. Fit shared frame preprocessing and scaling only on the learning pool. The 2x2 factorial compares feature-space and embedding-space contexts, each with label-only and CE+OOF-KL objectives. All four arms use the same initialization rows, minibatches, 100 Adam steps and learning rate 0.03. OOF teacher folds refit their own preprocessing on the opposite fold only.

Also run selected rows, exact cached full context, and the released TuneTables optimization/stopping recipe on that same checkpoint and partition. The released arm has explicit adapters for the shared preprocessing and fixed split, and uses its prompt-only (NC) serving mode; it is not called an unmodified end-to-end pipeline or part of the fixed-step factorial. The released local implementation stops on training loss; the validation partition is used for its evaluation. Per-fit diagnostics record query-batch and optimizer-update counts. Checks confirmed that the released implementation already handles small batches; no small-pool sampler correction is applied. Seven arms times 35 tasks times three seeds produce 735 rows. Tiny or one-task smoke runs are separate and are not scientific results or a basis for selecting the global recipe. Quality campaigns may share the GPU; their observed times are diagnostic. The combined deployment campaign is measured separately without other experiment jobs competing for the device.

## Combined deployment workload

Use the first eight alphabetically ordered eligible real TabArena tasks with at least 4,000 training rows, selected before examining workload results. On TabDPT, fit all frame/scaler/model-normalization state on a fixed stratified 512-row calibration partition of the outer training split. This calibration partition is excluded from learning leaves and is explicitly nondeletable. No future arrival or deleted shard fits those statistics.

Split the remaining training rows into four arriving shards under IID and class-sorted orders, for seeds 41/42/43. Each leaf uses a single 100-step CE+OOF-KL nested recipe with prefixes 128/256/512; rebuild one ordered 512-slot root from surviving leaves and serve its prefixes. Evaluate after all four arrivals and after deleting the first shard. Compare against matched selected rows, exact cached full context, and the same teacher-guided nested recipe recompiled from retained data. This produces 48 conditions and 2,400 quality/timing rows.

Record total retained leaf/root/preprocessing state and serialized artifact size, complete raw-query batch-1 and batch-1,000 warm latency (median of three synchronized calls after a warmup, shared backbone already loaded), full update/merge cost, and deletion through rebuilt-root readiness. Exported memories contain explicit fitted statistics and surviving slots, not raw training rows. Verify serialization, root reconstruction from surviving independent leaves, and predictions in a fresh process using only the artifact, shared checkpoint, and held-out test probes. The guarantee is structural shard-memory removal conditional on fixed calibration, not privacy or individual-row unlearning.

## Analysis

Average repeated seeds and folds within a dataset before paired bootstrap resampling of datasets (10,000 resamples). Show means, paired differences, intervals, and dataset counts. Do not treat a confidence interval spanning zero as proof of equivalence. Inference is withheld until the required cells are complete; smoke, historical, and primary protocols are never pooled.

## Canonical statistical implementation

`dataset_statistics.py` is the shared implementation used by the new static,
matched-context, and deployment reports and by the corrected historical fold,
tuning, extra-baseline, TuneTables, and paper-number audits. It pairs arms before
averaging seeds within each dataset/fold and then folds within each dataset;
10,000 percentile bootstrap resamples use independent datasets and random seed
2027. Intervals are unadjusted and are not equivalence tests. Regression tests
verify that replicating correlated folds cannot narrow the interval and that
unequal seed counts do not reweight folds or datasets.

Corrected historical audit outputs are in `historical_statistics/`. These are
statistical recomputations of historical measurements, not leakage-corrected
reruns. Their original raw CSVs and manuscript numbers remain unchanged. Small
endpoint differences from previous correct manual audits can arise from the
standardized bootstrap seed; the resampling unit is the substantive correction.

Deployment update timings exclude the separately recorded fixed calibration fit and shared-backbone loading. They include leaf encoding, teacher generation, optimization and root reconstruction as applicable; deletion is timed through in-memory root readiness. Artifact sizes are fully serialized sizes; durable disk commits are not included in the update-to-ready timer.

## Per-objective recipe selection (added 7 Sep 2026)

Addresses the independent review's first decisive weakness: the teacher result
was measured at one slot budget, 100 steps, one learning rate and one KL weight,
so a KL term could be helping only by regularizing an overfitting CE arm.

Steps {25,50,100,200,400} crossed with learning rates {0.01,0.03,0.1}, both
context spaces and both objectives, on the same 35 fold-0 tasks, three seeds,
TabPFN v1 checkpoint, 85/15 partition, train-only preprocessing, warm start,
minibatch stream and 2-fold OOF teacher as the matched-context protocol.
6,300 fits, zero failures. Cached teachers, warm starts and split indices are
reused from protocol da511c696d054bb4 only after the recomputed split is
verified to match. Minibatches are nested (a run of S steps takes the first S
draws of one seeded stream); the cosine schedule is not, so every step budget is
a separate optimization run. At (100 steps, lr 0.03) the sweep reproduces the
matched-context factorial exactly, bit for bit on test AUC.

Selection takes the highest AUC on the held-out 15% partition per (dataset,
seed, space, objective); test AUC is reported at that recipe. Selection never
sees test labels and is identical for both objectives. Harness
`benchmark_recipe_sweep_revision.py`, analysis `analyze_recipe_sweep_revision.py`
(canonical dataset bootstrap), raw `results/review_revision/recipe_sweep/`.

Result: the teacher contrast survives per-objective selection in both spaces.
Embedding falls from +1.84 [+0.95,+2.80] to +1.16 [+0.59,+1.80] (29/35 wins);
feature is essentially unchanged, +0.70 [+0.39,+1.02] to +0.65 [+0.39,+0.95]
(27/35). The CE arm gains +1.09 [+0.65,+1.53] from its own schedule in embedding
space and prefers shorter runs (median 50 steps against 100 for CE+KL); at
lr=0.03 its mean AUC falls 0.8087 -> 0.7836 from 25 to 400 steps while CE+KL
stays within 0.5 points. Suppressing that degradation is part of the embedding
effect but not all of it: in feature space CE does not degrade, CE+KL improves
out to 400 steps, and selection barely moves the contrast. The KL coefficient,
slot budget and fold remain fixed.

## Natural-group arrivals (added 7 Sep 2026)

Addresses the independent review's second decisive weakness, which asked for a
quality/update/storage tradeoff on independent natural groups rather than
synthetic IID and class-sorted permutations.

Cohort and partition come from the manifest locked before any learned-merger
outcome (`learned_merge_confirmation_candidates.json`, SHA-256 b646bf54...):
SDSS17/plate, churn/state, students_dropout_and_academic_success/Course and
online_shoppers_intention/Region, four intact-group learning blocks each plus a
fixed nondeletable 512-row calibration group selection. Whole real groups are
never split across leaves; the calibration remainder is quarantined.
`grouped_merge_confirmation_partition.partition_for_dataset` verifies the
manifest hash, the pinned raw-frame cache, row alignment, class vocabulary,
block sizes and position hashes before returning; its provenance record is
stored in the audit for every condition.

DEVIATION TO DISCLOSE: the manifest was locked for a confirmation of the learned
merger, gated on that pilot passing its development screens. Both screens
failed, so the learned merger is not used. What is run here is the same simple
composition as the eight-task workload (independent leaf compilation, ordered
bounded-root merge, structural whole-shard removal). This is therefore a newly
declared analysis on a pre-locked cohort and partition, not the pre-registered
learned-merger confirmation. The four datasets appeared in earlier static
campaigns, so they are deployment-new group workloads on previously evaluated
data, not unseen datasets. Four datasets give four independent units; three
seeds do not make twelve, and the intervals are descriptive.

Harness: `benchmark_deployment_revision.py --orders grouped groupediid` (new
locked-partition branch; existing iid/classsorted behaviour unchanged and its
unit tests still pass), K in {128,256,512}, 100 steps, seeds 41/42/43, 2,000-row
test cap, 128-feature deployment cap, calibration-only preprocessing.
4 datasets x 3 seeds x 2 orders = 24 conditions, 1,200 rows, 0 failures, no
missing/unexpected/duplicate/nonfinite cells. Raw in
`results/review_revision/deployment_natural_groups/`.

Result (K=512, fourth arrival, memory minus baseline, AUC points): against
selected rows +0.09 [-0.62,+1.06] under natural groups but -0.75 [-1.21,-0.30]
under the matched IID permutation of the same rows; against joint recompilation
-1.48 [-2.55,-0.48] grouped and -1.69 [-2.61,-0.72] IID; against cached full
context -1.99 and -2.07. Natural grouping therefore costs essentially nothing
relative to its own IID control (compiled 0.9137 grouped vs 0.9129 IID), in
sharp contrast to the class-sorted stress test on the eight-task cohort where
the deficit to recompilation widened from 1.55 to 4.23 points. Real group
structure is benign; class-sorted arrival is a worst case, not a proxy for it.
Recompilation still wins on all four datasets (SDSS17 -0.14, students -1.26,
online shoppers -1.53, churn -2.98). Feasibility replicates: retained raw bytes
0 for the memory against 258,985 for every baseline, deletion to ready 2.24 ms
against a 3.91 s recompile, and the memory remains the larger artifact
(5.26 MB against 1.53 MB plus 0.26 MB of rows).

## Large-table scale point (added 7 Sep 2026)

Addresses the remaining storage objection: on the eight-task and natural-group
cohorts the raw tables are only 0.26-0.40 MB, so the compiled memory is the
LARGER artifact and the storage axis argues against the method. This measures
where that inverts.

airlines (OpenML 1169, binary, 531,383 training rows) capped to 250,000 by a
class-stratified subsample (seed 2027), IID arrivals, four shards of 62,372
rows, K in {128,256,512}, 100 steps, 512-row fixed calibration, 2,000-row test
cap, seed 41. Harness `benchmark_deployment_revision.py --large-tables
--max-train`, new flags; existing suite path and its unit tests unchanged.
Raw in `results/review_revision/deployment_large_table/`.

SCOPE: one dataset, ONE SEED, IID order only. The run was stopped deliberately
during the fourth arrival's recompile; seeds 42/43 and the
deletion event were not run. This is a scale measurement of cost and bytes, not
a paired quality contrast, and it is reported as such. Byte and update-cost
figures are deterministic given the retained row count; quality at one seed is
descriptive only.

Storage (total retained state, memory vs raw-retaining baselines), by arrival:
62,372 rows 2.11 vs 3.93 MB; 124,744 rows 3.16 vs 6.80 MB; 187,116 rows 4.21 vs
9.67 MB; 249,488 rows 5.26 vs 12.54 MB. The memory's state is set by the shard
count, not the row count, so at the fourth arrival it is the same 5.26 MB as on
the small cohorts while the baselines have grown past it. The crossover is near
90,000 retained rows at this table's ~46 bytes/row. Cached full context reaches
25.0 GB at 249,488 rows.

Update cost (seconds) by retained rows, the fixed-cost law made explicit:
  62,372   memory 79.8   recompile 79.0
  124,744  memory 79.0   recompile 466.3
  187,116  memory 79.1   recompile 1433.4
  249,488  memory 79.1   recompile NOT COMPLETED (run stopped during this arm ~45 min
                                after the preceding arm's row; no measurement exists)
The memory compiles only the arriving shard, whose size is fixed, so its update
cost is constant in N; joint recompilation reprocesses every retained row and
its out-of-fold teacher attends over half the pool, so it grows superlinearly.
Cached full context rebuild grows 3.9 -> 48.7 s over the same range.
