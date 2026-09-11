# Regression target-support experiment

**Completed: 96 new 100-step fits across all eight eligible regression tasks, three paired seeds and four arms.** Results use the fixed protocol and independently recomputed predictions and losses. The experiment tests target-range truncation in a first shard; it does not evaluate general regression quality on all thirteen tasks or repaired multi-leaf composition.

## Main findings

All R² differences below are in raw R² units. Confidence intervals resample datasets after averaging their three paired seed effects; they do not treat 24 seeds as 24 independent tasks.

| Contrast | Mean difference [95% interval] | Positive task effects |
|---|---:|---:|
| 5% shared-initializer final − original final | +0.7248 [+0.4898, +0.9732] | 8/8 |
| 1% shared-initializer final − original final | +0.2592 [+0.1246, +0.4252] | 8/8 |
| Original final − own encoded baseline | -0.0996 [-0.1547, -0.0493] | 0/8 |
| 5% shared final − own encoded baseline | +0.6252 [+0.3587, +0.9070] | 7/8 |
| Stronger final − own encoded baseline | -0.0561 [-0.1418, +0.0187] | 4/8 |
| Stronger encoded − shared encoded | +0.8348 [+0.5966, +1.0607] | 8/8 |
| Stronger final − shared final | +0.1535 [+0.0838, +0.2274] | 7/8 |

## Absolute mean R²

All arms receive equal dataset weight. The original and shared-initializer arms have identical encoded baselines.

| Arm | Encoded baseline | Final (100 steps) |
|---|---:|---:|
| Original first shard | -0.5603 | -0.6599 |
| 1% support, shared initializer | -0.5603 | -0.4007 |
| 5% support, shared initializer | -0.5603 | +0.0650 |
| 5% support, target-coverage initializer | +0.2745 | +0.2184 |

The large support effect starts from a poor original final score. Target-coverage initialization gives the highest aggregate R² before optimization; the fixed optimization schedule does not reliably improve it. Negative R² values are retained, and differences can exceed one because R² has no finite lower bound.

## Primary decisions and secondary metrics

The two primary one-sided task sign tests use Holm correction. They test directional consistency across tasks, a different null from a mean-effect bootstrap interval.

- support05: 8/8 positive task effects; raw p = 0.00390625; Holm-adjusted p = 0.00781250; passes the prespecified 0.05 threshold.
- strong_optimization: 4/8 positive task effects; raw p = 0.63671875; Holm-adjusted p = 0.63671875; does not pass the prespecified 0.05 threshold.

Normalized MAE divides each task’s error by its fixed calibration target scale. Negative differences favor the final/intervened arm:

- 5% shared final − original final: -0.2721 [-0.3749, -0.1847]; lower error on 8/8 tasks.
- Stronger final − its own encoded baseline: +0.0083 [-0.0241, +0.0437]; lower error on 4/8 tasks.

Clipped-bin NLL is a discrete diagnostic, not a continuous density score. Its corresponding changes are -1.9377 [-2.2724, -1.6073] and -0.1201 [-0.2517, +0.0044] nats.

## Per-task effects

| Dataset | 5% support ΔR² | Stronger optimization ΔR² |
|---|---:|---:|
| Food_Delivery_Time | +0.4982 | -0.0390 |
| QSAR-TID-11 | +0.5945 | -0.2583 |
| diamonds | +0.1490 | +0.0611 |
| houses | +1.1685 | +0.0470 |
| miami_housing | +0.7034 | +0.0189 |
| physiochemical_protein | +0.6099 | -0.0732 |
| superconductivity | +1.3248 | +0.0220 |
| wine_quality | +0.7504 | -0.2271 |

## Sensitivity and interpretation

- 5% support: median task effect +0.6566; leave-one-task-out mean range [+0.6391, +0.8071]. The prespecified seven-task sensitivity excluding ordinal-valued wine_quality gives +0.7212 [+0.4581, +0.9913].
- Stronger optimization: median task effect -0.0100; leave-one-task-out mean range [-0.0728, -0.0272]. The prespecified seven-task sensitivity excluding ordinal-valued wine_quality gives -0.0316 [-0.1169, +0.0316].

These are benchmark-seen tasks under an artificial target-sorted partition. Calibration features and target moments use the reserved calibration set and remain fixed across all arms; the shared target moments already convey some global distribution information. Whole-record swaps jointly change features, scalar targets and local OOF-teacher targets. Stronger initialization is evaluated against its own encoded baseline. Neither an interval nor a task-sign result establishes success on unseen task families or an online source of new support.

## Correctness and precision

BF16 exceeded the native distribution-parity tolerance, so this campaign uses FP32. Deterministic math attention and strict deterministic execution resolve the cross-process optimization mismatch found during preflight. The same generalized fitter reproduced all 88 three-step smoke arrays and checked history/loss values exactly before production. Native FP32 forward and public-wrapper parity also passed, and failed/superseded attempts remain archived.

The separate CPU audit checked **96 fits, 576 prediction panels, all 9,600 training updates, 44,736 numeric fields, 2,064 exact array comparisons and 542 hashes**. Maximum absolute independently recomputed CE/KL/total-loss discrepancy was 8.05e-07. All 96 saved-token prediction replays had exactly zero error. Frozen checkpoint state and fixed scalar labels remained unchanged. The audit recomputes saved outputs; it does not independently repeat all GPU training.

The separate statistical audit reproduced 608 summary values, with maximum absolute discrepancy 4.44e-16.

## Files

- [Fixed primary protocol](PRIMARY_PROTOCOL.md)
- [Preflight report and resolved numerical issues](PREFLIGHT_REPORT.md)
- [Dataset feasibility and all five exclusions](DATASET_FEASIBILITY.md)
- [Per-task performance figure](regression_support_effects.png)
- Raw results and 100-step probability traces: `results/review_revision/regression_support/primary/`.
- Independent per-condition audits: `results/review_revision/regression_support/primary_audit/`.
- Audited metric tables, all paired effects and exact intervals: `results/review_revision/regression_support/analysis/`.

Paper integration and final PDF checks are recorded in [PAPER_UPDATE.md](PAPER_UPDATE.md).
