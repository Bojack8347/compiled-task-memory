#!/usr/bin/env python3
"""Readable report from the completed and independently audited campaign."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
BASE=ROOT/'results/review_revision/regression_support'
def read(p):return json.loads(Path(p).read_text())
def effect(r):return f"{r['mean']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]"
s=read(BASE/'analysis/summary.json'); a=read(BASE/'primary_audit/completion.json'); stat=read(BASE/'analysis/independent_statistics_audit.json')
assert a['passed'] and stat['passed']; full=s['cohorts']['all_eight']; seven=s['cohorts']['without_wine_quality']; e=full['effects']
lines=['# Regression target-support experiment', '',
'**Completed: 96 new 100-step fits across all eight eligible regression tasks, three paired seeds and four arms.** Results use the fixed protocol and independently recomputed predictions and losses. The experiment tests target-range truncation in a first shard; it does not evaluate general regression quality on all thirteen tasks or repaired multi-leaf composition.', '',
'## Main findings', '',
'All R² differences below are in raw R² units. Confidence intervals resample datasets after averaging their three paired seed effects; they do not treat 24 seeds as 24 independent tasks.', '',
'| Contrast | Mean difference [95% interval] | Positive task effects |',
'|---|---:|---:|']
for name,tag in [('5% shared-initializer final − original final','support05'),('1% shared-initializer final − original final','support01'),('Original final − own encoded baseline','original_optimization'),('5% shared final − own encoded baseline','enrich05_optimization'),('Stronger final − own encoded baseline','strong_optimization'),('Stronger encoded − shared encoded','strong_initial_advantage'),('Stronger final − shared final','strong_final_difference')]:
 r=e['r2'][tag]; lines.append(f"| {name} | {effect(r)} | {r['positive_tasks']}/8 |")
lines += ['', '## Absolute mean R²', '',
'All arms receive equal dataset weight. The original and shared-initializer arms have identical encoded baselines.', '',
'| Arm | Encoded baseline | Final (100 steps) |', '|---|---:|---:|']
for name,arm in [('Original first shard','original'),('1% support, shared initializer','enrich01_sameinit'),('5% support, shared initializer','enrich05_sameinit'),('5% support, target-coverage initializer','enrich05_quantileinit')]:
 r=full['scores']['r2'][arm]
 lines.append(f"| {name} | {r['0']:+.4f} | {r['100']:+.4f} |")
lines += ['', 'The large support effect starts from a poor original final score. Target-coverage initialization gives the highest aggregate R² before optimization; the fixed optimization schedule does not reliably improve it. Negative R² values are retained, and differences can exceed one because R² has no finite lower bound.', '', '## Primary decisions and secondary metrics']
lines += ['', 'The two primary one-sided task sign tests use Holm correction. They test directional consistency across tasks, a different null from a mean-effect bootstrap interval.', '']
for t in full['primary_sign_tests']:
 lines.append(f"- {t['contrast']}: {t['positive_tasks']}/8 positive task effects; raw p = {t['p_one_sided_sign']:.8f}; Holm-adjusted p = {t['holm_adjusted_p']:.8f}; {'passes' if t['passes_holm_005'] else 'does not pass'} the prespecified 0.05 threshold.")
lines += ['', 'Normalized MAE divides each task’s error by its fixed calibration target scale. Negative differences favor the final/intervened arm:', '']
for name,tag in [('5% shared final − original final','support05'),('Stronger final − its own encoded baseline','strong_optimization')]:
 r=e['calibration_normalized_mae'][tag]; lines.append(f"- {name}: {effect(r)}; lower error on {r['improved_tasks']}/8 tasks.")
lines += ['', 'Clipped-bin NLL is a discrete diagnostic, not a continuous density score. Its corresponding changes are '+effect(e['bin_nll']['support05'])+' and '+effect(e['bin_nll']['strong_optimization'])+' nats.', '',
'## Per-task effects', '', '| Dataset | 5% support ΔR² | Stronger optimization ΔR² |', '|---|---:|---:|']
for name in full['datasets']:
 lines.append(f"| {name} | {e['r2']['support05']['by_task'][name]:+.4f} | {e['r2']['strong_optimization']['by_task'][name]:+.4f} |")
lines += ['', '## Sensitivity and interpretation', '']
for name,tag in [('5% support','support05'),('Stronger optimization','strong_optimization')]:
 r=e['r2'][tag]; x=seven['effects']['r2'][tag]
 lines.append(f"- {name}: median task effect {r['median']:+.4f}; leave-one-task-out mean range [{r['leave_one_task_out_mean_range'][0]:+.4f}, {r['leave_one_task_out_mean_range'][1]:+.4f}]. The prespecified seven-task sensitivity excluding ordinal-valued wine_quality gives {effect(x)}.")
lines += ['', 'These are benchmark-seen tasks under an artificial target-sorted partition. Calibration features and target moments use the reserved calibration set and remain fixed across all arms; the shared target moments already convey some global distribution information. Whole-record swaps jointly change features, scalar targets and local OOF-teacher targets. Stronger initialization is evaluated against its own encoded baseline. Neither an interval nor a task-sign result establishes success on unseen task families or an online source of new support.', '',
'## Correctness and precision', '',
'BF16 exceeded the native distribution-parity tolerance, so this campaign uses FP32. Deterministic math attention and strict deterministic execution resolve the cross-process optimization mismatch found during preflight. The same generalized fitter reproduced all 88 three-step smoke arrays and checked history/loss values exactly before production. Native FP32 forward and public-wrapper parity also passed, and failed/superseded attempts remain archived.', '',
f"The separate CPU audit checked **{a['fits']} fits, {a['prediction_panels']} prediction panels, all {a['training_steps']:,} training updates, {a['numeric_fields_checked']:,} numeric fields, {a['exact_array_checks']:,} exact array comparisons and {a['hash_checks']:,} hashes**. Maximum absolute independently recomputed CE/KL/total-loss discrepancy was {a['maximum_absolute_loss_discrepancy']:.3g}. All 96 saved-token prediction replays had exactly zero error. Frozen checkpoint state and fixed scalar labels remained unchanged. The audit recomputes saved outputs; it does not independently repeat all GPU training.", '',
f"The separate statistical audit reproduced {stat['checked_numeric_aggregates']:,} summary values, with maximum absolute discrepancy {stat['max_absolute_discrepancy']:.3g}.", '',
'## Files', '',
'- [Fixed primary protocol](PRIMARY_PROTOCOL.md)',
'- [Preflight report and resolved numerical issues](PREFLIGHT_REPORT.md)',
'- [Dataset feasibility and all five exclusions](DATASET_FEASIBILITY.md)',
'- [Per-task performance figure](regression_support_effects.png)',
'- Raw results and 100-step probability traces: `results/review_revision/regression_support/primary/`.',
'- Independent per-condition audits: `results/review_revision/regression_support/primary_audit/`.',
'- Audited metric tables, all paired effects and exact intervals: `results/review_revision/regression_support/analysis/`.',
'', 'Paper integration and final PDF checks are recorded in [PAPER_UPDATE.md](PAPER_UPDATE.md).']
(HERE/'EXPERIMENT_REPORT.md').write_text('\n'.join(lines)+'\n')
print('Wrote completed regression experiment report.')
