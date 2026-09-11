"""Build the mechanism report only after all three independent audits pass."""
from pathlib import Path
import hashlib,json
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=ROOT/'results/review_revision/failure_mechanism'
P=BASE/'primary'; I=BASE/'interactions/primary'; C=BASE/'coverage_intervention/primary'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def match(rows,**where):
    found=[r for r in rows if all(r.get(k)==v for k,v in where.items())]
    assert len(found)==1,(where,len(found))
    return found[0]
def ci(r,d=2):return f"{r['mean']:+.{d}f} [{r['ci_low']:+.{d}f}, {r['ci_high']:+.{d}f}]"
def main():
    audits={name:read(run/'independent_cpu_audit.json') for name,run in [('primary',P),('interactions',I),('coverage',C)]}
    assert all(a['passed'] for a in audits.values())
    assert audits['primary']['fits_checked']==288 and audits['coverage']['fits']==96
    p=read(P/'independent_analysis/summary.json')['contrasts'];i=read(I/'independent_analysis/summary.json')['contrasts'];c=read(C/'independent_analysis/summary.json')['contrasts']
    def fit(arm,order='classsorted',metric='margin_auc',panel='test'):
        return match(p,kind='fit',order=order,panel=panel,step=100,comparison=arm+'_minus_encoded',metric=metric)
    def cov(comp,metric='margin_auc',step=100):return match(c,panel='test',step=step,comparison=comp,metric=metric)
    arms=[('kl_nested','CE + teacher, nested prefixes'),('ce2_nested','2CE, nested prefixes'),('kl_fixed512','CE + teacher, fixed512'),('ce2_fixed512','2CE, fixed512'),('kl_nested_lr003','CE + teacher, learning rate .003'),('kl_nested_replay','Identical CE + teacher replay')]
    rows=['| Recipe | Sorted AUC change | Sorted stable-ranking AUC change | IID stable-ranking AUC change |','|---|---:|---:|---:|']
    for a,label in arms:rows.append(f'| {label} | {ci(fit(a,metric="auc"))} | {ci(fit(a))} | {ci(fit(a,order="iid"))} |')
    recipe_table='\n'.join(rows)
    crow=[]
    cm=pd.read_csv(C/'independent_analysis/metrics.csv');cm=cm[cm.panel=='test']
    coverage_arms=[('original','Original single-class shard'),('enrich01_sameinit','1% enrichment, same initializer'),('enrich05_sameinit','5% enrichment, same initializer'),('enrich05_newinit','5% enrichment, new initializer')]
    for a,label in coverage_arms:
        d=cm[cm.arm==a].groupby(['dataset','step']).margin_auc.mean().groupby('step').mean()*100
        r=cov(a+'_optimization_gain')
        crow.append(f"| {label} | {d[0]:.2f} | {d[100]:.2f} | {ci(r)} | {r['wins']}/8 |")
    coverage_table='\n'.join(['| Arm | Initial AUC (%) | Final AUC (%) | Optimization gain (points) | Tasks improved |','|---|---:|---:|---:|---:|']+crow)
    interaction_rows=['| Leaf type and context | Root effect (points) | Union effect (points) |','|---|---:|---:|']
    for g,label in [('complete','Mixed-class leaf'),('incomplete','Single-class leaf')]:
        for bg,bglabel in [('standalone','served alone'),('encoded_background','other leaves encoded'),('compiled_background','other leaves optimized')]:
            effect=f'compiled_minus_encoded_{g}_leaves_mean' if bg=='standalone' else f'{bg}_{g}_leaves_mean'
            vals=[ci(match(i,order='classsorted',mode='standalone' if bg=='standalone' else mode,metric='margin_auc',effect=effect)) for mode in ['root512','full_union']]
            interaction_rows.append(f'| {label}, {bglabel} | {vals[0]} | {vals[1]} |')
    interaction_table='\n'.join(interaction_rows)
    old_manifest=read(ROOT/'paper/review_after_encoded_selection_2026_09_09/review_manifest.json')
    unchanged={name:sha(ROOT/name)==digest for name,digest in old_manifest['reviewed_sources'].items()};assert all(unchanged.values())
    nll=fit('kl_nested',metric='nll_lp');absent=fit('kl_nested',metric='class1_nll_lp');local=fit('kl_nested',metric='nll_lp',panel='local')
    teacher=match(p,kind='fit',order='classsorted',panel='test',step=100,comparison='ce2_nested_minus_kl_nested',metric='margin_auc')
    coverage_effects='\n'.join(f'- {label}: **{ci(cov(comp,step=step))}** points.' for comp,label,step in [('enrich01_sameinit_minus_original_final','1% enrichment versus fresh original',100),('enrich05_sameinit_minus_original_final','5% enrichment versus fresh original',100),('enrich05_newinit_minus_sameinit_baseline','5% new versus same initializer, before optimization',0),('enrich05_newinit_minus_sameinit_final','5% new versus same initializer, after optimization',100),('enrich05_newinit_minus_sameinit_optimization_gain','5% new versus same initializer, difference in optimization gain',100)])
    support_gain=cov('enrich05_sameinit_optimization_gain')
    support_delta=cov('enrich05_sameinit_minus_original_final')
    support_nll=cov('enrich05_sameinit_optimization_gain',metric='nll_lp')
    support_absent=cov('enrich05_sameinit_optimization_gain',metric='class1_nll_lp')
    report=f'''# Failure mechanism investigation — 9 September 2026

**We reversed the average first-leaf failure in a controlled offline experiment.** Adding 5% missing-class training examples, while preserving every initial token and slot label, changes optimization from a 0.93-point AUC loss to **{ci(support_gain)} points of improvement**, with gains on seven of eight datasets. This is evidence for a repair of the first-leaf failure; it does not yet establish a deployable repair of combined memory.

The investigation identifies harmful behavior at two stages: optimizing against a narrow local training distribution can harm global discrimination before any merge; and the benefit of an optimized leaf changes when its context contains other optimized leaves. Controlled support enrichment tests a repair of the first failure. The evidence does not establish a general deployment fix or a unique internal attention mechanism.

We completed **384 fresh 100-step fits** (288 objective/prefix/rate controls and 96 support interventions), a four-policy arrival/removal experiment, and **all 16 encoded/optimized leaf combinations** across 48 conditions. All three independent audits passed. The existing manuscript and historical experimental results were preserved.

## Design and scope

The original eight binary-classification datasets, three seeds and frozen TabDPT checkpoint are held fixed. In all 24 class-sorted conditions, the first shard is class 0 only; each four-shard partition contains three single-class leaves and one mixed-class leaf. Every IID leaf contains both classes. The 512-slot initializer, fixed slot labels, encoder, query draws and test set are paired across the primary controls. The CE-only control uses 2CE so that total target weight matches CE + KL. Fixed512 still consumes the prefix RNG draw, preserving query pairing. The teacher is a fixed two-half local teacher; no test outcomes select arms or checkpoints.

All intervals below are unadjusted 95% bootstrap intervals over eight dataset means, with three seeds averaged inside each dataset. These are exploratory experiments on previously inspected tasks. The many fits, leaves, masks and test examples do not increase the number of independent datasets. Stable-ranking AUC ranks float64 log-odds directly; paper AUC uses the original probability-based metric. Full checkpoint and task-level results are retained in the audited CSVs.

## 1. Local optimization solves the wrong prediction problem

{recipe_table}

On sorted first leaves, default CE + teacher changes local in-sample NLL by **{ci(local,5)} nats**, but global held-out NLL by **{ci(nll,5)}**, including **{ci(absent,5)}** for the class absent from the shard. Thus local loss improvement is an inadequate selection criterion for the global workload. Failure already occurs with one leaf, before any merge or root downsampling.

The teacher supplies some protection. Replacing CE + teacher with 2CE changes sorted stable-ranking AUC by **{ci(teacher)} points**. For a pure class-0 shard, the student-dependent objective is exactly twice cross-entropy with target `(one_hot(y) + teacher_probability) / 2`, up to a constant. The local teacher assigns mean class-0 probability 0.992327; the mixed target leaves mean class-1 probability only 0.003837. The local student's mean class-1 probability moves from 0.007826 to 0.003749 under CE + teacher, versus 0.000014 under 2CE. This aggregate proximity is descriptive, not a proof that every target was attained. First-step CE/KL gradients point against each other in 13/24 sorted conditions and align in the other 11; there is no universal gradient-alignment explanation.

Neither fixed512 nor the tested tenfold learning-rate reduction rescues sorted performance. Prefixing does matter: fixed512 improves the CE-only arm, but its final performance remains below initialization. This does not rule out other schedules or regularizers.

Saved predictions rule out a scoring artifact for the default loss: original first-leaf AUC drops 0.9835 points with both probability and stable log-odds scoring, and strict rank reversals account for 0.9806 points. Extreme CE-only predictions do introduce some probability saturation, which is why both metrics appear above; its ranking damage persists with stable scoring. Token displacement does not support simple geometric collapse: centered token spread increases and incomplete leaves move less than complete leaves. It does not rule out changes in a specific task-relevant subspace.

![Optimization trajectories](figures/first_leaf_trajectories.png)

The checkpoints are iterates of the same 100-step schedule, not independently trained shorter schedules. Shading shows the default recipe's interval; all intervals are in the trajectory CSV. No checkpoint is selected from test performance.

## 2. A locally plausible gate fails because leaf effects depend on context

The proposed gate keeps single-class leaves encoded and optimizes only mixed-class leaves. At the fourth sorted arrival it loses **4.29 points** versus all encoded at the root and **5.36 points** for the full union. All optimized loses 1.55 and 2.13 points, respectively. Simply substituting individually safer leaves can therefore make the combined predictor worse.

The exhaustive intervention keeps every label, root slot identity and initialization pair fixed, and tests every encoded/optimized mask. Its effect of toggling one leaf, measured with stable-ranking AUC, is:

{interaction_table}

Standalone values are the same 512-slot experiment repeated in both columns. A complete leaf is precisely the one mixed-class leaf per sorted condition; incomplete-leaf effects average the three single-class leaves within condition before seed/task averaging. These are conditional substitutions, not additive allocations of blame.

The dependence is visible before computing AUC. For per-query log-odds `z`, the two-block interaction `z(all optimized) - z(only mixed optimized) - z(only single-class optimized) + z(all encoded)` has mean condition RMS 1.549 at the root and 2.317 in the union; its standard deviation across test queries within a condition averages 0.803/1.026, so it is not just a constant confidence offset. This rejects additive prediction effects, while leaving the specific network pathway unidentified. The full-union failure also shows that root downsampling is not required for the loss.

![Conditional leaf effects](figures/conditional_leaf_effects.png)

All masks are diagnostic measurements. No best test mask was selected or presented as a validated policy. All 96 natural-cohort leaves contain every class, so a missing-class gate would leave that cohort unchanged.

## 3. Controlled support enrichment

For each of the 24 sorted conditions, swap approximately 1% or 5% of first-shard class-0 training records with class-1 records from the remaining training shards. The swap excludes the original first-shard initialization members and calibration/test records, preserves every shard size and the full training-pool multiset, and uses nested predetermined row sets. The first three arms retain the exact original 512 tokens and class-0 slot labels. The fourth uses the same 5% training pool and teacher but reselects a class-aware initializer (486 class-0 and 26 class-1 labels). Each arm is evaluated against its own unoptimized baseline. The table uses stable-ranking AUC.

{coverage_table}

{coverage_effects}

With the same initializer, 5% enrichment improves global test NLL by **{ci(support_nll,3)} nats** and absent-class NLL by **{ci(support_absent,3)}**, both relative to its encoded baseline. Its AUC gain is positive in {support_gain['positive_conditions']}/24 seed conditions and seven of eight task means. E-CommereShippingData remains below its own encoded baseline (−1.46 AUC points at 5%); enrichment is not a uniform cure. The unchanged fresh-original arm reproduces the historical loss within observed replay variability: its mean difference from historical compiled AUC is +0.055 [−0.112, +0.229] points.

These gains occur while all 512 slot labels remain class 0. Missing class-1 slot labels alone are therefore insufficient to explain the original loss. Restoring query/teacher support can reverse the average failure without changing the encoded initializer. The enriched teacher is still weak on positive queries (mean positive-class probability 0.111 at 1% and 0.270 at 5%); the CE + teacher mixed targets are 0.556/0.635 on those queries. This is consistent with useful pressure from observed positive labels, but an enrichment-specific CE/teacher ablation would be required to separate their contributions.

The same-initializer contrasts change training/teacher support while holding the encoded baseline exactly fixed. They jointly change label and feature support and the local teacher; they do not isolate a label-only effect or teacher support from supervised query support. The new-initializer contrast changes both selected tokens and fixed context labels. Its baseline improvement must not be credited to compilation. With this ordinary class-aware initializer, the honest optimization gain is **+1.95 [0.51, 4.17] AUC points**, rather than the larger recovery measured with the preserved single-class initializer. That gain occurs in 16/24 conditions and seven of eight task means; Amazon contributes a 9.11-point task gain, while the other task gains range from −0.72 to +1.68. Its test NLL change is +0.00456 [−0.03333, +0.05102] nats, so no calibration improvement is established for that arm. The full task table and manuscript wording are in [PAPER_FINDINGS.md](PAPER_FINDINGS.md).

![Support intervention](figures/support_intervention.png)

This is an **offline counterfactual partition experiment**, using later training shards to diagnose the first-shard failure. It is not a valid online arrival policy and does not evaluate the modified four-leaf mixture. It therefore cannot establish that support enrichment repairs composition, natural-group losses, or unseen tasks. Local training panels differ across enrichment arms, so across-arm local NLL is descriptive; fixed held-out test comparisons and within-arm optimization gains are the relevant comparisons.

## Practical outcome

Preserve the teacher term: dropping it is counterproductive in these controls. Neither the tested prefix/rate changes nor per-leaf class-coverage gating is a supported fix. The encoded-selection memory remains the measured fallback for these shifted workloads. A reversible whole-memory fallback would require retaining original encoded tokens as well as optimized ones; their storage cannot be treated as free. Keeping all leaves encoded from the start avoids that additional bank. These fallback observations are consequences of already measured artifacts, not prospective policy validation.

A candidate algorithmic repair would use class-representative support already available at compilation and evaluate the leaf in a fixed representative context. A bank from an explicitly permitted nondeletable calibration split could avoid dependence on future or removable shards. This changes the information and storage regime and requires a matched encoded-plus-anchor baseline, explicit retention accounting, tests of the combined root and union, and untouched tasks. Its success has **not** been inferred from the offline intervention. See [REMEDY_DESIGN.md](REMEDY_DESIGN.md) for the concrete constraints and proposed objective experiment.

## Verification and reproduction

The primary audit checks 4,032 fit panels plus 768 coalition panels, 64,176 metric fields, maximum error 2.22e-16. The exhaustive interaction audit checks 1,920 panels, 26,880 primitive and 26,784 derived fields, maximum error below 2e-15. The support audit checks {audits['coverage']['prediction_cells']} panels and {audits['coverage']['metric_fields_checked']:,} metric fields ({audits['coverage']['metric_scalars_checked']:,} numeric values). All final saved-token round trips reported zero log-probability error, labels stayed fixed, and model parameters stayed frozen. The audits independently recompute metrics and identities from saved numeric arrays; they are not independent full GPU training reruns.

Identical BF16 primary training repeats differ by a mean −0.071 AUC points on sorted tasks, with an individual-condition maximum 0.878 points (IID maximum 2.062). This one repeat quantifies observed variability, not its full distribution. Teacher, sampled queries and prefix identities match exactly. FP32 short optimizer checks nearly eliminate this replay drift. The headline default harm survives the repeated training arm; small recipe differences should not be treated as deterministic improvements.

CPU verification, from the workspace root:

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/failure_mechanism_2026_09_09/audit_mechanism.py results/review_revision/failure_mechanism/primary
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/failure_mechanism_2026_09_09/audit_interactions.py results/review_revision/failure_mechanism/interactions/primary
CUDA_VISIBLE_DEVICES='' .venv/bin/python paper/failure_mechanism_2026_09_09/audit_coverage.py
```

The sealed [primary protocol](PROTOCOL.md), [interaction protocol](INTERACTION_PROTOCOL.md), and [support protocol](coverage_intervention_protocol.md) define the full GPU runs. See the [support chronology clarification](coverage_intervention_prelaunch_note.md); that study was designed after observing the failed gate, before its own GPU results. Source snapshots, checkpoint hashes, schedules, labels, all predictions and completion certificates are under `results/review_revision/failure_mechanism/`. Historical artifact loading used SHA-bound allowlisted conversion to numeric fixtures. The [evidence manifest](evidence_manifest.json) binds final outputs and confirms unchanged `paper/main.tex` and `paper/main.pdf`.
'''
    (HERE/'REPORT.md').write_text(report)
    sources=[P/'independent_cpu_audit.json',P/'independent_analysis/summary.json',P/'fits_completion.json',P/'protocol.json',I/'independent_cpu_audit.json',I/'independent_analysis/summary.json',I/'completion.json',I/'protocol.json',C/'independent_cpu_audit.json',C/'independent_analysis/summary.json',C/'completion.json',C.parent/'protocol.json',BASE/'prepared/completion.json']
    outputs=[HERE/'REPORT.md',HERE/'build_report.py',HERE/'PRIMARY_FINDINGS.md',HERE/'REMEDY_DESIGN.md',HERE/'PROTOCOL.md',HERE/'INTERACTION_PROTOCOL.md',HERE/'coverage_intervention_protocol.md',HERE/'coverage_intervention_prelaunch_note.md',HERE/'PAPER_FINDINGS.md',HERE/'paper_findings_evidence.json',HERE/'WORKLOG.md',HERE/'render_paper_findings.py',HERE/'render_figures.py',HERE/'render_interactions.py',HERE/'render_coverage.py']+sorted((HERE/'figures').glob('*'))
    manifest={'all_three_independent_audits_passed':True,'fresh_full_fits':384,'exhaustive_interaction_prediction_cells':1920,'historical_manuscript_unchanged':unchanged,'historical_manuscript_sha256':old_manifest['reviewed_sources'],'evidence':{str(f.relative_to(ROOT)):sha(f) for f in sources},'outputs':{str(f.relative_to(ROOT)):sha(f) for f in outputs if f.is_file()},'interpretation':'Exploratory support and context mechanisms; no unseen-task validation or deployable anchor-policy result.'}
    (HERE/'evidence_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Built',HERE/'REPORT.md')
if __name__=='__main__':main()
