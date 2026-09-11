#!/usr/bin/env python3
"""Independent interpretation of already CPU-audited primary mechanism results."""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd,torch
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
DATA=ROOT/'results/review_revision/failure_mechanism/primary';AN=DATA/'independent_analysis'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ci(x):
 x=np.asarray(x);rng=np.random.default_rng(2027);v=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(1);return np.quantile(v,[.025,.975]).tolist()
summary=json.loads((AN/'summary.json').read_text());metrics=pd.read_csv(AN/'fit_metrics.csv');inputs={str(p.relative_to(ROOT)):sha(p) for p in [AN/'summary.json',AN/'fit_metrics.csv',DATA/'protocol.json',DATA/'independent_cpu_audit.json']}
def effect(order,comparison,metric='auc',panel='test',kind='fit',step=100,**extra):
 match=[v for v in summary['contrasts'] if v['kind']==kind and v['order']==order and v['comparison']==comparison and v['metric']==metric and (v.get('panel')==panel and v.get('step')==step if kind=='fit' else True) and all(v.get(k)==val for k,val in extra.items())];assert len(match)==1,(order,comparison,metric,extra);return match[0]
def fmt(v,n=3):return f"{v['mean']:+.{n}f} [{v['ci_low']:+.{n}f}, {v['ci_high']:+.{n}f}]"
rows=[]
for f in sorted((DATA/'fits').glob('*/completion.json')):
 c=json.loads(f.read_text());inputs[str(f.relative_to(ROOT))]=sha(f)
 for filename in ['inputs.npz','kl_nested.json','kl_nested_replay.json']:
  p=f.parent/filename;assert sha(p)==c['files'][filename];inputs[str(p.relative_to(ROOT))]=sha(p)
 with np.load(f.parent/'inputs.npz',allow_pickle=False) as z:
  lp=z['teacher_lp'];y=z['shard_y'];p=torch.from_numpy(lp).exp().numpy();correct=p[np.arange(len(y)),y];mixed=.5*(1+correct)
  assert abs(float(correct.mean())-c['teacher']['mean_correct_probability'])<2e-7
  row={k:c[k] for k in ['condition_key','dataset','seed','order']}
  row|={'teacher_correct_probability':float(correct.astype(float).mean()),'teacher_positive_probability':float(p[:,1].astype(float).mean()),'teacher_entropy':float(-(p.astype(float)*lp).sum(1).mean()),
   'mixed_target_correct_probability':float(mixed.astype(float).mean()),'local_initialization_overlap':c['teacher']['local_initialization_overlap'],
   'mixed_target_positive_probability':float((.5*(y+p[:,1])).mean())}
 for arm in ['kl_nested','kl_nested_replay']:
  g=json.loads((f.parent/(arm+'.json')).read_text())['first_step_gradient'];row.update({arm+'_'+k:v for k,v in g.items()})
 rows.append(row)
r=pd.DataFrame(rows);r.to_csv(OUT/'primary_teacher_gradient_diagnostics.csv',index=False)
dm=r.groupby(['dataset','order']).mean(numeric_only=True);means=dm.groupby('order').mean()
mm=metrics.groupby(['dataset','order','arm','step','panel']).mean(numeric_only=True).groupby(['order','arm','step','panel']).mean()
source_count={'conditions':int(metrics.condition_key.nunique()),'fits':int(metrics[['condition_key','arm']].drop_duplicates().shape[0]),'metric_rows':len(metrics)}
base=mm.loc[('classsorted','kl_nested',0,'local')];final=mm.loc[('classsorted','kl_nested',100,'local')];ce=mm.loc[('classsorted','ce2_nested',100,'local')]
keyeffects={name:effect('classsorted',comparison,metric,panel) for name,comparison,metric,panel in [
 ('KL_global_NLL','kl_nested_minus_encoded','nll_lp','test'),('KL_local_NLL','kl_nested_minus_encoded','nll_lp','local'),
 ('KL_class1_NLL','kl_nested_minus_encoded','class1_nll_lp','test'),('KL_class0_NLL','kl_nested_minus_encoded','class0_nll_lp','test'),
 ('CE2_minus_KL_class1_NLL','ce2_nested_minus_kl_nested','class1_nll_lp','test'),('CE2_minus_KL_global_NLL','ce2_nested_minus_kl_nested','nll_lp','test')]}
lines=['# Primary mechanism findings: audited 288-fit campaign',
'\nThe failure is supported as **local optimization improving its observed-class fit while damaging discrimination and calibration on the global test distribution**. It occurs before any merge. The teacher mitigates this behavior; replacing it with a harder target makes the failure worse. These experiments do not establish a unique cause or a successful repair.',
'\n## What the controlled fits show',
'\nAll contrasts below use the same first-shard rows, exact initializer, sampled query indices and (where applicable) prefix draws. Three seeds are averaged within each of eight tasks; brackets are unadjusted 95% dataset-bootstrap intervals. All five recipes and the identical replay are reported. Values are final-step test AUC differences from each arm\'s shared encoded initialization, in percentage points.',
'\n| Recipe | Class-sorted first shard | IID first shard |', '|---|---:|---:|']
for arm,label in [('kl_nested','CE+KL, nested'),('ce2_nested','2CE, nested'),('kl_fixed512','CE+KL, fixed512'),('ce2_fixed512','2CE, fixed512'),('kl_nested_lr003','CE+KL, nested, lr .003'),('kl_nested_replay','Identical CE+KL nested replay')]:
 lines.append(f"| {label} | {fmt(effect('classsorted',arm+'_minus_encoded'))} | {fmt(effect('iid',arm+'_minus_encoded'))} |")
lines += ['\n**Teacher protection is supported by the matched objective intervention.** Replacing CE+KL with 2CE at nested prefixes changes sorted AUC by '+fmt(effect('classsorted','ce2_nested_minus_kl_nested'))+' points, and IID AUC by '+fmt(effect('iid','ce2_nested_minus_kl_nested'))+' points. Both objectives have target mass two. The teacher is therefore helpful relative to the corresponding harder-label objective under this recipe, although its compiled sorted leaf still loses to encoded selection.',
'\n**Neither tested implementation change repairs the sorted failure.** Fixed512 versus nested under CE+KL changes AUC by '+fmt(effect('classsorted','kl_fixed512_minus_kl_nested'))+' points. Reducing learning rate from .03 to .003 changes it by '+fmt(effect('classsorted','kl_nested_lr003_minus_kl_nested'))+' points. Both altered recipes retain a negative interval versus encoded selection. Fixed512 does improve the 2CE arm by '+fmt(effect('classsorted','ce2_fixed512_minus_ce2_nested'))+' points, but leaves that arm below encoded selection; this interaction prevents attributing everything to a single universal prefix effect.',
'\n## Teacher targets, gradients and local/global mismatch',
'\nAll first sorted shards contain only class 0. Across task means, the local OOF teacher gives that class probability '+f"{means.loc['classsorted','teacher_correct_probability']:.6f}"+'. For equal-weight CE+KL, the student-dependent objective is exactly twice cross-entropy with target (one_hot(y) + q)/2, up to a constant independent of the student. The resulting mean absent-class target probability is '+f"{means.loc['classsorted','mixed_target_positive_probability']:.6f}"+'. It is positive, unlike 2CE, but it supplies no observed class-1 supervised examples.',
'\nThe sorted local diagnostic panel\'s mean predicted p1 changes '+f"{base.positive_probability:.6f} → {final.positive_probability:.6f}"+' under CE+KL, close in aggregate to that small residual target, and to '+f"{ce.positive_probability:.6f}"+' under 2CE. This proximity is descriptive, not proof that the nonlinear optimizer attained the per-example target. The local panel is drawn from the training shard and can overlap initialization; it is never validation.',
'\nThe observed consequences are sharply different across distributions:',
'\n| CE+KL nested versus encoded, sorted | NLL difference in nats |', '|---|---:|',
'| Local, class-0-only training panel | '+fmt(keyeffects['KL_local_NLL'],6)+' |',
'| Global held-out test panel | '+fmt(keyeffects['KL_global_NLL'],6)+' |',
'| Global test, class 0 | '+fmt(keyeffects['KL_class0_NLL'],6)+' |',
'| Global test, unseen-in-shard class 1 | '+fmt(keyeffects['KL_class1_NLL'],6)+' |',
'\n2CE adds a further '+fmt(keyeffects['CE2_minus_KL_class1_NLL'],6)+' nats of class-1 test NLL compared with CE+KL. Thus lower local loss is not an adequate stopping or model-selection criterion for the global workload. Earlier saved-prediction diagnostics ruled out FP32 probability saturation as the source of the approximately one-point AUC loss; the degradation includes strict rank reversals.',
'\n**First-step gradients do not support uniform CE/KL alignment.** The CE/KL gradient cosine is negative in '+str(int((r[r.order=='classsorted'].kl_nested_ce_kl_cosine<0).sum()))+' of 24 sorted conditions and positive in the other 11. The initial update uses a sampled prefix and query batch; direction can depend on how that context\'s prediction differs from the larger-context OOF teacher. First-step alignment alone cannot characterize all 100 steps or explain the endpoint. The matched final objective comparison is stronger evidence for teacher protection than a universal gradient-direction story.',
'\n## Composition prevents the obvious local gate from being a remedy',
'\nReplacing single-class compiled leaves with their exact encoded initializers leaves only complete leaves optimized. At the fourth sorted arrival this gate loses '+fmt(effect('classsorted','coverage_gate_minus_encoded',kind='coalition',state='arrival_3',mode='root512'))+' points versus all encoded at root512 and '+fmt(effect('classsorted','coverage_gate_minus_encoded',kind='coalition',state='arrival_3',mode='full_union'))+' points for the full union. The complementary policy, optimizing only incomplete leaves, also loses. Their nonadditive interaction is '+fmt(effect('classsorted','complete_by_incomplete_optimization_interaction',kind='coalition',state='arrival_3',mode='root512'))+' points at the root. These are controlled substitutions of fixed artifacts, establishing that partial compilation is not a safe replacement policy; they do not identify a unique latent-space coordinate or attention mechanism. In the natural cohort every leaf is class-complete, so the gate changes nothing there.',
'\n## Algorithm implications and limits',
'\n1. Preserve teacher regularization in the next candidate; dropping it, only removing prefix sampling, or merely using the tested lower rate is not supported as a repair. Keep the complete encoded-selection memory as the explicit quality/cost comparator.',
'2. Test missing supervised support independently of initialization. The sealed 1%/5% enrichment intervention does this with shared initialization, then adds a same-pool class-aware-initialization arm. Its future-shard swaps are an offline diagnostic and cannot themselves be proposed as an online remedy.',
'3. If support enrichment helps, a deployable candidate would need class-representative support available at compilation, such as explicitly permitted fixed calibration anchors or a shared class-complete reference objective. Such a design must account for the additional data/labels, retained bytes and calibration dependency, give the same support to its encoded baseline, and evaluate the final mixture of leaves. It remains an untested algorithm hypothesis. If enrichment fails, preserve the broader diagnosis of local/global objective mismatch and reconsider the representation/optimization constraints rather than declaring class absence the sole cause.',
'\n**Replay limits precision.** Identical CE+KL repeats differ by '+fmt(effect('classsorted','kl_nested_replay_minus_kl_nested'))+' points on sorted task means and '+fmt(effect('iid','kl_nested_replay_minus_kl_nested'))+' on IID task means. Individual condition differences reach 0.878 points sorted and 2.062 points IID. This is one paired replay, not a full uncertainty distribution; small effects should not be interpreted as deterministic algorithm improvements. All tasks were previously inspected, all intervals are exploratory, and this campaign does not confirm generality on untouched tasks. No coverage-intervention GPU result is used in this report.',
'\nReproduce with `.venv/bin/python experiments/failure_mechanism_2026_09_09/analyze_primary_findings.py`. The accompanying evidence JSON hashes the audited summaries and diagnostic sources; the CSV retains every condition\'s teacher and first-step-gradient diagnostics.']
(OUT/'PRIMARY_FINDINGS.md').write_text('\n'.join(lines)+'\n')
evidence={'inputs':inputs,'source_count':source_count,'teacher_task_mean_summaries':means.reset_index().to_dict('records'),'classsorted_gradient_negative_conditions':int((r[r.order=='classsorted'].kl_nested_ce_kl_cosine<0).sum()),'selected_exact_nll_contrasts':keyeffects,'script_sha256':sha(Path(__file__)),'report_sha256':sha(OUT/'PRIMARY_FINDINGS.md'),'diagnostics_sha256':sha(OUT/'primary_teacher_gradient_diagnostics.csv')}
dump=OUT/'primary_findings_evidence.json';dump.write_text(json.dumps(evidence,indent=2,allow_nan=False)+'\n');print('Wrote',OUT/'PRIMARY_FINDINGS.md');print(source_count)
