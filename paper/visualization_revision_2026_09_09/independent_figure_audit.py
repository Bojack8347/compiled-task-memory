#!/usr/bin/env python3
"""Independent CPU audit of the five visualization revision figures.
Does not import rendering or experimental analysis code or repeat fitting.
"""
from pathlib import Path
import hashlib, itertools, json, math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
CHECKS=[]; HASHES={}; ERRORS=[]; COUNTS={}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text())
def check(value,label):
 if not bool(value): raise AssertionError(label)
 CHECKS.append(label)
def bind(path,want):
 path=ROOT/path
 got=sha(path);check(got==want,'SHA256 '+str(path.relative_to(ROOT)));HASHES[str(path.relative_to(ROOT))]=got
def close(a,b,label,tol=1e-10):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
 check(a.shape==b.shape,label+' shape')
 error=float(np.max(np.abs(a-b))) if a.size else 0
 ERRORS.append(error);check(error<=tol,label)
def bootstrap(values):
 values=np.asarray(values,dtype=float);n=len(values)
 if n in [4,6]: indices=np.array(list(itertools.product(range(n),repeat=n)))
 else: indices=np.random.default_rng(2027).integers(n,size=(10000,n))
 return [float(values.mean()),*np.quantile(values[indices].mean(1),[.025,.975]).tolist()]
def auc(lp,y):
 """Count positive-negative ordered pairs and give tied scores half credit."""
 score=lp[:,1].astype(np.float64)-lp[:,0].astype(np.float64)
 order=np.argsort(score,kind='stable');score=score[order];y=np.asarray(y)[order]
 _,start,n=np.unique(score,return_index=True,return_counts=True)
 positive=np.add.reduceat((y==1).astype(np.int64),start);negative=n-positive
 before=np.cumsum(negative)-negative
 return float(np.sum(positive*(before+.5*negative))/(positive.sum()*negative.sum()))
def fit_pair(p):
 with np.load(p,allow_pickle=False) as a:
  cp=list(a['checkpoints']);lp=a['test_lp'];y=a['test_y']
  return np.array([auc(lp[cp.index(s)],y) for s in [0,100]])
quality=read(HERE/'quality_provenance.json');deploy=read(HERE/'deployment_figure_data.json');support=read(HERE/'support_provenance.json')
for entry in quality['sources']+quality['outputs']: bind(entry['path'],entry['sha256'])
for group in [deploy['source_sha256'],deploy['outputs'],support['inputs_sha256'],support['outputs_sha256']]:
 for path,want in group.items(): bind(path,want)
bind(str((HERE/'render_support.py').relative_to(ROOT)),support['script_sha256'])
for name in ['quality_performance','support_performance','confirmation_task_effects']:
 for ext in ['pdf','png']:
  orig=HERE/'figures'/f'{name}.{ext}';pub=ROOT/'paper/figures'/f'{name}.{ext}'
  check(orig.read_bytes()==pub.read_bytes(),f'Published {name}.{ext} is byte identical to generated asset')
# Modern quality: independently start from the complete raw metric ledger.
x=pd.read_csv(ROOT/'results/review_revision/clean_models_raw.csv',float_precision='round_trip')
check(len(x)==840,'Modern ledger includes all 840 expected cells')
check(not x.duplicated(['dataset','fold','seed','arm']).any(),'Modern cells unique')
check(x.dataset.nunique()==35 and set(x.seed)=={41,42,43},'Modern cohort all 35 datasets and three seeds')
w=x.pivot(index=['dataset','fold','seed'],columns='arm',values='test_auc')
for r in quality['comparisons']:
 values=100*(w[r['model']+'_ce_kl']-w[r['model']+'_'+r['reference']]).groupby(level=['dataset','fold']).mean().groupby(level='dataset').mean().sort_index()
 check(set(values.index)==set(r['per_dataset_delta_points']),'Quality contains every task '+r['model']+' '+r['reference'])
 close(values.to_numpy(),[r['per_dataset_delta_points'][d] for d in values.index],'Quality 35 paired task effects')
 close(bootstrap(values),[r['mean_delta_points'],*r['ci95_points']],'Quality mean and dataset bootstrap')
 lo,hi=quality['x_axis_limits_auc_points']
 check(values.min()>lo and values.max()<hi and lo<r['ci95_points'][0]<r['ci95_points'][1]<hi,'Quality unbroken axis includes all points and intervals')
 check(r['dataset_win_count']==int((values>0).sum()),'Quality win count')
COUNTS['modern_paired_task_effects']=140
# Deployment: recompute from all paired original result cells and timing repeats.
run=ROOT/'results/review_revision/encoded_selection/primary';df=pd.read_csv(run/'results.csv',float_precision='round_trip')
df['mode']=np.where(df.representation=='root','root'+df.k.astype(str),'full_union')
check(len(df)==2880,'Deployment quality ledger complete (2880 cells)')
for r in deploy['endpoint_plot_rows']:
 f=df[(df.cohort==r['cohort'])&(df.order==r['order'])&(df.state_key==r['state'])&(df['mode']==r['mode'])]
 p=f.pivot(index=['dataset','seed'],columns='objective',values='auc')
 check(len(p)==3*r['n_datasets'] and not p.isna().any().any(),'Deployment paired seed grid '+str((r['cohort'],r['order'],r['state'],r['mode'])))
 v=100*(p.compiled_kl-p.encoded_selected).groupby(level='dataset').mean().sort_index()
 check(set(v.index)==set(r['dataset_differences_pp']),'Deployment retains every task')
 close(v.values,[r['dataset_differences_pp'][d] for d in v.index],'Deployment task contrasts from raw cells')
 close(bootstrap(v),[r['mean_pp'],r['ci_low_pp'],r['ci_high_pp']],'Deployment mean and interval')
 check(-4.7<r['ci_low_pp']<=r['mean_pp']<=r['ci_high_pp']<2.1,'Deployment intervals not clipped')
keys={(r['cohort'],r['order'],r['state'],r['mode']) for r in deploy['endpoint_plot_rows']}
expected=set(itertools.product([('original','iid'),('original','classsorted'),('natural','groupediid'),('natural','grouped')],['arrival_3','delete_batch0'],['root512','full_union']))
check(keys=={(*a,b,c) for a,b,c in expected},'All 16 specified deployment optimization endpoints')
timing_path=run/'serving/timing_raw.csv';timing=pd.read_csv(timing_path,float_precision='round_trip')
close(len(timing),7200,'Serving raw timing grid includes 7200 calls')
cost=read(run/'analysis/cost_summary.json');bind(str(timing_path.relative_to(ROOT)),cost['source_timing_sha256'])
for r in deploy['accuracy_latency_rows']:
 cond=(df.cohort==r['cohort'])&(df.order==r['order'])&(df.state_key=='arrival_3')&(df['mode']==r['mode'])&(df.objective==r['objective'])
 f=df[cond]
 mean=f.groupby('dataset').auc.mean().mean()
 t=timing[(timing.cohort==r['cohort'])&(timing.order==r['order'])&(timing.state_key=='arrival_3')&(timing['mode']==r['mode'])&(timing.objective==r['objective'])&(timing.operation=='serving')&(timing.batch_size==1000)]
 check(set(t.groupby(['dataset','seed']).size())=={5},'Exactly five timing calls per condition')
 lat=t.groupby(['dataset','seed']).seconds.median().median()*1000
 close([mean,lat,float(f.total_task_state_bytes.median())/1e6],[r['mean_auc'],r['median_latency_ms'],r['retained_mb']],'Accuracy latency memory independently aggregated')
 ymin,ymax=(.76,.83) if r['cohort']=='original' else (.907,.937)
 check(0<lat<51 and ymin<mean<ymax,'Accuracy latency point inside its panel axes')
 check(abs(r['retained_mb']-(5.26 if r['mode']=='root512' else 4.21))<.005,'Memory annotations round to 5.26 / 4.21 MB')
COUNTS['deployment_endpoints']=16;COUNTS['accuracy_latency_operating_points']=16
# Support: independent AUC calculations directly on all selected raw saved LPs.
newrun=ROOT/'results/review_revision/mechanism_confirmation/primary'
oldrun=ROOT/'results/review_revision/failure_mechanism/coverage_intervention/primary'
raw_new={};n_fit=0
for cohort,folder in [('exploratory_8',oldrun/'fits'),('prospective_6',newrun/'conditions')]:
 rows=support['support_performance'][cohort]
 for r in rows:
  actual={}
  for dataset in r['task_means_pp']:
   values=[]
   for seed in [41,42,43]:
    pair=fit_pair(folder/f'{dataset}--s{seed}--classsorted'/(r['arm']+'.npz'));n_fit+=1
    values.append(100*(pair[1]-pair[0]))
    if cohort=='prospective_6':raw_new[dataset,seed,r['arm']]=pair
   actual[dataset]=np.mean(values)
  check(len(actual)==r['n_datasets'],'Support cohort task count')
  close(list(actual.values()),list(r['task_means_pp'].values()),'Support task effects from raw log probabilities')
  close(bootstrap([actual[d] for d in sorted(actual)]),[r['mean'],r['ci_low'],r['ci_high']],'Support raw-prediction aggregate and interval')
  check(-7<r['ci_low']<=r['mean']<=r['ci_high']<21,'Support plotted means and intervals inside axis')
COUNTS['raw_fit_artifacts_recomputed']=n_fit
h2={};n_context=0
for ds in support['confirmation_task_effects']['hypotheses'][0]['task_means_pp']:
 values=[]
 for seed in [41,42,43]:
  path=newrun/'conditions'/f'{ds}--s{seed}--classsorted'/'contexts.npz'
  with np.load(path,allow_pickle=False) as a:
   complete=np.flatnonzero(a['class_complete']);check(len(complete)==1,'Exactly one mixed leaf in prospective condition');j=int(complete[0]);y=a['test_y'];root=a['coalition_lp'];single=a['standalone_lp']
   value=(auc(root[1<<j,0],y)-auc(root[0,0],y))-(auc(single[j,1],y)-auc(single[j,0],y));values.append(100*value);n_context+=4
 h2[ds]=np.mean(values)
for i,r in enumerate(support['confirmation_task_effects']['hypotheses']):
 if i==0:
  actual={d:np.mean([100*(raw_new[d,s,'enrich05_sameinit'][1]-raw_new[d,s,'original_0'][1]) for s in [41,42,43]]) for d in r['task_means_pp']}
 else: actual=h2
 close([actual[d] for d in r['task_means_pp']],list(r['task_means_pp'].values()),'Prespecified task contrast from raw predictions')
 close(bootstrap([actual[d] for d in sorted(actual)]),[r['mean'],r['ci_low'],r['ci_high']],'Prespecified descriptive interval from raw predictions')
 successes=sum(x>0 if i==0 else x<0 for x in actual.values());n=sum(x!=0 for x in actual.values())
 p=sum(math.comb(n,k) for k in range(successes,n+1))/2**n
 close(p,r['raw_one_sided_p'],'Exact one-sided sign test');check(successes==5 and n==6,'Five expected signs among all six tasks; no ties')
 lo,hi=(-9,36) if i==0 else (-5.1,3.8)
 check(lo<min(*actual.values(),r['ci_low']) and max(*actual.values(),r['ci_high'])<hi,'Every confirmation point and interval included by axes')
 check(not r['passed'],'Neither prospective prediction declared passed')
hyp=support['confirmation_task_effects']['hypotheses'];p=np.array([r['raw_one_sided_p'] for r in hyp]);order=np.argsort(p);adj=np.minimum(1,np.maximum.accumulate(p[order]*np.array([2,1])))
close(adj,[hyp[i]['holm_adjusted_p'] for i in order],'Joint Holm adjustment independently computed')
COUNTS['raw_context_prediction_cells_recomputed']=n_context;COUNTS['confirmation_task_effects']=12
# Scope declarations and caption review were also inspected manually.
check(not deploy['cohorts_pooled'],'Deployment cohorts separated')
check(set(support['support_performance']['exploratory_8'][0]['task_means_pp']).isdisjoint(support['support_performance']['prospective_6'][0]['task_means_pp']),'Exploratory and prospective datasets disjoint')
for name in ['quality_performance_main','deployment_performance_main','support_performance_main','deployment_accuracy_latency_details','confirmation_task_effects_details']:
 path=ROOT/'paper'/(name+'.tex');HASHES[str(path.relative_to(ROOT))]=sha(path)
notes=[
'Visual inspection of all five publication PNGs found readable labels and no clipped points or intervals. Numerical bounds were separately checked.',
'Support figure intentionally compares the three arms common to both cohorts; exploratory 1% arm remains in manuscript tables. No task is omitted within displayed arms.',
'Paired seed means are averaged within datasets. Dataset bootstrap intervals are descriptive and unadjusted; the sign/Holm failures remain explicit.',
'Latency means median across conditions of each condition\'s five-call median; no uncertainty or continuous frontier is claimed.',
'P2 measures conditional root utility including root subsampling; surrounding manuscript and source protocol provide this limit. It does not identify a unique internal attention mechanism.',
'No training or GPU inference was repeated. Existing raw prediction arrays and raw metric/timing ledgers were checked on CPU.'
]
result={'passed':True,'scope':'Five new scientific performance visualizations; independent CPU audit','checks_passed':len(CHECKS),'counts':COUNTS,'maximum_numeric_error':max(ERRORS),'sha256_bindings':HASHES,'checks':CHECKS,'manual_review_notes':notes,'auditor_script_sha256':sha(Path(__file__))}
(HERE/'independent_figure_audit.json').write_text(json.dumps(result,indent=2)+'\n')
(HERE/'FIGURE_AUDIT.md').write_text('# Independent visualization audit\n\n**PASS.** All five figures preserve the sign, scale, statistical unit and cohort boundaries of their source evidence.\n\n'+f'Passed {len(CHECKS)} checks; maximum numerical difference {max(ERRORS):.3g}. Checked 140 modern per-task differences, 16 deployment endpoint contrasts, 16 accuracy/latency operating points, 126 raw fit artifacts and 72 raw context-prediction cells.\n\n'+'\n'.join('- '+s for s in notes)+'\n\nPublished quality/support/confirmation PDFs and PNGs are byte identical to the generated assets. Deployment assets are written directly to the publication directory and match their provenance hashes. All recorded input/output/source bindings match.\n')
print(json.dumps({k:result[k] for k in ['passed','checks_passed','counts','maximum_numeric_error']},indent=2))
