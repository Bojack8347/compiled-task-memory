#!/usr/bin/env python3
"""Independent reconstruction of task effects, bootstrap intervals and sign tests."""
import hashlib,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; BASE=ROOT/'results/review_revision/regression_support'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
summary=read(BASE/'analysis/summary.json'); audit=read(BASE/'primary_audit/completion.json')
assert summary['primary_audit_completion_sha256']==sha(BASE/'primary_audit/completion.json')
lookup={}
for key,digest in audit['condition_audit_sha256'].items():
 p=BASE/'primary_audit'/(key+'.json'); assert sha(p)==digest
 for row in read(p)['metric_rows']:
  if row['panel']=='test':lookup[(row['dataset'],row['seed'],row['arm'],row['step'])]=row
contrasts={'original_optimization':('original',100,'original',0),
 'enrich01_optimization':('enrich01_sameinit',100,'enrich01_sameinit',0),
 'enrich05_optimization':('enrich05_sameinit',100,'enrich05_sameinit',0),
 'strong_optimization':('enrich05_quantileinit',100,'enrich05_quantileinit',0),
 'support01':('enrich01_sameinit',100,'original',100),'support05':('enrich05_sameinit',100,'original',100),
 'strong_initial_advantage':('enrich05_quantileinit',0,'enrich05_sameinit',0),
 'strong_final_difference':('enrich05_quantileinit',100,'enrich05_sameinit',100)}
checks=0; max_error=0.
def close(a,b):
 global checks,max_error
 error=float(np.max(np.abs(np.asarray(a)-np.asarray(b))))
 assert error<2e-11,(a,b,error)
 max_error=max(max_error,error); checks+=1
for cohort,block in summary['cohorts'].items():
 names=block['datasets']; assert names==sorted(names) and len(names)==block['n_tasks']
 assert len(names)==(8 if cohort=='all_eight' else 7)
 if cohort=='without_wine_quality':assert set(names)==set(summary['cohorts']['all_eight']['datasets'])-{'wine_quality'}
 for metric,all_effects in block['effects'].items():
  for name,(a,t,b,u) in contrasts.items():
   values=[]; seed_values=[]
   for dataset in names:
    paired=[lookup[(dataset,s,a,t)][metric]-lookup[(dataset,s,b,u)][metric] for s in (41,42,43)]
    seed_values.extend(paired); values.append(sum(paired)/3)
   v=np.asarray(values); record=all_effects[name]
   close(v.mean(),record['mean']); close(np.median(v),record['median'])
   indexes=np.random.default_rng(2027).integers(0,len(v),(10000,len(v)))
   draws=np.take(v,indexes).sum(axis=1)/len(v)
   close(np.quantile(draws,[.025,.975]),record['ci95'])
   loo=[np.delete(v,i).mean() for i in range(len(v))]
   close([min(loo),max(loo)],record['leave_one_task_out_mean_range'])
   for dataset,value in zip(names,values):close(value,record['by_task'][dataset])
   assert record['positive_tasks']==int((v>0).sum()) and record['negative_tasks']==int((v<0).sum()) and record['zero_tasks']==int((v==0).sum())
   sign=1 if metric=='r2' else -1
   assert record['improved_tasks']==int((sign*v>0).sum())
   assert record['improved_seed_conditions']==int((sign*np.asarray(seed_values)>0).sum())
   assert record['seed_conditions']==len(names)*3
 tests=block['primary_sign_tests']; pvalues=[]
 for test in tests:
  r=block['effects']['r2'][test['contrast']]; w=r['positive_tasks']; n=w+r['negative_tasks']
  p=sum(math.comb(n,i) for i in range(w,n+1))/2**n if n else 1.
  close(p,test['p_one_sided_sign']); pvalues.append(p)
 ordered=sorted(range(2),key=lambda j:pvalues[j]); adjusted=[0.,0.]; previous=0.
 for rank,j in enumerate(ordered):previous=max(previous,min(1.,pvalues[j]*(2-rank)));adjusted[j]=previous
 for j,test in enumerate(tests):
  close(adjusted[j],test['holm_adjusted_p']); assert test['passes_holm_005']==(adjusted[j]<=.05)
 for metric,arms in block['scores'].items():
  for arm,steps in arms.items():
   for step,value in steps.items():close(sum(sum(lookup[(d,s,arm,int(step))][metric] for s in (41,42,43))/3 for d in names)/len(names),value)
result={'passed':True,'checked_numeric_aggregates':checks,'max_absolute_discrepancy':max_error,
        'summary_sha256':sha(BASE/'analysis/summary.json'),'verifier_sha256':sha(__file__),
        'unit':'Three paired seeds averaged within each task; eight tasks primary and seven sensitivity.'}
(BASE/'analysis/independent_statistics_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
