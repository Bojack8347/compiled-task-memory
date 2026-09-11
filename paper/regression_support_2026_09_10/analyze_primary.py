#!/usr/bin/env python3
"""Declared task-level analysis, using independently recomputed metrics only."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BASE = ROOT / 'results/review_revision/regression_support'
OUT = BASE / 'analysis'
ARMS = ['original','enrich01_sameinit','enrich05_sameinit','enrich05_quantileinit']
METRICS = ['r2','calibration_normalized_mae','bin_nll']
CONTRASTS = {
    'original_optimization': ('original',100,'original',0),
    'enrich01_optimization': ('enrich01_sameinit',100,'enrich01_sameinit',0),
    'enrich05_optimization': ('enrich05_sameinit',100,'enrich05_sameinit',0),
    'strong_optimization': ('enrich05_quantileinit',100,'enrich05_quantileinit',0),
    'support01': ('enrich01_sameinit',100,'original',100),
    'support05': ('enrich05_sameinit',100,'original',100),
    'strong_initial_advantage': ('enrich05_quantileinit',0,'enrich05_sameinit',0),
    'strong_final_difference': ('enrich05_quantileinit',100,'enrich05_sameinit',100),
}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p, x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

def summarize(task_effects, seed_effects, higher_better):
    values=task_effects.to_numpy(dtype=np.float64); n=len(values)
    assert n in (7,8) and np.isfinite(values).all()
    rng=np.random.default_rng(2027); boot=values[rng.integers(0,n,size=(10000,n))].mean(axis=1)
    lo,hi=np.percentile(boot,[2.5,97.5]); loo=(values.sum()-values)/(n-1)
    sv=seed_effects.to_numpy(dtype=np.float64); direction=1 if higher_better else -1
    return {'mean':float(values.mean()),'ci95':[float(lo),float(hi)],'median':float(np.median(values)),
            'positive_tasks':int(np.sum(values>0)),'zero_tasks':int(np.sum(values==0)),'negative_tasks':int(np.sum(values<0)),
            'improved_tasks':int(np.sum(direction*values>0)),'improved_seed_conditions':int(np.sum(direction*sv>0)),
            'seed_conditions':len(sv),'leave_one_task_out_mean_range':[float(loo.min()),float(loo.max())],
            'by_task':{str(k):float(v) for k,v in task_effects.items()}}

def main():
    complete=read(BASE/'primary_audit/completion.json'); assert complete['passed'] and complete['fits']==96
    rows=[]
    for key,digest in complete['condition_audit_sha256'].items():
        path=BASE/'primary_audit'/(key+'.json'); assert sha(path)==digest
        rows.extend(read(path)['metric_rows'])
    data=pd.DataFrame(rows); assert len(data)==576 and not data.duplicated(['dataset','seed','arm','step','panel']).any()
    names=sorted(data['dataset'].unique()); assert len(names)==8
    assert set(data['seed'])=={41,42,43} and set(data['arm'])==set(ARMS) and set(data['step'])=={0,25,100}
    test=data[data['panel']=='test'].copy(); effect_rows=[]
    for (name,seed),part in test.groupby(['dataset','seed'],sort=True):
        ix=part.set_index(['arm','step']); assert len(ix)==12
        row={'dataset':name,'seed':int(seed)}
        for metric in METRICS:
            for tag,(a,t,b,u) in CONTRASTS.items(): row[metric+'__'+tag]=float(ix.loc[(a,t),metric]-ix.loc[(b,u),metric])
        effect_rows.append(row)
    seed_effect=pd.DataFrame(effect_rows).set_index(['dataset','seed']).sort_index()
    task_effect=seed_effect.groupby('dataset',sort=True).mean(); assert len(task_effect)==8 and len(seed_effect)==24
    score_means=test.groupby(['dataset','arm','step'],sort=True)[METRICS+['mae','rmse']].mean().reset_index()
    result={'scope':'Fixed target-range support study on eight benchmark-seen regression tasks; classification results are not pooled.',
            'primary_audit_completion_sha256':sha(BASE/'primary_audit/completion.json'),'analysis_source_sha256':sha(__file__),
            'bootstrap':{'draws':10000,'seed':2027,'unit':'dataset after averaging three paired seeds','interval':'unadjusted percentile 95%'},
            'cohorts':{}}
    for cohort,selected in [('all_eight',names),('without_wine_quality',[n for n in names if n!='wine_quality'])]:
        ts=task_effect.loc[selected]; ss=seed_effect.loc[selected]
        effects={metric:{tag:summarize(ts[metric+'__'+tag],ss[metric+'__'+tag],metric=='r2') for tag in CONTRASTS} for metric in METRICS}
        tests=[]
        for tag in ['support05','strong_optimization']:
            x=ts['r2__'+tag].to_numpy(); wins=int(np.sum(x>0)); losses=int(np.sum(x<0)); n=wins+losses
            p=float(binomtest(wins,n,.5,alternative='greater').pvalue) if n else 1.
            tests.append({'contrast':tag,'positive_tasks':wins,'negative_tasks':losses,'zero_tasks':len(x)-n,'p_one_sided_sign':p})
        previous=0.
        for rank,j in enumerate(sorted(range(2),key=lambda j:tests[j]['p_one_sided_sign'])):
            previous=max(previous,min(1.,(2-rank)*tests[j]['p_one_sided_sign']))
            tests[j]['holm_adjusted_p']=previous; tests[j]['passes_holm_005']=previous<=.05
        scores={}
        for metric in METRICS[:2]:
            scores[metric]={arm:{str(step):float(test[(test.dataset.isin(selected))&(test.arm==arm)&(test.step==step)].groupby('dataset')[metric].mean().mean()) for step in [0,25,100]} for arm in ARMS}
        result['cohorts'][cohort]={'datasets':selected,'n_tasks':len(selected),'effects':effects,'primary_sign_tests':tests,'scores':scores}
    OUT.mkdir(exist_ok=True)
    data.to_csv(OUT/'metrics.csv',index=False); seed_effect.to_csv(OUT/'effects_by_seed.csv'); task_effect.to_csv(OUT/'effects_by_task.csv'); score_means.to_csv(OUT/'scores_by_task.csv',index=False)
    write(OUT/'summary.json',result)
    print(json.dumps({'tasks':names,'primary_r2':{k:result['cohorts']['all_eight']['effects']['r2'][k] for k in ['support05','strong_optimization']},'tests':result['cohorts']['all_eight']['primary_sign_tests']},indent=2))

if __name__=='__main__':main()
