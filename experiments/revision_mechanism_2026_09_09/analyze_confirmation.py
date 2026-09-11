#!/usr/bin/env python3
"""Independent concise analysis of completed prospective outputs; no training imports."""
from pathlib import Path
import json, hashlib, itertools, math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results/review_revision/mechanism_confirmation/primary'
OUT=RUN/'paper_analysis'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ar(p):
 with np.load(p,allow_pickle=False) as z:return {k:v.copy() for k,v in z.items()}
def auc(lp,y):
 lp=np.asarray(lp,dtype=float);return roc_auc_score(y,lp[:,1]-lp[:,0])
def nll(lp,y):return -np.asarray(lp,dtype=float)[np.arange(len(y)),y.astype(int)].mean()
def sign(x,d):
 z=np.asarray(x)*d;w=int((z>0).sum());l=int((z<0).sum());n=w+l
 return dict(wins=w,losses=l,ties=len(z)-n,p=sum(math.comb(n,k) for k in range(w,n+1))/2**n if n else 1.)
def main():
 done=read(RUN/'completion.json');assert done['complete'] and done['fits']==126 and done['context_prediction_cells']==720
 protocol=read(RUN/'protocol.json');assert done['protocol_sha256']==sha(RUN/'protocol.json')
 rows=[];maxerr=0.
 for r in protocol['records']:
  key=r['condition_key'];d=RUN/'conditions'/key;c=read(d/'completion.json');assert sha(d/'completion.json')==done['condition_completion_sha256'][key]
  for name,h in c['files'].items():assert sha(d/name)==h
  z={tag:ar(d/(tag+'.npz')) for tag in protocol['fit_tags']};ctx=ar(d/'contexts.npz');y=ctx['test_y'];row=dict(dataset=r['dataset'],seed=r['seed'])
  for tag,v in z.items():
   assert np.array_equal(v['test_y'],y)
   m=read(d/(tag+'.json'))
   for step in range(3):maxerr=max(maxerr,abs(auc(v['test_lp'][step],y)-m['history'][step]['test']['margin_auc']))
  for tag,prefix in [('original_0','original'),('enrich05_sameinit','same'),('enrich05_newinit','aware'),('original_0_replay','replay')]:
   v=z[tag];a0=auc(v['test_lp'][0],y);a1=auc(v['test_lp'][-1],y)
   row[prefix+'_encoded_auc']=a0;row[prefix+'_compiled_auc']=a1;row[prefix+'_gain_pp']=100*(a1-a0)
   row[prefix+'_nll_change']=nll(v['test_lp'][-1],y)-nll(v['test_lp'][0],y)
   for cl in (0,1):
    take=y==cl;row[prefix+f'_class{cl}_nll_change']=nll(v['test_lp'][-1][take],y[take])-nll(v['test_lp'][0][take],y[take])
  row['h1_support_pp']=100*(row['same_compiled_auc']-row['original_compiled_auc'])
  row['aware_initializer_advantage_pp']=100*(row['aware_encoded_auc']-row['original_encoded_auc'])
  row['aware_minus_same_final_pp']=100*(row['aware_compiled_auc']-row['same_compiled_auc'])
  row['replay_difference_pp']=100*(row['replay_compiled_auc']-row['original_compiled_auc'])
  j=int(np.flatnonzero(ctx['class_complete'])[0]);assert ctx['class_complete'].sum()==1
  alone=np.asarray([[auc(lp,y) for lp in pair] for pair in ctx['standalone_lp']]);row['mixed_alone_gain_pp']=100*(alone[j,1]-alone[j,0])
  for mi,mode in enumerate(protocol['modes']):
   values=np.asarray([auc(lp,y) for lp in ctx['coalition_lp'][:,mi]])
   row[mode+'_encoded_auc']=values[0];row[mode+'_compiled_auc']=values[15]
   row[mode+'_all_gain_pp']=100*(values[15]-values[0])
   row[mode+'_mixed_encoded_gain_pp']=100*(values[1<<j]-values[0])
   row[mode+'_mixed_compiled_gain_pp']=100*(values[15]-values[15^(1<<j)])
   row[mode+'_h2_context_pp']=row[mode+'_mixed_encoded_gain_pp']-row['mixed_alone_gain_pp']
   single=[i for i in range(4) if i!=j]
   row[mode+'_single_encoded_gain_pp']=100*np.mean([values[1<<i]-values[0] for i in single])
   row[mode+'_single_compiled_gain_pp']=100*np.mean([values[15]-values[15^(1<<i)] for i in single])
   logits=ctx['coalition_lp'][:,mi,:,1].astype(float)-ctx['coalition_lp'][:,mi,:,0].astype(float)
   inter=logits[15]-logits[1<<j]-logits[15^(1<<j)]+logits[0]
   row[mode+'_interaction_rms']=float(np.sqrt(np.mean(inter**2)));row[mode+'_interaction_std']=float(inter.std())
  rows.append(row)
 assert len(rows)==18 and maxerr<1e-14
 frame=pd.DataFrame(rows);task=frame.groupby('dataset',sort=True).mean(numeric_only=True).drop(columns=['seed']);assert len(task)==6
 bootidx=np.asarray(list(itertools.product(range(6),repeat=6)))
 summaries={}
 for col in task:
  x=task[col].to_numpy();boot=x[bootidx].mean(1);ci=np.quantile(boot,[.025,.975]);summaries[col]=dict(mean=float(x.mean()),ci_low=float(ci[0]),ci_high=float(ci[1]),positive_tasks=int((x>0).sum()),negative_tasks=int((x<0).sum()),task_means=task[col].to_dict(),max_abs_condition=float(frame[col].abs().max()))
 prim={name:sign(task[col],d) for name,col,d in [('P1_support','h1_support_pp',1),('P2_context','root512_h2_context_pp',-1)]}
 ordered=sorted(prim,key=lambda k:(prim[k]['p'],k));running=0.
 for i,k in enumerate(ordered):
  running=max(running,min(1.,(2-i)*prim[k]['p']));prim[k]['holm_p']=running;prim[k]['passes']=running<=.05
 result=dict(complete=True,conditions=18,fits=126,prediction_cells=720,protocol_sha256=sha(RUN/'protocol.json'),completion_sha256=sha(RUN/'completion.json'),analysis_sha256=sha(__file__),max_independent_auc_error=maxerr,primary=prim,effects=summaries,statistical_unit='Six equally weighted dataset means after averaging three seeds; exact 6^6 percentile bootstrap is descriptive; Holm jointly over two one-sided exact sign tests.')
 OUT.mkdir(exist_ok=True);frame.to_csv(OUT/'condition_effects.csv',index=False);task.to_csv(OUT/'dataset_effects.csv');(OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 print(json.dumps({'primary':prim,'effects':{k:summaries[k] for k in ['h1_support_pp','original_gain_pp','same_gain_pp','aware_gain_pp','root512_h2_context_pp','full_union_h2_context_pp','replay_difference_pp']}},indent=2))
if __name__=='__main__':main()
