#!/usr/bin/env python3
"""Recompute paper headline contrasts from released numeric ledgers, without GPU/data downloads."""
from pathlib import Path
import argparse,hashlib,itertools,json,math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results/review_revision'

def read(path):return pd.read_csv(path,float_precision='round_trip')
def summary(x,exact=False):
 x=x.sort_index();v=x.to_numpy(dtype=float);n=len(v)
 draws=np.asarray(list(itertools.product(range(n),repeat=n))) if exact else np.random.default_rng(2027).integers(n,size=(10000,n))
 lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975])
 return dict(mean=float(v.mean()),ci_low=float(lo),ci_high=float(hi),tasks=n,positive=int((v>0).sum()),negative=int((v<0).sum()),by_task=x.to_dict())
def check(result,expected,decimals=2):
 for k,v in zip(['mean','ci_low','ci_high'],expected):
  assert round(result[k],decimals)==v,(k,result[k],v)
 return result

def effect(frame,metric,final_arm,base_arm,base_step):
 p=frame[(frame.panel=='test')&(frame.step.isin([0,100]))].pivot(index=['dataset','seed'],columns=['arm','step'],values=metric)
 return (p[(final_arm,100)]-p[(base_arm,base_step)]).groupby('dataset').mean()
def sign_tests(effects):
 out={}
 for tag,(x,direction) in effects.items():
  v=x.to_numpy()*direction;wins=int((v>0).sum());n=int((v!=0).sum())
  p=sum(math.comb(n,k) for k in range(wins,n+1))/2**n if n else 1.
  out[tag]={'wins':wins,'n':n,'p':p}
 running=0.
 for i,k in enumerate(sorted(out,key=lambda k:(out[k]['p'],k))):
  running=max(running,min(1.,(len(out)-i)*out[k]['p']));out[k].update(holm_p=running,passes=running<=.05)
 return out

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'reproduced/headlines.json');args=parser.parse_args();out={}
 # Select schedules by validation only, with exact serialized floating-point values.
 refs=pd.concat([read(p) for p in sorted((R/'recipe_sweep/49781e07e6aa1028').glob('results_shard*.csv'))],ignore_index=True)
 assert len(refs)==6300
 refs=refs[refs.space=='embedding'].copy();refs['objective']=np.where(refs.kl_weight==1,'ce_kl','ce')
 ls=read(R/'smoothing_schedule/815bc0dfe2a7989b/results.csv');assert len(ls)==1575
 d=pd.concat([refs,ls],ignore_index=True);keys=['dataset','seed','objective']
 assert not d.duplicated(keys+['learning_rate','steps']).any()
 best=d.sort_values(keys+['val_auc','learning_rate','steps'],ascending=[True,True,True,False,True,True],kind='stable').drop_duplicates(keys)
 p=best.pivot(index=['dataset','seed'],columns='objective',values='test_auc');assert p.shape==(105,3) and p.notna().all().all()
 out['teacher_minus_smoothing_selected_auc_points']=check(summary(100*(p.ce_kl-p.confidence_matched_ls).groupby('dataset').mean()),[1.22,.59,2.00])
 # All sixteen matched endpoint contrasts, keeping cohorts and context sizes separate.
 d=read(R/'encoded_selection/primary/results.csv');assert len(d)==2880
 d['mode']=np.where(d.representation=='root','root'+d.k.astype(str),'full_union')
 out['matched_encoded_endpoints']={}
 for (cohort,order,state,mode),part in d.groupby(['cohort','order','state_key','mode'],sort=True):
  if state not in ['arrival_3','delete_batch0'] or mode not in ['root512','full_union']:continue
  p=part.pivot(index=['dataset','seed'],columns='objective',values='auc');assert p.notna().all().all()
  e=100*(p.compiled_kl-p.encoded_selected).groupby('dataset').mean()
  out['matched_encoded_endpoints']['/'.join([cohort,order,state,mode])]=summary(e,exact=cohort=='natural')
 assert len(out['matched_encoded_endpoints'])==16
 check(out['matched_encoded_endpoints']['original/classsorted/arrival_3/root512'],[-1.55,-2.73,-.54])
 check(out['matched_encoded_endpoints']['original/classsorted/arrival_3/full_union'],[-2.13,-4.30,-.45])
 # The 20 benchmark tasks exclude the separate prospective cohort.
 d=read(R/'support_expansion/primary/independent_analysis/all_cohort_metrics.csv')
 d=d[~d.origin.str.contains('prospective',case=False)];assert d.dataset.nunique()==20
 out['binary_support_final_auc_points']=check(summary(100*effect(d,'margin_auc','enrich05_sameinit','original',100)),[12.17,8.94,15.62])
 out['binary_class_aware_optimization_auc_points']=check(summary(100*effect(d,'margin_auc','enrich05_newinit','enrich05_newinit',0)),[2.02,.94,3.30])
 # Prospective contrasts are reconstructed from seed-level final/initial AUC columns.
 d=read(R/'mechanism_confirmation/primary/paper_analysis/condition_effects.csv');assert len(d)==18
 support=(100*(d.same_compiled_auc-d.original_compiled_auc)).groupby(d.dataset).mean()
 strong=(100*(d.aware_compiled_auc-d.aware_encoded_auc)).groupby(d.dataset).mean()
 context=(d.root512_mixed_encoded_gain_pp-d.mixed_alone_gain_pp).groupby(d.dataset).mean()
 out['prospective_support_auc_points']=check(summary(support,exact=True),[13.51,5.15,21.35])
 out['prospective_class_aware_optimization_auc_points']=check(summary(strong,exact=True),[.90,-1.19,2.72])
 out['prospective_primary_tests']=sign_tests({'P1_support':(support,1),'P2_context':(context,-1)})
 assert all(x['holm_p']==.21875 and not x['passes'] for x in out['prospective_primary_tests'].values())
 # Regression: retain poor absolute scores and the stronger-baseline null result.
 d=read(R/'regression_support/analysis/metrics.csv');assert len(d)==576 and d.dataset.nunique()==8
 support=effect(d,'r2','enrich05_sameinit','original',100);strong=effect(d,'r2','enrich05_quantileinit','enrich05_quantileinit',0)
 out['regression_support_r2']=check(summary(support),[.725,.490,.973],3)
 out['regression_strong_optimization_r2']=check(summary(strong),[-.056,-.142,.019],3)
 out['regression_primary_tests']=sign_tests({'support':(support,1),'strong_optimization':(strong,1)})
 assert out['regression_primary_tests']['support']['holm_p']==.0078125
 assert out['regression_primary_tests']['strong_optimization']['holm_p']==.63671875
 out['verification']={'status':'passed','unit':'dataset after averaging paired seeds','interval':'unadjusted percentile bootstrap; seed 2027, 10,000 draws, or exact enumeration for four/six tasks','scope':'Recomputes aggregate statistics from released numeric ledgers; does not repeat model training or rescore omitted per-example prediction arrays.'}
 args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(out,indent=2)+'\n')
 print('PASS: selected teacher control, all 16 matched endpoints, binary support, prospective tests and regression contrasts.')
 print('Report:',args.output.relative_to(ROOT) if args.output.is_relative_to(ROOT) else args.output.name)
if __name__=='__main__':main()
