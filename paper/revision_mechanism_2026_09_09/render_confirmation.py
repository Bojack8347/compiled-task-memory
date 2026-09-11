#!/usr/bin/env python3
"""Render numerical appendix tables only after independent audit agreement."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'results/review_revision/mechanism_confirmation/primary'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pp(x):return f'{x:+.2f}'
def main():
 s=read(RUN/'paper_analysis/summary.json');audit=read(RUN/'independent_cpu_audit.json');ind=read(RUN/'independent_analysis/summary.json')
 assert audit['passed'] and not audit['smoke'] and audit['fits']==126
 assert audit['completion_sha256']==s['completion_sha256']==sha(RUN/'completion.json')
 assert audit['analysis_sha256']['summary.json']==sha(RUN/'independent_analysis/summary.json')
 mapping={'h1_support_pp':('test::h1_support_minus_original::margin_auc',100),'root512_h2_context_pp':('root512::h2_context_minus_standalone::margin_auc',100),'full_union_h2_context_pp':('full_union::h2_context_minus_standalone::margin_auc',100),'original_gain_pp':('test::original_0_optimization_gain::margin_auc',100),'same_gain_pp':('test::enrich05_sameinit_optimization_gain::margin_auc',100),'aware_gain_pp':('test::enrich05_newinit_optimization_gain::margin_auc',100),'replay_difference_pp':('test::replay_minus_original::margin_auc',100),'aware_nll_change':('test::enrich05_newinit_optimization_gain::nll_lp',1)}
 checks=0;maximum=0.
 for a,(b,scale) in mapping.items():
  x,y=s['effects'][a],ind['effects'][b]
  for k in ['mean','ci_low','ci_high']:
   err=abs(x[k]-scale*y[k]);maximum=max(maximum,err);assert err<1e-10,(a,k,x[k],y[k]);checks+=1
  for task,v in x['task_means'].items():
   err=abs(v-scale*y['task_means'][task]);maximum=max(maximum,err);assert err<1e-10;checks+=1
 for a,b in [('P1_support','H1_support'),('P2_context','H2_context')]:
  assert s['primary'][a]['p']==ind['primary_hypotheses'][b]['raw_one_sided_p']
  assert s['primary'][a]['holm_p']==ind['primary_hypotheses'][b]['holm_adjusted_p']
  assert s['primary'][a]['passes']==ind['primary_hypotheses'][b]['reject_at_family_alpha_0_05'];checks+=3
 tasks=pd.read_csv(RUN/'paper_analysis/dataset_effects.csv').set_index('dataset')
 names=['mushroom','mozilla4','musk','MagicTelescope','eeg-eye-state','nomao']
 table1=r'''\begin{table}[h]
\centering\small
\caption{Prospective per-task AUC gains, in points, averaged over three seeds. Original, shared and class-aware gains each subtract that arm's own encoded initialization. P1 instead subtracts the original final model from the shared-initializer final model.}
\label{tab:mechanism-confirmation-support}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrr@{}}\toprule
Dataset & Original & 5\%, shared & P1 & 5\%, class-aware \\\midrule
'''
 cols=['original_gain_pp','same_gain_pp','h1_support_pp','aware_gain_pp']
 for name in names:table1+=name+' & '+' & '.join('$'+pp(tasks.loc[name,c])+'$' for c in cols)+r' \\'+'\n'
 table1+=r'\midrule'+'\nEqual-task mean & '+' & '.join('$'+pp(s['effects'][c]['mean'])+'$' for c in cols)+r' \\'+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n'
 table2=r'''\begin{table}[h]
\centering\small
\caption{Prospective mixed-leaf effects in AUC points, averaged over three seeds. The root effect substitutes only that leaf into encoded peers. P2 subtracts the standalone effect from the root effect; its full-union analogue is secondary. Negative P2 is the prespecified direction.}
\label{tab:mechanism-confirmation-context}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrr@{}}\toprule
Dataset & Alone & In encoded root & P2: root & Union contrast \\\midrule
'''
 cols=['mixed_alone_gain_pp','root512_mixed_encoded_gain_pp','root512_h2_context_pp','full_union_h2_context_pp']
 for name in names:table2+=name+' & '+' & '.join('$'+pp(tasks.loc[name,c])+'$' for c in cols)+r' \\'+'\n'
 table2+=r'\midrule'+'\nEqual-task mean & '+' & '.join('$'+pp(s['effects'][c]['mean'])+'$' for c in cols)+r' \\'+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n'
 table3=r'''\begin{table}[h]
\centering\small
\caption{New-cohort descriptive effects and exact dataset-bootstrap intervals. AUC quantities are in points; NLL is in nats. These unadjusted intervals do not replace the primary sign/Holm decisions.}
\label{tab:mechanism-confirmation-estimates}
\begin{tabular}{@{}lrr@{}}\toprule
Contrast & Mean & 95\% interval \\\midrule
'''
 contrasts=[('P1: support minus original','h1_support_pp',2),('Original optimization gain','original_gain_pp',2),(r'5\%, shared-initializer optimization gain','same_gain_pp',2),(r'5\%, class-aware optimization gain','aware_gain_pp',2),('Class-aware initializer advantage','aware_initializer_advantage_pp',2),('Class-aware minus shared final AUC','aware_minus_same_final_pp',2),('P2: root context minus standalone','root512_h2_context_pp',2),('Full-union context minus standalone','full_union_h2_context_pp',2),('Shared-initializer test NLL change','same_nll_change',4),('Class-aware test NLL change','aware_nll_change',4),('Identical training repeat minus original','replay_difference_pp',4)]
 for label,key,d in contrasts:
  v=s['effects'][key];table3+=label+f" & ${v['mean']:+.{d}f}$ & $[{v['ci_low']:+.{d}f},{v['ci_high']:+.{d}f}]$"+r' \\'+'\n'
 table3+=r'\bottomrule\end{tabular}\end{table}'+'\n'
 output=ROOT/'paper/mechanism_confirmation_tables.tex';output.write_text('% Generated from completed primary numeric arrays; independent auditor agreement required.\n'+table1+'\n'+table2+'\n'+table3)
 cert=dict(passed=True,cross_analysis_checks=checks,max_error=maximum,root_analysis_sha256=sha(RUN/'paper_analysis/summary.json'),independent_analysis_sha256=sha(RUN/'independent_analysis/summary.json'),render_source_sha256=sha(__file__),tables_sha256=sha(output))
 (RUN/'paper_analysis/cross_analysis_check.json').write_text(json.dumps(cert,indent=2)+'\n');print(json.dumps(cert,indent=2))
if __name__=='__main__':main()
