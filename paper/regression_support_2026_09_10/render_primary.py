#!/usr/bin/env python3
"""Publication figure and tables derived solely from audited task summaries."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
BASE=ROOT/'results/review_revision/regression_support'; ANALYSIS=BASE/'analysis'
PAPER=ROOT/'paper'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def esc(s):return s.replace('_',r'\_')
def num(v):return f'{v:.3f}'
def interval(x):return f"${x['mean']:+.3f}$ & $[{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]$"

def main():
 summary=json.loads((ANALYSIS/'summary.json').read_text()); full=summary['cohorts']['all_eight']; names=full['datasets']
 effects=pd.read_csv(ANALYSIS/'effects_by_task.csv').set_index('dataset')
 seeds=pd.read_csv(ANALYSIS/'effects_by_seed.csv')
 scores=pd.read_csv(ANALYSIS/'scores_by_task.csv').set_index(['dataset','arm','step'])
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
 figure,axes=plt.subplots(1,2,figsize=(6.4,4.3),sharey=True,layout='constrained')
 labels={'Food_Delivery_Time':'Food delivery','QSAR-TID-11':'QSAR-TID-11','diamonds':'Diamonds','houses':'Houses',
         'miami_housing':'Miami housing','physiochemical_protein':'Protein','superconductivity':'Superconductivity','wine_quality':'Wine quality'}
 for ax,tag,title,color in zip(axes,['support05','strong_optimization'],['Training-support effect\n5% shared final − original final','Stronger-initializer optimization\nfinal − its own encoded baseline'],['#176B87','#AF5A19']):
  col='r2__'+tag
  for i,name in enumerate(names):
   values=seeds.loc[seeds.dataset==name,col].to_numpy(); ax.scatter(values,np.full(3,i),s=15,color=color,alpha=.27,zorder=2)
   ax.scatter([effects.loc[name,col]],[i],s=38,color=color,zorder=3)
  x=full['effects']['r2'][tag]; y=len(names)+.55
  ax.errorbar(x['mean'],y,xerr=[[x['mean']-x['ci95'][0]],[x['ci95'][1]-x['mean']]],fmt='D',color='#202A35',capsize=3,markersize=6,lw=1.3)
  ax.axvline(0,color='#8A9298',lw=.9,ls='--',zorder=0)
  ax.axhline(len(names)-.35,color='#DDE2E6',lw=.8)
  ax.set_title(title,fontsize=9,pad=12); ax.set_xlabel(r'$\Delta R^2$ (higher is better)',fontsize=9)
  ax.grid(axis='x',alpha=.15); ax.spines[['top','right','left']].set_visible(False); ax.tick_params(axis='y',length=0)
  ax.set_yticks(list(range(len(names)))+[y],[labels.get(n,n) for n in names]+['Eight-task mean'])
 axes[0].set_ylim(len(names)+1.2,-.6)
 figure.savefig(PAPER/'figures/regression_support_effects.pdf',bbox_inches='tight')
 figure.savefig(HERE/'regression_support_effects.png',dpi=180,bbox_inches='tight'); plt.close(figure)
 lines=[r'\begin{table}[ht]',r'\centering\small',r'\caption{Regression support effects on eight eligible tasks. Differences are in raw $R^2$ units; normalized MAE uses the fixed calibration target scale. Each dataset contributes its mean over three paired seeds. Intervals are unadjusted 95\% dataset-bootstrap intervals.}',r'\label{tab:regression-support-summary}',r'\begin{tabular}{lrrr}',r'\toprule',r'Contrast & Mean & 95\% interval & Improved tasks \\',r'\midrule']
 rows=[(r'5\% shared final $-$ original final','r2','support05'),(r'1\% shared final $-$ original final','r2','support01'),('Original final $-$ own encoded','r2','original_optimization'),(r'5\% shared final $-$ own encoded','r2','enrich05_optimization'),('Stronger final $-$ own encoded','r2','strong_optimization'),('Stronger encoded $-$ shared encoded','r2','strong_initial_advantage'),('Stronger final $-$ shared final','r2','strong_final_difference')]
 for label,metric,tag in rows:
  x=full['effects'][metric][tag]; lines.append(label+' & '+interval(x)+f" & {x['improved_tasks']}/8 "+r'\\')
 lines += [r'\midrule',r'\multicolumn{4}{l}{Normalized MAE differences (negative is better)} \\']
 for label,tag in [(r'5\% shared final $-$ original final','support05'),('Stronger final $-$ own encoded','strong_optimization')]:
  x=full['effects']['calibration_normalized_mae'][tag]; lines.append(label+' & '+interval(x)+f" & {x['improved_tasks']}/8 "+r'\\')
 lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
 (PAPER/'regression_support_summary_table.tex').write_text('\n'.join(lines)+'\n')
 lines=[r'\begin{table}[ht]',r'\centering\scriptsize',r'\setlength{\tabcolsep}{3.5pt}',r'\caption{Every regression task, with three-seed mean test $R^2$. Encoded and final scores remain separate. The last two columns are the declared support and stronger-initializer optimization contrasts.}',r'\label{tab:regression-support-tasks}',r'\begin{tabular}{lrrrrrrr}',r'\toprule',r' & \multicolumn{2}{c}{Original} & 5\% shared & \multicolumn{2}{c}{5\% stronger} & Support & Stronger opt. \\',r'\cmidrule(lr){2-3}\cmidrule(lr){5-6}',r'Task & Encoded & Final & Final & Encoded & Final & $\Delta R^2$ & $\Delta R^2$ \\',r'\midrule']
 for name in names:
  values=[scores.loc[(name,'original',0),'r2'],scores.loc[(name,'original',100),'r2'],scores.loc[(name,'enrich05_sameinit',100),'r2'],scores.loc[(name,'enrich05_quantileinit',0),'r2'],scores.loc[(name,'enrich05_quantileinit',100),'r2'],effects.loc[name,'r2__support05'],effects.loc[name,'r2__strong_optimization']]
  lines.append(esc(labels.get(name,name))+' & '+' & '.join(num(v) for v in values)+r' \\')
 lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
 (PAPER/'regression_support_task_table.tex').write_text('\n'.join(lines)+'\n')
 (HERE/'figure_provenance.json').write_text(json.dumps({'analysis_sha256':sha(ANALYSIS/'summary.json'),'task_effects_sha256':sha(ANALYSIS/'effects_by_task.csv'),'seed_effects_sha256':sha(ANALYSIS/'effects_by_seed.csv'),'renderer_sha256':sha(__file__),'figure_sha256':sha(PAPER/'figures/regression_support_effects.pdf'),'axes':'Separate raw-R²-difference axes; dots average seeds within a task; only aggregate whiskers are task-bootstrap intervals.'},indent=2)+'\n')
 inventory=json.loads((HERE/'dataset_feasibility_metadata.json').read_text())
 lines=[r'\begin{table}[ht]',r'\centering\scriptsize',r'\caption{Outcome-independent regression eligibility. Training counts include the reserved 512 calibration rows. Each eligible task supports four distinct 512-slot contexts and complete 1\% and 5\% swaps outside the protected initializer. All five exclusions have too few rows after calibration.}',r'\label{tab:regression-support-eligibility}',r'\begin{tabular}{lrrrl}',r'\toprule',r'Task & OpenML data ID & Capped train & Smallest shard & Eligible \\',r'\midrule']
 for r in inventory['records']:
  name={'Another-Dataset-on-used-Fiat-500':'Used Fiat 500','QSAR_fish_toxicity':'QSAR fish toxicity','airfoil_self_noise':'Airfoil self noise','concrete_compressive_strength':'Concrete strength','healthcare_insurance_expenses':'Healthcare expenses'}.get(r['dataset'],labels.get(r['dataset'],r['dataset']))
  row=esc(name)+f" & {r['dataset_id']} & {r['capped_train_rows']:,} & {min(r['conditions'][0]['shard_sizes']):,} & "+('Yes' if r['eligible'] else 'No')+r' \\'
  lines.append(row)
 lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
 (PAPER/'regression_support_eligibility_table.tex').write_text('\n'.join(lines)+'\n')
 print('Rendered regression figure and three tables from audited summaries.')

if __name__=='__main__':main()
