#!/usr/bin/env python3
"""Render the expanded support evidence only after its independent CPU audit."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
BASE=ROOT/'results/review_revision/support_expansion'
ANALYSIS=BASE/'primary/independent_analysis'
OUT=HERE/'figures'
ARMS=['original','enrich01_sameinit','enrich05_sameinit','enrich05_newinit']
COLORS=['#6B7280','#D55E00','#0072B2']
NAMES={'Amazon_employee_access':'Amazon employee access','Bank_Customer_Churn':'Bank Customer Churn',
 'E-CommereShippingData':'E-Commerce Shipping','HR_Analytics_Job_Change_of_Data_Scientis':'HR Analytics',
 'bank-marketing':'Bank marketing','coil2000_insurance_policies':'Coil insurance','credit_card_clients_default':'Credit-card default',
 'customer_satisfaction_in_airline':'Airline satisfaction','in_vehicle_coupon_recommendation':'Coupon recommendation',
 'kddcup09_appetency':'KDD09 appetency','online_shoppers_intention':'Online shoppers',
 'polish_companies_bankruptcy':'Polish bankruptcy','taiwanese_bankruptcy_prediction':'Taiwanese bankruptcy',
 'churn':'Churn','heloc':'HELOC','jm1':'JM1'}


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def style():
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
  'xtick.labelsize':9,'ytick.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,
  'axes.spines.left':False,'axes.edgecolor':'#B8BEC5','axes.labelcolor':'#18212B',
  'text.color':'#18212B','pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})


def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(OUT/f'{name}.{ext}',dpi=300)
 plt.close(fig)


def checked(summary,cohort,comparison,step=100,metric='margin_auc'):
 rows=[r for r in summary['contrasts'] if r['cohort']==cohort and r['comparison']==comparison and r['metric']==metric and r['step']==step and r['panel']=='test']
 assert len(rows)==1,(cohort,comparison,step,len(rows))
 r=rows[0];x=np.array([v for _,v in sorted(r['dataset_differences'].items())],float)
 if cohort=='prospective6':
  import itertools
  draws=np.asarray(list(itertools.product(range(len(x)),repeat=len(x))))
 else:draws=np.random.default_rng(2027).integers(len(x),size=(10000,len(x)))
 got=[x.mean(),*np.quantile(x[draws].mean(1),[.025,.975])]
 assert np.allclose(got,[r['mean'],r['ci_low'],r['ci_high']],rtol=0,atol=1e-10),(cohort,comparison,got)
 return r


def main_figure(summary):
 fig,axes=plt.subplots(1,2,figsize=(6.4,2.25),sharex=True,sharey=True)
 fig.subplots_adjust(left=.300,right=.983,bottom=.23,top=.80,wspace=.15)
 labels=['Original shard','5%, shared init.','5%, class-aware init.']
 records=[]
 for ax,cohort,title in zip(axes,['combined20','prospective6'],['Benchmark · 20 tasks','Prospective · 6 tasks']):
  rows=[checked(summary,cohort,a+'_optimization_gain') for a in ['original','enrich05_sameinit','enrich05_newinit']]
  records.extend(rows)
  ax.axvline(0,color='#606871',lw=.8,ls=(0,(3,3)))
  ax.set_axisbelow(True);ax.grid(axis='x',color='#E6E8EB',lw=.6)
  for i,r in enumerate(rows):
   y=2-i;m,lo,hi=r['mean'],r['ci_low'],r['ci_high']
   ax.errorbar(m,y,xerr=[[m-lo],[hi-m]],fmt='o',color=COLORS[i],markersize=5.2,elinewidth=1.6,capsize=3,capthick=1.1,zorder=3)
   ax.text(m,y+.22,f'{m:+.2f}',ha='center',va='bottom',fontsize=9,color=COLORS[i],bbox=dict(facecolor='white',edgecolor='none',pad=.2))
  ax.set_title(title,pad=16,weight='bold');ax.set_ylim(-.42,2.62);ax.set_yticks([2,1,0],labels)
  ax.tick_params(axis='y',length=0,pad=7);ax.tick_params(axis='x',length=3)
 lo=min(r['ci_low'] for r in records);hi=max(r['ci_high'] for r in records)
 for ax in axes:ax.set_xlim(min(-7,lo-1),max(21,hi+1));ax.set_xticks([0,10,20])
 fig.text(.64,.05,'AUC gain over each arm’s own encoded initialization (pp)',ha='center',fontsize=9)
 save(fig,'support_performance')
 return records


def task_figure(summary,oldnames):
 support=checked(summary,'combined20','enrich05_sameinit_vs_original')
 strong=checked(summary,'combined20','enrich05_newinit_optimization_gain')
 names=sorted(support['dataset_differences']);assert len(names)==20
 fig,axes=plt.subplots(1,2,figsize=(6.4,6.0),sharey=True)
 fig.subplots_adjust(left=.31,right=.975,bottom=.17,top=.88,wspace=.34)
 for ax,r,title in zip(axes,[support,strong],['5% support effect','Class-aware optimization']):
  ax.axvline(0,color='#606871',lw=.8,ls=(0,(3,3)))
  ax.grid(axis='x',color='#E6E8EB',lw=.6);ax.set_axisbelow(True)
  values=[]
  for i,name in enumerate(names):
   value=r['dataset_differences'][name];values.append(value);y=len(names)-i
   color='#D55E00' if name in oldnames else '#0072B2'
   ax.plot([0,value],[y,y],lw=1,color=color,alpha=.4)
   ax.scatter([value],[y],color=color,s=19,zorder=3)
  m,lo,hi=r['mean'],r['ci_low'],r['ci_high']
  ax.axhline(.5,color='#B8BEC5',lw=.7)
  ax.errorbar(m,0,xerr=[[m-lo],[hi-m]],fmt='D',color='#18212B',markersize=5,elinewidth=1.3,capsize=3)
  ax.set_ylim(-.8,len(names)+.75)
  ax.set_xlim(min([0,lo,*values])-2,max([0,hi,*values])+2)
  ax.set_title(title,pad=25,weight='bold')
  ax.text(.5,1.02,f'Mean {m:+.2f} [{lo:+.2f}, {hi:+.2f}]',transform=ax.transAxes,ha='center',fontsize=8.5)
  ax.set_yticks(list(range(len(names),0,-1))+[0],[NAMES.get(n,n) for n in names]+['Mean / 95% CI'])
  ax.tick_params(axis='y',length=0,pad=5);ax.set_xlabel('AUC effect (pp)')
 fig.legend(handles=[Line2D([],[],marker='o',linestyle='',color='#D55E00',label='Original 8'),Line2D([],[],marker='o',linestyle='',color='#0072B2',label='Added 12')],loc='lower center',bbox_to_anchor=(.63,.064),ncol=2,frameon=False)
 fig.text(.64,.019,'Each point averages three seeds; all 20 eligible benchmark tasks.',ha='center',fontsize=8.5)
 save(fig,'support_expansion_task_effects')
 return [support,strong]


def esc(s):return s.replace('_',r'\_').replace('&',r'\&').replace('%',r'\%')

def fmt(r):return fr"${r['mean']:+.2f}\;[{r['ci_low']:+.2f},{r['ci_high']:+.2f}]$"


def tables(summary,oldnames):
 cohorts=[('original8','Original eight'),('added12','Added twelve'),('combined20','Combined twenty'),('sensitivity18','Historical cutoff (18)'),('prospective6','Prospective six')]
 head=r'''\begin{table}[ht]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Support intervention and optimization gains in AUC points after 100 steps. Support effect is shared-initializer enriched final minus original final AUC; the other columns compare each enriched arm with its own encoded initialization. Three seeds are averaged within each task. Intervals are unadjusted 95\% dataset bootstraps. The combined twenty reuse the original eight; the 18-task sensitivity applies the historical 4,000-row cutoff. Prospective six remain separate.}
\label{tab:support-expansion-cohorts}
\begin{tabular}{lccc}\toprule
Cohort & 5\% support effect & Shared-init. gain & Class-aware gain \\\midrule
'''
 rows=[]
 for cohort,label in cohorts:
  rs=[checked(summary,cohort,c) for c in ['enrich05_sameinit_vs_original','enrich05_sameinit_optimization_gain','enrich05_newinit_optimization_gain']]
  rows.append(label+' & '+' & '.join(fmt(r) for r in rs)+r' \\')
 (HERE/'support_expansion_cohort_table.tex').write_text(head+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')
 head=r'''\begin{table}[ht]
\centering\small\setlength{\tabcolsep}{3pt}
\caption{Every eligible benchmark task's optimization gain over its own encoded initialization, in AUC points. Each entry averages three seeds. Asterisks mark the original eight reused tasks; all other tasks are new intervention fits. These four fixed arms include both enrichment doses and the stronger initialization control.}
\label{tab:support-expansion-tasks}
\begin{tabular}{lrrrr}\toprule
Task & Original & 1\%, shared & 5\%, shared & 5\%, class-aware \\\midrule
'''
 rs=[checked(summary,'combined20',a+'_optimization_gain') for a in ARMS]
 rows=[]
 for name in sorted(rs[0]['dataset_differences']):
  label=esc(NAMES.get(name,name))+(r'$^{*}$' if name in oldnames else '')
  rows.append(label+' & '+' & '.join(f"${r['dataset_differences'][name]:+.2f}$" for r in rs)+r' \\')
 rows.append(r'\midrule Equal-task mean & '+' & '.join(f"${r['mean']:+.2f}$" for r in rs)+r' \\')
 (HERE/'support_expansion_task_table.tex').write_text(head+'\n'.join(rows)+'\n'+r'\bottomrule\end{tabular}\end{table}'+'\n')


def main():
 certificate=json.loads((BASE/'primary/independent_cpu_audit.json').read_text());assert certificate['passed']
 assert not certificate['smoke']
 for name,digest in certificate['analysis_sha256'].items():assert sha(ANALYSIS/name)==digest,name
 summary=json.loads((ANALYSIS/'summary.json').read_text())
 oldnames=set(checked(summary,'original8','original_optimization_gain')['dataset_differences'])
 OUT.mkdir(exist_ok=True);style()
 plotted=main_figure(summary)+task_figure(summary,oldnames);tables(summary,oldnames)
 provenance={'purpose':'Expanded support-intervention visualization; no fitting or outcome-based selection',
  'script_sha256':sha(__file__),'audit_sha256':sha(BASE/'primary/independent_cpu_audit.json'),
  'summary_sha256':sha(ANALYSIS/'summary.json'),'plotted_records':plotted,
  'outputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [*sorted(OUT.glob('*.pdf')),*sorted(OUT.glob('*.png')),HERE/'support_expansion_cohort_table.tex',HERE/'support_expansion_task_table.tex']}}
 (HERE/'figure_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
 print(json.dumps({'figures':list(provenance['outputs_sha256']),'independently_rechecked_plotted_summaries':len(plotted)},indent=2))

if __name__=='__main__':main()
