#!/usr/bin/env python3
"""Visualize every declared deployment endpoint from source-bound audited reports."""
from pathlib import Path
import json,hashlib,itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'results/review_revision/encoded_selection/primary';OUT=ROOT/'paper/figures';HERE=Path(__file__).resolve().parent
ORDER=[('original','iid','IID · 8 tasks'),('original','classsorted','Class-sorted · 8 tasks'),('natural','groupediid','Matched IID · 4 tasks'),('natural','grouped','Grouped · 4 tasks')]
BLUE='#0072B2';ORANGE='#D55E00';GRAY='#686868'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 q=read(RUN/'analysis/quality_summary.json');cost=read(RUN/'analysis/cost_summary.json');cert=read(RUN/'independent_reports_audit.json')
 assert cert['passed'] and not cert['smoke'];assert cert['quality']['quality_summary_sha256']==sha(RUN/'analysis/quality_summary.json');assert cert['quality']['results_sha256']==sha(RUN/'results.csv');assert cert['serving']['cost_summary_sha256']==sha(RUN/'analysis/cost_summary.json')
 effects={(r['cohort'],r['order'],r['state_key'],r['mode']):r for r in q['contrasts'] if r['comparison']=='compiled_minus_encoded'}
 means={(r['cohort'],r['order'],r['state_key'],r['objective'],r['mode']):r for r in q['means']}
 costs={(r['cohort'],r['order'],r['state_key'],r['objective'],r['mode']):r for r in cost['rows']}
 rows=[];maxerr=0
 for co,order,label in ORDER:
  for state in ['arrival_3','delete_batch0']:
   for mode in ['root512','full_union']:
    e=effects[co,order,state,mode];x=np.array([e['dataset_differences_pp'][d] for d in sorted(e['dataset_differences_pp'])]);n=len(x)
    idx=np.array(list(itertools.product(range(n),repeat=n))) if n==4 else np.random.default_rng(2027).integers(n,size=(10000,n))
    lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5]);v=[x.mean(),lo,hi];target=[e[k] for k in ['mean_pp','ci_low_pp','ci_high_pp']];error=float(np.max(np.abs(np.array(v)-target)));maxerr=max(maxerr,error);assert error<1e-10
    rows.append(dict(cohort=co,order=order,state=state,mode=mode,**{k:e[k] for k in ['mean_pp','ci_low_pp','ci_high_pp','n_datasets','dataset_differences_pp']}))
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10,'axes.labelsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'savefig.facecolor':'white'})
 fig,axs=plt.subplots(1,2,figsize=(6.4,2.22),sharex=True,sharey=True)
 for ax,state,title in zip(axs,['arrival_3','delete_batch0'],['After four arrivals','After removing first shard']):
  ax.axvline(0,color='#505050',lw=.9,zorder=0);ax.grid(axis='x',color='#e7e7e7',lw=.55,zorder=0)
  for j,(co,order,label) in enumerate(ORDER):
   for mode,color,marker,offset in [('root512',BLUE,'o',-.12),('full_union',ORANGE,'s',.12)]:
    e=effects[co,order,state,mode];a,l,h=[e[k] for k in ['mean_pp','ci_low_pp','ci_high_pp']]
    ax.errorbar(a,j+offset,xerr=np.array([[a-l],[h-a]]),fmt=marker,color=color,ms=4.6,capsize=2,lw=1.15,zorder=3)
  ax.set_title(title,pad=6,fontweight='semibold');ax.set_xlim(-4.7,2.1);ax.set_xticks([-4,-2,0,2]);ax.set_ylim(3.55,-.55);ax.set_yticks(range(4));ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
 axs[0].set_yticklabels([x[2] for x in ORDER]);fig.supxlabel('Compiled memory − encoded selection (AUC points)',y=.02,fontsize=9)
 fig.legend(handles=[Line2D([],[],color=BLUE,marker='o',ls='none',label='Root: 512 slots'),Line2D([],[],color=ORANGE,marker='s',ls='none',label='Full leaf union')],loc='upper center',bbox_to_anchor=(.64,1.02),ncol=2,frameon=False,fontsize=9,handletextpad=.3,columnspacing=1.1)
 fig.subplots_adjust(left=.235,right=.99,bottom=.23,top=.73,wspace=.12)
 for ext in ['pdf','png']:fig.savefig(OUT/f'deployment_performance.{ext}',dpi=220)
 plt.close(fig)
 # A second plot makes the measured serving tradeoff visible without an inferred frontier.
 fig,axs=plt.subplots(2,2,figsize=(6.4,4.0),sharex=True,sharey='row');scatter=[]
 for ax,(co,order,label) in zip(axs.flat,ORDER):
  for obj,color in [('encoded_selected',GRAY),('compiled_kl',BLUE)]:
   for mode,marker in [('root512','o'),('full_union','s')]:
    key=(co,order,'arrival_3',obj,mode);m,c=means[key],costs[key];x=c['batch1000_seconds']*1000;y=m['auc']
    ax.scatter(x,y,s=46,marker=marker,facecolors=color if obj=='compiled_kl' else 'white',edgecolors=color,linewidth=1.2,zorder=3)
    scatter.append(dict(cohort=co,order=order,objective=obj,mode=mode,mean_auc=y,median_latency_ms=x,retained_mb=c['total_task_state_bytes']/1e6))
  ax.set_title(label,pad=6,fontweight='semibold');ax.grid(color='#e7e7e7',lw=.55);ax.set_xlim(0,51);ax.set_xticks([0,10,20,30,40,50]);ax.set_ylim((.76,.83) if co=='original' else (.907,.937));ax.tick_params(axis='y',labelsize=9)
 for ax in axs[:,0]:ax.set_ylabel('Mean test AUC')
 for ax in axs[1]:ax.set_xlabel('1,000 raw queries (ms)')
 handles=[Line2D([],[],color=BLUE,marker='o',ls='none',label='Compiled (CE+KL)'),Line2D([],[],color=GRAY,marker='o',markerfacecolor='white',ls='none',label='Encoded selection'),Line2D([],[],color='#303030',marker='o',ls='none',label='Root: 512'),Line2D([],[],color='#303030',marker='s',ls='none',label='Union: 2,048')]
 fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,1.01),ncol=2,frameon=False,fontsize=9,columnspacing=1.6)
 fig.text(.5,.012,'Same state per objective: root + leaves ≈ 5.26 MB; union ≈ 4.21 MB',ha='center',fontsize=9)
 fig.subplots_adjust(left=.12,right=.98,bottom=.17,top=.8,hspace=.45,wspace=.2)
 for ext in ['pdf','png']:fig.savefig(OUT/f'deployment_accuracy_latency.{ext}',dpi=220)
 plt.close(fig)
 paths=[RUN/'analysis/quality_summary.json',RUN/'analysis/cost_summary.json',RUN/'results.csv',RUN/'independent_reports_audit.json',Path(__file__)]
 result={'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},'all_declared_primary_optimization_endpoints':len(rows),'independently_recomputed_mean_interval_fields':3*len(rows),'maximum_numeric_error':maxerr,'endpoint_plot_rows':rows,'accuracy_latency_rows':scatter,'cohorts_pooled':False,'intervals':'Unadjusted paired 95% dataset bootstrap; seeds averaged within dataset.','latency_scope':'Median warm raw-query latency, including preprocessing, same hardware and matched saved artifacts; no inferred continuous frontier.','outputs':{str((OUT/f).relative_to(ROOT)):sha(OUT/f) for f in ['deployment_performance.pdf','deployment_performance.png','deployment_accuracy_latency.pdf','deployment_accuracy_latency.png']}}
 (HERE/'deployment_figure_data.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ['all_declared_primary_optimization_endpoints','independently_recomputed_mean_interval_fields','maximum_numeric_error']},indent=2))
if __name__=='__main__':main()
