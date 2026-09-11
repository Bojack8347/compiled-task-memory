"""Standalone scientific figures from audited diagnostic results."""
from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results/review_revision/failure_mechanism/primary'
OUT=Path(__file__).resolve().parent/'figures'
ARMS=[('kl_nested','CE + teacher, nested','#2166ac'),('ce2_nested','2CE, nested','#b2182b'),('kl_fixed512','CE + teacher, fixed512','#1b7837'),('ce2_fixed512','2CE, fixed512','#e08214'),('kl_nested_lr003','CE + teacher, lr .003','#762a83')]

def interval(x):
    x=np.asarray(x);v=np.random.default_rng(2027).choice(x,(10000,len(x))).mean(1)
    return float(x.mean()),*np.quantile(v,[.025,.975]).tolist()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    audit=json.loads((RUN/'independent_cpu_audit.json').read_text());assert audit['passed'] and audit['fits_checked']==288
    f=pd.read_csv(RUN/'independent_analysis/fit_metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(9.0,4.0),sharey=True,layout='constrained')
    table=[]
    for ax,order,title in zip(axes,['iid','classsorted'],['IID first leaf','Class-sorted first leaf']):
        for arm,label,color in ARMS:
            d=f[(f.panel=='test')&(f.order==order)&(f.arm==arm)]
            w=d.pivot(index=['dataset','seed'],columns='step',values='margin_auc');deltas=(w.subtract(w[0],axis=0)*100).groupby('dataset').mean()
            xs=list(deltas.columns);vals=np.array([interval(deltas[s]) for s in xs])
            ax.plot(xs,vals[:,0],label=label,color=color,lw=1.6,marker='o',ms=3)
            if arm=='kl_nested':ax.fill_between(xs,vals[:,1],vals[:,2],color=color,alpha=.14)
            table.extend({'order':order,'arm':arm,'step':s,'mean_pp':v[0],'ci_low_pp':v[1],'ci_high_pp':v[2]} for s,v in zip(xs,vals))
        ax.axhline(0,color='.4',lw=.8);ax.set_xscale('symlog',linthresh=1);ax.set_xlim(-.05,115);ax.set_xticks([0,1,5,10,25,50,100],['0','1','5','10','25','50','100']);ax.set_title(title);ax.set_xlabel('Steps along the 100-step schedule')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('AUC change from initialization\n(percentage points; log-odds scoring)',fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    fig.savefig(OUT/'first_leaf_trajectories.pdf');fig.savefig(OUT/'first_leaf_trajectories.png',dpi=180);plt.close(fig)
    pd.DataFrame(table).to_csv(OUT/'first_leaf_trajectory_data.csv',index=False)

    summary=json.loads((RUN/'independent_analysis/summary.json').read_text())['contrasts']
    chosen=[('compiled_minus_encoded','All leaves optimized'),('coverage_gate_minus_encoded','Only mixed-class leaf optimized'),('incomplete_only_minus_encoded','Only single-class leaves optimized')]
    fig,ax=plt.subplots(figsize=(8,3.0),layout='constrained')
    for j,(mode,label,color) in enumerate([('root512','512-slot root','#2166ac'),('full_union','2,048-slot union','#b35806')]):
        rows=[next(c for c in summary if c['kind']=='coalition' and c['order']=='classsorted' and c['state']=='arrival_3' and c['mode']==mode and c['metric']=='margin_auc' and c['comparison']==comp) for comp,_ in chosen]
        yy=np.arange(3)+(j-.5)*.18;mu=np.array([r['mean'] for r in rows]);lo=np.array([r['ci_low'] for r in rows]);hi=np.array([r['ci_high'] for r in rows])
        ax.errorbar(mu,yy,xerr=[mu-lo,hi-mu],fmt='o',label=label,color=color,capsize=3)
    ax.set_yticks(np.arange(3),[label for _,label in chosen]);ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8);ax.set_xlabel('AUC change from all-encoded memory (points, unadjusted 95% CI)');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
    fig.savefig(OUT/'coalition_effects.pdf');fig.savefig(OUT/'coalition_effects.png',dpi=180);plt.close(fig)
    sources=[RUN/'independent_cpu_audit.json',RUN/'independent_analysis/fit_metrics.csv',RUN/'independent_analysis/summary.json']
    manifest={'sources':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},'scope':'Exploratory eight-task means after three-seed averaging; shading is the baseline 95% interval only; other complete intervals are in CSV.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Rendered',OUT)
if __name__=='__main__':main()
