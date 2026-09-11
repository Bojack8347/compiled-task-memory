"""Plot independently audited conditional leaf effects, without mask selection."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results/review_revision/failure_mechanism/interactions/primary'
OUT=Path(__file__).resolve().parent/'figures'

def main():
    audit=json.loads((RUN/'independent_cpu_audit.json').read_text())
    assert audit['passed']
    data=json.loads((RUN/'independent_analysis/summary.json').read_text())['contrasts']
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),sharex=True,sharey=True,layout='constrained')
    for ax,mode,title in zip(axes,['root512','full_union'],['512-slot root','2,048-slot union']):
        for j,(group,label,color) in enumerate([('complete','Mixed-class leaf','#2166ac'),('incomplete','Single-class leaf','#b35806')]):
            rows=[]
            for m,effect in [('standalone',f'compiled_minus_encoded_{group}_leaves_mean'),(mode,f'encoded_background_{group}_leaves_mean'),(mode,f'compiled_background_{group}_leaves_mean')]:
                rows.append(next(c for c in data if c['order']=='classsorted' and c['mode']==m and c['metric']=='margin_auc' and c['effect']==effect))
            mu=np.array([c['mean'] for c in rows]);lo=np.array([c['ci_low'] for c in rows]);hi=np.array([c['ci_high'] for c in rows])
            ax.errorbar(mu,np.arange(3)+(j-.5)*.16,xerr=[mu-lo,hi-mu],fmt='o',label=label,color=color,capsize=3)
        ax.set_title(title);ax.axvline(0,color='.4',lw=.8);ax.spines[['top','right']].set_visible(False)
        ax.set_yticks(range(3),['Served alone','Other leaves encoded','Other leaves optimized']);ax.set_xlabel('Effect of optimizing one leaf\n(AUC percentage points)')
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(),loc='outside lower center',ncol=2,frameon=False)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT/'conditional_leaf_effects.pdf');fig.savefig(OUT/'conditional_leaf_effects.png',dpi=180)
    plt.close(fig)
    print('Rendered conditional_leaf_effects.pdf/.png')
if __name__=='__main__':main()
