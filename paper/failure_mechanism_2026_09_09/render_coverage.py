"""Plot the audited support intervention, retaining each arm's own baseline."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'results/review_revision/failure_mechanism/coverage_intervention/primary'
OUT=Path(__file__).resolve().parent/'figures'
ARMS=['original','enrich01_sameinit','enrich05_sameinit','enrich05_newinit']
LABELS=['Original single-class shard','1% enrichment, same initializer','5% enrichment, same initializer','5% enrichment, new initializer']
COLORS=['#666666','#2166ac','#1b7837','#762a83']

def main():
    audit=json.loads((RUN/'independent_cpu_audit.json').read_text());assert audit['passed'] and audit['fits']==96
    data=json.loads((RUN/'independent_analysis/summary.json').read_text())['contrasts']
    fig,ax=plt.subplots(figsize=(8.2,3.7),layout='constrained')
    for i,(arm,label,color) in enumerate(zip(ARMS,LABELS,COLORS)):
        c=next(c for c in data if c['panel']=='test' and c['metric']=='margin_auc' and c['step']==100 and c['comparison']==arm+'_optimization_gain')
        ax.errorbar([c['mean']],[i],xerr=[[c['mean']-c['ci_low']],[c['ci_high']-c['mean']]],fmt='o',color=color,capsize=3)
    ax.set_yticks(range(4),LABELS);ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8)
    ax.spines[['top','right']].set_visible(False);ax.set_xlabel('Optimization gain over each arm’s encoded initializer\n(AUC percentage points; unadjusted 95% interval)')
    ax.set_title('Offline first-shard support intervention')
    OUT.mkdir(exist_ok=True);fig.savefig(OUT/'support_intervention.pdf');fig.savefig(OUT/'support_intervention.png',dpi=180);plt.close(fig)
    print('Rendered support_intervention.pdf/.png')
if __name__=='__main__':main()
