#!/usr/bin/env python3
"""Recompute composition contrasts, costs and numeric gates using CSV/NumPy only."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    root=parser.parse_args().directory
    protocol=json.loads((root/'protocol.json').read_text())
    report=json.loads((root/'analysis/summary.json').read_text())
    assert report['status']=='complete' and report['protocol_id']==protocol['protocol_id']
    with (root/'results.csv').open(newline='') as file:
        rows=list(csv.DictReader(file))
    table={(r['dataset'],int(r['seed']),r['order'],r['state'],r['arm']):r for r in rows}
    expected=set(itertools.product(protocol['datasets'],protocol['seeds'],protocol['orders'],protocol['states'],protocol['arms']))
    assert set(table)==expected and len(rows)==len(expected)
    names,seeds=sorted(protocol['datasets']),sorted(protocol['seeds'])
    draws=np.random.default_rng(2027).integers(len(names),size=(10000,len(names)))
    differences=[]

    def compare(actual,reference):
        if actual is None:
            assert reference is None
        else:
            assert np.isfinite(actual) and np.isfinite(reference)
            differences.append(abs(float(actual)-float(reference)))

    def quality(vector,reference):
        vector=np.asarray(vector)*100
        compare(vector.mean(),reference['mean_delta_points'])
        lo,hi=np.percentile(vector[draws].mean(1),[2.5,97.5]) if len(names)>1 else (None,None)
        compare(lo,reference['ci95_low_points']);compare(hi,reference['ci95_high_points'])
        assert reference['datasets']==len(names)
        assert reference['wins']==int(np.sum(vector>1e-10))
        assert reference['losses']==int(np.sum(vector< -1e-10))
        assert reference['ties']==int(np.sum(np.abs(vector)<=1e-10))
        for name,value in zip(names,vector): compare(value,reference['per_dataset_delta_points'][name])
        return float(vector.mean()),lo,hi

    def ratio(numerator,denominator,reference):
        values=np.asarray(numerator)/np.asarray(denominator)
        assert values.shape==(len(names),len(seeds)) and np.isfinite(values).all() and (values>0).all()
        boot=np.median(values[draws].reshape(10000,-1),axis=1)
        lo,hi=np.percentile(boot,[2.5,97.5]) if len(names)>1 else (None,None)
        for value,key in [(np.median(values),'median_paired_ratio'),(values.mean(),'mean_paired_ratio'),
                          (values.max(),'max_paired_ratio'),(np.percentile(values,95),'p95_paired_ratio'),
                          (lo,'ci95_low_ratio'),(hi,'ci95_high_ratio')]:
            compare(value,reference[key])
        assert reference['paired_conditions']==values.size and reference['datasets']==len(names)
        for name,value in zip(names,values.mean(1)):compare(value,reference['per_dataset_mean_ratio'][name])
        return float(np.median(values))

    effects={};root_ratios={}
    for order,state in itertools.product(protocol['orders'],protocol['states']):
        get=lambda arm,field:np.array([[float(table[n,s,order,state,arm][field]) for s in seeds] for n in names])
        auc={a:get(a,'auc') for a in protocol['arms']}
        for arm,values in auc.items():
            record=[r for r in report['arm_means'] if (r['order'],r['state'],r['arm'])==(order,state,arm)]
            assert len(record)==1
            compare(values.mean(1).mean(),record[0]['auc'])
        vectors={
            'merger_on_ordinary_A01_minus_A00':auc['A01']-auc['A00'],
            'merger_on_mapped_A11_minus_A10':auc['A11']-auc['A10'],
            'leaf_at_current_A10_minus_A00':auc['A10']-auc['A00'],
            'leaf_at_learned_A11_minus_A01':auc['A11']-auc['A01'],
            'interaction_A11_minus_A10_minus_A01_plus_A00':(auc['A11']-auc['A10'])-(auc['A01']-auc['A00']),
            'net_A11_minus_A00':auc['A11']-auc['A00'],
        }
        for label,values in vectors.items():
            k=f'{order}/{state}/{label}'
            effects[order,state,label]=quality(values.mean(1),report['factorial_contrasts'][k])
        for arm in protocol['arms']:
            if arm!='A11':quality((auc['A11']-auc[arm]).mean(1),report['reference_contrasts'][f'{order}/{state}/A11_minus_{arm}'])
        timer='rebuild_seconds' if state=='fourth_arrival' else 'removal_seconds'
        for arm in ('A00','A01','A10','A11'):
            k=f'{order}/{state}/{arm}'
            root_ratios[k]=ratio(get(arm,timer),get('joint_recompile_512','joint_compile_seconds'),report['root_timing_ratios'][k])
        ratio(get('A11','leaf_compile_seconds'),get('A00','leaf_compile_seconds'),report['leaf_compilation_ratios'][f'{order}/{state}'])
        for k,value in report['serving_latency_ratios'].items():
            if not k.startswith(f'{order}/{state}/'):continue
            ratio(get(value['numerator_arm'],value['timer']),get(value['denominator_arm'],value['timer']),value)

    gates=report['screening']
    assert gates['applicable']==(not protocol['smoke'])
    assert gates['nonzero_blend']==(protocol['beta']>0)
    assert gates['trained_checkpoint']==(protocol['selection_record']['step']>0)
    if not protocol['smoke']:
        net=lambda o,s:effects[o,s,'net_A11_minus_A00']
        checks={
            'classsorted_arrival_net_mean_at_least_one_point':net('classsorted','fourth_arrival')[0]>=1,
            'classsorted_arrival_net_ci_lower_positive':net('classsorted','fourth_arrival')[1]>0,
            'classsorted_arrival_mean_interaction_positive':effects['classsorted','fourth_arrival','interaction_A11_minus_A10_minus_A01_plus_A00'][0]>0,
            'iid_arrival_net_noninferiority':net('iid','fourth_arrival')[1]>-1,
            'iid_removal_net_noninferiority':net('iid','after_removal')[1]>-1,
            'classsorted_removal_net_mean_nonnegative':net('classsorted','after_removal')[0]>=0,
        }
        timing={f'{o}/{s}':root_ratios[f'{o}/{s}/A11']<=.1 for o,s in itertools.product(protocol['orders'],protocol['states'])}
        checks['all_timing_medians_at_most_ten_percent']=all(timing.values())
        for key,value in checks.items():assert gates[key]==value,key
        assert gates['timing_by_order_state']==timing
        passed=(all(checks.values()) and gates['mandatory_integrity_passed'] and protocol['beta']>0 and protocol['selection_record']['step']>0)
        assert gates['screening_passed']==passed
    else:assert gates['screening_passed'] is False
    maximum=max(differences);assert maximum<1e-11,maximum
    result={'passed':True,'protocol_id':protocol['protocol_id'],'smoke':protocol['smoke'],
            'metric_rows':len(rows),'scalar_comparisons':len(differences),'maximum_absolute_difference':maximum,
            'absolute_tolerance':1e-11,'gates_independently_recomputed':not protocol['smoke'],
            'scope':'All AUC arm means, factorial and reference effects/intervals/sign counts, all root/leaf/serving paired cost summaries and numeric gates. Structural integrity is independently supplied by fresh-process verifier.',
            'sources':{str(p):sha(p) for p in [Path(__file__),root/'protocol.json',root/'results.csv',root/'analysis/summary.json']}}
    (root/'independent_statistics_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
