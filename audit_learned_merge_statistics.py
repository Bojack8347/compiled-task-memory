#!/usr/bin/env python3
"""Independent CSV/NumPy audit of primary learned-merger summaries and gates."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    root = args.directory
    protocol = json.loads((root/'protocol.json').read_text())
    summary = json.loads((root/'analysis/summary.json').read_text())
    assert summary['status'] == 'complete'
    assert summary['protocol_id'] == protocol['protocol_id']
    with (root/'results.csv').open(newline='') as file:
        rows = list(csv.DictReader(file))
    expected = set(itertools.product(protocol['datasets'], protocol['seeds'], protocol['orders'],
                                    protocol['states'], protocol['arms']))
    table = {(r['dataset'], int(r['seed']), r['order'], r['state'], r['arm']): r for r in rows}
    assert set(table) == expected and len(rows) == len(expected)
    names, seeds = sorted(protocol['datasets']), sorted(protocol['seeds'])
    draws = np.random.default_rng(2027).integers(len(names), size=(10000, len(names)))
    errors = []

    def same(actual, reported):
        if actual is None:
            assert reported is None
        else:
            assert np.isfinite(actual) and np.isfinite(reported)
            errors.append(abs(float(actual)-float(reported)))

    effects, ratios = {}, {}
    for order, state in itertools.product(protocol['orders'], protocol['states']):
        means = {}
        for arm in protocol['arms']:
            means[arm] = np.array([np.mean([float(table[n,s,order,state,arm]['auc']) for s in seeds]) for n in names])
            reported = [r for r in summary['arm_means'] if (r['order'],r['state'],r['arm']) == (order,state,arm)]
            assert len(reported) == 1
            same(means[arm].mean(), reported[0]['auc'])
        for arm in protocol['arms']:
            if arm == 'learned_root_512':
                continue
            values = (means['learned_root_512']-means[arm])*100
            boot = np.mean(values[draws], axis=1)
            lo,hi = np.percentile(boot,[2.5,97.5]) if len(names)>1 else (None,None)
            key = f'{order}/{state}/learned_minus_{arm}'
            result = summary['quality_comparisons'][key]
            for value,field in [(values.mean(),'mean_delta_points'),(lo,'ci95_low_points'),(hi,'ci95_high_points')]:
                same(value,result[field])
            assert result['datasets'] == len(names)
            assert result['wins'] == int((values>1e-10).sum())
            assert result['losses'] == int((values< -1e-10).sum())
            assert result['ties'] == int((np.abs(values)<=1e-10).sum())
            for name,value in zip(names,values):
                same(value,result['per_dataset_delta_points'][name])
            effects[order,state,arm] = (float(values.mean()),lo,hi)
        field = 'rebuild_seconds' if state == 'fourth_arrival' else 'removal_seconds'
        matrix = np.array([[float(table[n,s,order,state,'learned_root_512'][field]) /
                            float(table[n,s,order,state,'joint_recompile_512']['joint_compile_seconds'])
                            for s in seeds] for n in names])
        boot = np.array([np.median(matrix[index]) for index in draws])
        lo,hi = np.percentile(boot,[2.5,97.5]) if len(names)>1 else (None,None)
        result = summary['timing_ratios'][f'{order}/{state}']
        for value,key in [(np.median(matrix),'median_paired_ratio'),(np.mean(matrix),'mean_paired_ratio'),
                          (matrix.max(),'max_paired_ratio'),(np.percentile(matrix,95),'p95_paired_ratio'),
                          (lo,'ci95_low_ratio'),(hi,'ci95_high_ratio')]:
            same(value,result[key])
        for name,value in zip(names,matrix.mean(1)):
            same(value,result['per_dataset_mean_ratio'][name])
        ratios[f'{order}/{state}'] = float(np.median(matrix))

    gates = summary['screening']
    assert gates['applicable'] == (not protocol['smoke'])
    assert gates['selected_nonzero_blend'] == (protocol['beta']>0)
    assert gates['selected_trained_checkpoint'] == (protocol['selection_record']['step']>0)
    if not protocol['smoke']:
        effect = lambda order,state: effects[order,state,'current_root_512']
        expected_gates = {
            'classsorted_arrival_mean_at_least_one_point': effect('classsorted','fourth_arrival')[0]>=1,
            'classsorted_arrival_ci_lower_positive': effect('classsorted','fourth_arrival')[1]>0,
            'iid_arrival_noninferiority': effect('iid','fourth_arrival')[1]>-1,
            'iid_removal_noninferiority': effect('iid','after_removal')[1]>-1,
            'classsorted_removal_mean_nonnegative': effect('classsorted','after_removal')[0]>=0,
            'all_timing_medians_at_most_ten_percent': all(v<=.1 for v in ratios.values()),
        }
        for key,value in expected_gates.items():
            assert gates[key] == value, key
        assert gates['timing_by_order_state'] == {k:v<=.1 for k,v in ratios.items()}
        passed = (all(expected_gates.values()) and protocol['beta']>0 and
                  protocol['selection_record']['step']>0 and gates['mandatory_integrity_passed'])
        assert gates['screening_passed'] == passed
    else:
        assert gates['screening_passed'] is False
    maximum = max(errors)
    assert maximum < 1e-11, maximum
    result = {'passed':True,'protocol_id':protocol['protocol_id'],'smoke':protocol['smoke'],
              'metric_rows':len(rows),'scalar_comparisons':len(errors),'maximum_absolute_difference':maximum,
              'absolute_tolerance':1e-11,'gates_independently_recomputed':not protocol['smoke'],
              'scope':'CSV arm AUC means, every paired quality effect/interval/sign count, paired timing summaries/intervals, numeric screening. Structural integrity is supplied by the separate verifier.',
              'sources':{str(p):digest(p) for p in [Path(__file__),root/'protocol.json',root/'results.csv',root/'analysis/summary.json']}}
    (root/'independent_statistics_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
