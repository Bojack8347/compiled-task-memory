#!/usr/bin/env python3
"""Dataset-cluster summaries of the combined deployment workload."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_statistics import bootstrap_delta


def paired_ci(frame, comparator, order, event, k, resamples=10000):
    subset = frame[(frame.order == order) & (frame.event == event)]
    if event == 'arrival':
        subset = subset[subset.step == subset.step.max()]
    left = subset[(subset.arm == 'compiled_tree') & (subset.k == k)]
    right_k = 0 if comparator == 'cached_full_context' else k
    right = subset[(subset.arm == comparator) & (subset.k == right_k)]
    pair_keys=['dataset','seed']
    if set(map(tuple,left[pair_keys].to_numpy())) != set(map(tuple,right[pair_keys].to_numpy())):
        raise AssertionError('Unpaired deployment comparison')
    joined = left[['dataset','seed','auc']].merge(
        right[['dataset','seed','auc']], on=['dataset','seed'], suffixes=('_memory','_baseline'))
    joined['delta'] = joined.auc_memory - joined.auc_baseline
    clusters = joined.groupby('dataset').delta.mean()
    summary = bootstrap_delta(clusters, resamples=resamples)
    return {'order':order, 'event':event, 'k':int(k), 'comparator':comparator,
            'n_datasets':summary['n_datasets'],
            'paired_mean_auc_points':summary['mean_delta_points'],
            'paired_median_auc_points':summary['median_delta_points'],
            'dataset_cluster_ci95_points':summary['ci95_points'],
            'dataset_win_fraction':summary['dataset_win_fraction'],
            'per_dataset_delta_auc_points':summary['per_dataset_delta_points']}



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    args=p.parse_args()
    metadata=json.loads((args.directory/'deployment_metadata.json').read_text())
    config=metadata['arguments']
    expected_conditions=set(itertools.product(metadata['datasets'],config['seeds'],config['orders']))
    expected_cells=set()
    for name,seed,order in expected_conditions:
        for step in range(config['shards']+1):
            event='arrival' if step<config['shards'] else 'delete_batch0'
            for arm in ['compiled_tree','selected_rows','retained_data_recompile']:
                for k in config['levels']:
                    expected_cells.add((name,seed,order,event,step,arm,k))
            expected_cells.add((name,seed,order,event,step,'cached_full_context',0))
    frame=pd.read_csv(args.directory/'deployment_raw.csv')
    keys=['dataset','seed','order','event','step','arm','k']
    actual_cells=set(map(tuple,frame[keys].to_numpy()))
    missing_cells=expected_cells-actual_cells
    unexpected_cells=actual_cells-expected_cells
    duplicate_rows=int(frame.duplicated(keys).sum())
    nonfinite_auc=int((~np.isfinite(frame.auc)).sum())
    audits=[json.loads(line) for line in (args.directory/'deployment_audit.jsonl').read_text().splitlines()]
    complete={(r['dataset'],r['seed'],r['order']) for r in audits if r.get('condition_complete')}
    frame=frame[[tuple(v) in complete for v in frame[['dataset','seed','order']].to_numpy()]].copy()
    if frame.empty:
        raise ValueError('No complete conditions')
    frame['retained_state_bytes_total']=frame.retained_tensor_and_preprocessing_bytes+frame.retained_raw_bytes
    last_step=frame[frame.event=='arrival'].step.max()
    final=frame[(frame.event=='delete_batch0')|((frame.event=='arrival')&(frame.step==last_step))]
    metrics=['auc','accuracy','log_loss','batch1_seconds','batch1000_seconds','update_seconds',
             'serving_context_bytes','retained_state_bytes_total','artifact_bytes']
    grouped=final.groupby(['order','event','arm','k'])
    table=grouped[metrics].mean().reset_index()
    for key in ['batch1_seconds','batch1000_seconds','update_seconds','serving_context_bytes',
                'retained_state_bytes_total','artifact_bytes']:
        table[key]=grouped[key].median().to_numpy()
    table.to_csv(args.directory/'deployment_summary.csv',index=False)
    comparisons=[]
    ready=not missing_cells and not unexpected_cells and not duplicate_rows and not nonfinite_auc and complete==expected_conditions
    for order in sorted(frame.order.unique()):
        for event in ['arrival','delete_batch0']:
            for k in sorted(frame[frame.arm=='compiled_tree'].k.unique()):
                for arm in ['selected_rows','retained_data_recompile','cached_full_context']:
                    if ready and not config.get('smoke',False):
                        comparisons.append(paired_ci(frame,arm,order,event,k))
    compiled=frame[frame.arm=='compiled_tree']
    deletion=compiled[compiled.event=='delete_batch0']
    # One row per state prevents the same update being counted three times.
    max_k=max(config['levels'])
    states=compiled[compiled.k==max_k]
    state_panels=[]
    for (order,event,step),group in states.groupby(['order','event','step']):
        panel={'order':order,'event':event,'step':int(step),'n_states':len(group)}
        for metric in ['artifact_bytes','leaf_tensor_bytes','root_tensor_bytes',
                       'update_seconds','batch1_seconds','batch1000_seconds']:
            values=group[metric].dropna()
            if len(values):
                panel[metric]={'median':float(values.median()),'min':float(values.min()),
                               'max':float(values.max()),'p90':float(values.quantile(.9))}
        state_panels.append(panel)
    summary={'n_complete_conditions':len(complete),'n_rows':len(frame),
             'expected_conditions':len(expected_conditions),'expected_rows':len(expected_cells),
             'n_missing_cells':len(missing_cells),'n_unexpected_cells':len(unexpected_cells),
             'n_duplicate_rows':duplicate_rows,'n_nonfinite_auc':nonfinite_auc,'protocol_complete':ready,
             'scientific_comparisons_ready':ready and not config.get('smoke',False),
             'state_and_latency_by_event':state_panels,
             'datasets':sorted(frame.dataset.unique()),'paired_comparisons':comparisons,
             'delete_to_ready_median_seconds':float(deletion.delete_to_ready_seconds.median()),
             'delete_to_ready_max_seconds':float(deletion.delete_to_ready_seconds.max()),
             'artifact_export_reload_max_logprob_error':float(deletion.export_reload_max_logprob_error.max()),
             'all_surviving_leaf_reconstructions_equal':bool(deletion.surviving_leaf_reconstruction_equal.all()),
             'interpretation':'Conditional structural shard removal; calibration is fixed and nondeletable; no privacy guarantee.',
             'ci_protocol':'Paired seeds averaged within each dataset, bootstrap resampling datasets; 10k resamples; unadjusted across comparisons.'}
    fresh=args.directory/'fresh_process_verification.jsonl'
    if fresh.exists():
        records=[json.loads(line) for line in fresh.read_text().splitlines()]
        expected_names={f'{name}-{order}-{seed}.pkl' for name,seed,order in expected_conditions}
        observed_names=[Path(r['artifact']).name for r in records]
        unique_names=set(observed_names)
        identities_match=unique_names==expected_names and len(observed_names)==len(unique_names)
        summary['fresh_process_audit']={'unique_condition_artifacts':len(unique_names),
            'condition_identities_match':identities_match,'n_artifacts':len(records),'expected_artifacts':len(expected_conditions),
            'complete':identities_match,'all_passed':all(r['passed'] for r in records),
            'max_logprob_error':max(r['max_logprob_error'] for r in records)}
    (args.directory/'deployment_summary.json').write_text(json.dumps(summary,indent=2))
    lines=['Combined deployment workload', '',
           f"Complete conditions: {len(complete)}; real tasks: {len(summary['datasets'])}.",
           'Every memory uses supervised likelihood + OOF KL and nested prefixes in the same independently compiled leaves.',
           'Calibration rows are fixed, training-only, excluded from learning contexts, and nondeletable.', '',
           '| Order | Event | Arm | K | Mean AUC | Batch 1 ms | Batch 1000 ms | Update ms | Retained MB |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in table.itertuples():
        lines.append(f'| {r.order} | {r.event} | {r.arm} | {r.k} | {r.auc:.4f} | {1000*r.batch1_seconds:.2f} | {1000*r.batch1000_seconds:.2f} | {1000*r.update_seconds:.2f} | {r.retained_state_bytes_total/1e6:.2f} |')
    lines += ['',f"Actual deletion-to-ready median: {1000*summary['delete_to_ready_median_seconds']:.3f} ms; maximum: {1000*summary['delete_to_ready_max_seconds']:.3f} ms.",
              'The prediction context is fixed-size; retained leaves and root rebuilding grow with shard count.',
              'Paired dataset-cluster confidence intervals and per-dataset deltas are in deployment_summary.json.']
    (args.directory/'deployment_summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='paired_comparisons'},indent=2))


if __name__=='__main__':
    main()
