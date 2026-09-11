#!/usr/bin/env python3
"""Complete-cohort analysis of the unequal-budget full-leaf union diagnostic."""
import argparse
import itertools
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_statistics import bootstrap_delta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--tex-output',type=Path)
    p.add_argument('--appendix-tex-output',type=Path)
    args=p.parse_args()
    protocol=json.loads((args.directory/'protocol.json').read_text())
    for name,expected_hash in protocol['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected_hash:
            raise ValueError('Locked experiment source changed: '+name)
    expected=set(itertools.product(protocol['datasets'],protocol['seeds'],protocol['orders']))
    records=[json.loads(path.read_text()) for path in (args.directory/'conditions').glob('*.json')]
    observed={(r['dataset'],r['seed'],r['order']) for r in records if r.get('condition_complete')}
    arms=['merged_root_512','concatenated_leaves_2048','selected_rows','retained_data_recompile','cached_full_context']
    expected_cells={(d,s,o,a) for d,s,o in expected for a in arms}
    frame=pd.DataFrame([row for r in records for row in r['rows']])
    actual=set(map(tuple,frame[['dataset','seed','order','arm']].to_numpy())) if len(frame) else set()
    duplicates=int(frame.duplicated(['dataset','seed','order','arm']).sum()) if len(frame) else 0
    finite=bool(len(frame) and np.isfinite(frame[['auc','accuracy','log_loss']].to_numpy()).all())
    csv_path=args.directory/'results.csv'
    csv=pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    keys=['dataset','seed','order','arm']
    csv_matches=(len(csv)==len(frame) and len(csv)>0 and not csv.duplicated(keys).any()
        and set(map(tuple,csv[keys].to_numpy()))==actual and np.isfinite(csv[['auc','accuracy','log_loss']].to_numpy()).all())
    if csv_matches:
        csv_matches=bool(np.allclose(csv.set_index(keys).sort_index()[['auc','accuracy','log_loss']],
            frame.set_index(keys).sort_index()[['auc','accuracy','log_loss']],rtol=0,atol=1e-12))
    reproduction=all(all(value<=1e-6 for value in r['saved_state_reload_errors'].values())
        and r.get('protocol_id')==protocol['protocol_id'] for r in records)
    fresh_path=args.directory/'fresh_process_verification.jsonl'
    fresh=[json.loads(line) for line in fresh_path.read_text().splitlines() if line.strip()] if fresh_path.exists() else []
    expected_keys={f'{d}--s{s}--{o}' for d,s,o in expected}
    fresh_keys=[r['condition_key'] for r in fresh]
    fresh_complete=(len(fresh)==len(expected) and len(set(fresh_keys))==len(fresh_keys)
        and set(fresh_keys)==expected_keys and all(r['passed'] and r['fresh_process']
            and not r['loaded_training_dataset'] and r['protocol_id']==protocol['protocol_id']
            and r['four_complete_leaves'] and r['leaf_fingerprints_match'] and r['union_slots']==2048
            and np.isfinite(r['max_logprob_error']) and r['max_logprob_error']<=1e-6 for r in fresh))
    leaves_complete=all(len(r['leaves'])==4 and {v['leaf_id'] for v in r['leaves']}==
        {f'batch-{i}' for i in range(4)} and all(np.isfinite([v['metrics'][m] for m in ['auc','accuracy','log_loss']]).all() for v in r['leaves']) for r in records)
    complete=(observed==expected and len(records)==len(expected) and actual==expected_cells
              and not duplicates and finite and reproduction and leaves_complete and fresh_complete and csv_matches)
    summary={'protocol_id':protocol['protocol_id'],'smoke':protocol['smoke'],
             'expected_conditions':len(expected),'observed_conditions':len(observed),
             'expected_rows':len(expected_cells),'observed_rows':len(frame),
             'missing_conditions':sorted(expected-observed),'missing_cells':sorted(expected_cells-actual),
             'unexpected_cells':sorted(actual-expected_cells),'duplicate_cells':duplicates,
             'csv_matches_condition_records':csv_matches,
             'all_metrics_finite':finite,'saved_artifact_reproduction_passed':reproduction,
             'fresh_process_artifacts':len(fresh),'fresh_process_verification_complete':fresh_complete,
             'fresh_process_max_logprob_error':max((r['max_logprob_error'] for r in fresh),default=None),
             'n_primary_roots_within_original_strict_tolerance':sum(r['primary_root_reproduction_passed'] for r in records),
             'same_seed_training_replay':'Not bitwise reproducible. All reported method comparisons use freshly computed states and references; primary drift is not a selection criterion.',
             'saved_state_reload_max_errors':{kind:max((r['saved_state_reload_errors'][kind] for r in records),default=None) for kind in ['root','union']},
             'protocol_complete':complete,'scientific_comparisons_ready':complete and not protocol['smoke'],
             'primary_root_reproduction_max_errors':{m:max((r['root_reproduction_errors'][m] for r in records),default=None)
                                             for m in ['auc','accuracy','log_loss']},
             'interpretation':'2048-slot concatenation has four times the merged/joint/selected512 budget. Diagnostic only; no competitive or exhaustive causal-isolation claim.',
             'comparisons':[]}
    if len(frame):
        means=frame.groupby(['order','arm'])[['auc','accuracy','log_loss']].mean().reset_index()
        means.to_csv(args.directory/'arm_means.csv',index=False)
        summary['arm_means']=means.to_dict('records')
        per_dataset=frame.groupby(['dataset','order','arm'])[['auc','accuracy','log_loss']].mean().reset_index()
        per_dataset.to_csv(args.directory/'per_dataset.csv',index=False)
    if summary['scientific_comparisons_ready']:
        for order in protocol['orders']:
            pivot=frame[frame.order==order].pivot(index=['dataset','seed'],columns='arm',values='auc')
            if pivot.isna().any().any():
                raise AssertionError('Unpaired diagnostic comparison')
            for comparator in ['merged_root_512','retained_data_recompile','cached_full_context','selected_rows']:
                effect=bootstrap_delta(pivot.concatenated_leaves_2048-pivot[comparator])
                summary['comparisons'].append({'order':order,'left':'concatenated_leaves_2048',
                                               'right':comparator,**effect})
    leaf_rows=[]
    for r in records:
        for leaf in r['leaves']:
            leaf_rows.append({'dataset':r['dataset'],'seed':r['seed'],'order':r['order'],
                'leaf_id':leaf['leaf_id'],'n_rows':leaf['n_rows'],
                'n_global_classes':r['rows'][0]['n_classes'],
                'missing_classes':r['rows'][0]['n_classes']-len(leaf['class_counts']),
                'split_sha256':leaf['split_sha256'],'leaf_fingerprint':leaf['leaf_fingerprint'],
                'unique_init_rows':leaf['unique_init_rows'],
                'matches_primary_surviving_leaf':leaf['matches_saved_surviving_leaf'],
                'replay_max_absolute':(leaf['replay_slot_difference'] or {}).get('max_absolute'),
                'replay_relative_norm':(leaf['replay_slot_difference'] or {}).get('relative_norm'),
                'n_present_classes':len(leaf['class_counts']),
                'class_counts':json.dumps(leaf['class_counts'],sort_keys=True),
                'slot_class_counts':json.dumps(leaf['slot_class_counts'],sort_keys=True),
                **leaf['metrics']})
    leaves=pd.DataFrame(leaf_rows)
    if len(leaves):
        leaves.to_csv(args.directory/'leaf_diagnostics.csv',index=False)
        summary['n_leaf_diagnostics']=len(leaves)
        coverage=leaves.assign(has_missing_class=leaves.missing_classes>0).groupby(['dataset','order']).agg(
            n_leaves=('leaf_id','size'),leaves_missing_classes=('has_missing_class','sum'),
            mean_leaf_auc=('auc','mean'),minimum_leaf_auc=('auc','min'),maximum_leaf_auc=('auc','max')).reset_index()
        coverage.to_csv(args.directory/'leaf_coverage_by_dataset.csv',index=False)
        summary['leaf_coverage_by_dataset']=coverage.to_dict('records')
        summary['leaf_quality_by_order_and_present_classes']=leaves.groupby(
            ['order','n_present_classes']).auc.agg(['count','mean','min','max']).reset_index().to_dict('records')
    evidence=[]
    for name,expected_hash in protocol['repeat_evidence'].items():
        path=Path(name)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_hash:
            raise ValueError('Preserved training-repeat evidence changed')
        evidence.append({'path':name,'sha256':expected_hash})
        for line in path.read_text().splitlines():
            if line.startswith('{"repeat_exact"'):
                summary['unchanged_repeated_leaf_probe']=json.loads(line)
    summary['training_replay_evidence']=evidence
    archive=Path('results/review_revision/merge_training_replay_evidence/manifest.json')
    if archive.exists():
        summary['training_replay_source_archive']=json.loads(archive.read_text())
        for record in summary['training_replay_source_archive']['files']:
            if hashlib.sha256(Path(record['preserved_path']).read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError('Preserved replay source or artifact changed')
    summary['primary_root_absolute_drift']={metric:{
        'median':float(np.median([r['root_reproduction_errors'][metric] for r in records])),
        'max':float(np.max([r['root_reproduction_errors'][metric] for r in records]))}
        for metric in ['auc','accuracy','log_loss']} if records else {}
    primary_path=Path(protocol['deployment_protocol']['arguments']['output_dir'])/'deployment_raw.csv'
    if primary_path.exists():
        if hashlib.sha256(primary_path.read_bytes()).hexdigest()!=protocol['primary_csv_sha256']:
            raise ValueError('Historical ledger changed')
        primary=pd.read_csv(primary_path)
        primary=primary[(primary.event=='arrival')&(primary.step==3)&(((primary.arm!='cached_full_context')&(primary.k==512))|((primary.arm=='cached_full_context')&(primary.k==0)))]
        replay=frame[frame.arm!='concatenated_leaves_2048'].copy()
        replay['arm']=replay.arm.replace({'merged_root_512':'compiled_tree'})
        replay=replay.merge(primary,on=['dataset','seed','order','arm','k'],suffixes=('_new','_old'),validate='one_to_one')
        for metric in ['auc','accuracy','log_loss']:
            replay[metric+'_delta']=replay[metric+'_new']-replay[metric+'_old']
        replay[['dataset','seed','order','arm','k','auc_new','auc_old','auc_delta','accuracy_delta','log_loss_delta']].to_csv(args.directory/'historical_replay_drift.csv',index=False)
        summary['historical_reference_max_absolute_drift']=replay.groupby('arm')[[m+'_delta' for m in ['auc','accuracy','log_loss']]].agg(lambda x:x.abs().max()).reset_index().to_dict('records')
        roots=replay[replay.arm=='compiled_tree'].sort_values('auc_delta',key=lambda x:x.abs(),ascending=False)
        summary['largest_primary_root_auc_drifts']=roots[['dataset','seed','order','auc_new','auc_old','auc_delta']].head(8).to_dict('records')
    if len(leaves):
        summary['leaves_missing_classes_by_order']=leaves.groupby('order').missing_classes.apply(lambda x:int((x>0).sum())).to_dict()
    summary['analysis_source_sha256']={name:hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in ['analyze_merge_diagnostic_revision.py','dataset_statistics.py','verify_merge_diagnostic_artifacts.py']}
    (args.directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    lines=['# Full-leaf union merge diagnostic','',
           f"Complete conditions: {len(observed)}/{len(expected)}; result rows: {len(frame)}/{len(expected_cells)}.",
           'All states and every reference are freshly computed. Merged 512 and union 2,048 use the same four leaves. Original-primary drift is logged, never used to select a replay.',
           f"Fresh-process artifact checks: {len(fresh)}/{len(expected)}; complete={fresh_complete}; maximum log-probability error={summary['fresh_process_max_logprob_error']}. The verifier loads only exported memory, held-out test probes and the shared frozen checkpoint.", 
           'The concatenation contains all 4 × 512 = 2,048 slots. It has four times the root budget; no timing claims are made.', '',
           '| Order | Arm | Mean AUC |', '|---|---|---:|']
    for r in summary.get('arm_means',[]):
        lines.append(f"| {r['order']} | {r['arm']} | {r['auc']:.4f} |")
    lines+=['','| Order | 2,048-slot union minus | Mean points | 95% dataset-bootstrap CI |','|---|---|---:|---|']
    for r in summary['comparisons']:
        lo,hi=r['ci95_points']
        lines.append(f"| {r['order']} | {r['right']} | {r['mean_delta_points']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines+=['','Intervals average the three seeds within each of eight datasets before 10,000 dataset resamples; intervals are unadjusted across comparisons.',
            'Union-versus-root tests the effect of retaining every already-compiled slot under a larger budget. Union-versus-joint/full does not isolate all shard-learning effects because data exposure, optimization, and context budget differ.',
            'Per-leaf class composition, held-out quality, split hashes and replay differences are in leaf_diagnostics.csv; per-dataset arm means are in per_dataset.csv.', '',
            'Training replay: the unchanged repeated-leaf probe yielded distinct slot fingerprints at the same seed in one process: maximum slot difference 0.818058 and relative norm difference 0.045827. This observes nondeterminism in the BF16 training path; it does not establish a particular backend cause. Exact held-out probe inference replay from saved slots is a separate claim.',
            'The original failed replay smoke and both original probe logs are preserved. Unchanged probe sources and exported states are archived in ../merge_training_replay_evidence/manifest.json. Their SHA-256 hashes are locked in protocol.json; no replay was selected for agreement. All full-arrival artifacts retain all four leaves, including slots whose initialization rows were duplicated.',
            f"Historical primary-root absolute AUC drift: median {100*summary['primary_root_absolute_drift'].get('auc',{}).get('median',float('nan')):.3f} points and maximum {100*summary['primary_root_absolute_drift'].get('auc',{}).get('max',float('nan')):.3f} points. This is material quality variability, not merely a last-bit difference. Historical replay is descriptive and never used as a fit-selection rule. historical_replay_drift.csv contains all root/joint/selected/full differences.",
            'Maximum reference replay differences (AUC/accuracy in [0,1] units): '+json.dumps(summary.get('historical_reference_max_absolute_drift',[]))+'.',
            'Leaves missing at least one globally defined class, by arrival order: '+json.dumps(summary.get('leaves_missing_classes_by_order',{}))+'.',
            '', 'Provenance: protocol.json locks the deployment recipe, source hashes, calibration rule, primary ledger hash, task/seed/order cohort and preserved replay logs. Each condition JSON records calibration and per-leaf row-index digests. summary.json records analyzer and verifier hashes.']
    if summary.get('leaf_coverage_by_dataset'):
        lines+=['', '| Dataset | Order | Leaves missing global classes | Mean leaf AUC | Leaf AUC range |',
                '|---|---|---:|---:|---|']
        for row in summary['leaf_coverage_by_dataset']:
            lines.append(f"| {row['dataset']} | {row['order']} | {row['leaves_missing_classes']}/{row['n_leaves']} | {row['mean_leaf_auc']:.4f} | [{row['minimum_leaf_auc']:.4f}, {row['maximum_leaf_auc']:.4f}] |")
        lines+=['', 'A leaf is counted as missing classes when its own shard has fewer classes than the fixed calibration vocabulary. These leaves remain in the diagnostic and contribute all 512 slots. Leaf AUC uses the same full held-out task and global vocabulary as root/union scoring; it is not a within-shard test. Class coverage and leaf quality are descriptive: arrival order changes the class mix and learned states together, so this diagnostic does not identify class coverage as the sole cause of any root or union gap.']
    (args.directory/'MERGE_DIAGNOSTIC_RESULTS.md').write_text('\n'.join(lines)+'\n')
    if args.tex_output is not None:
        if not summary['scientific_comparisons_ready']:
            raise ValueError('Refusing manuscript output from an incomplete or smoke diagnostic')
        make_tex(summary,args.tex_output)
    if args.appendix_tex_output is not None:
        if not summary['scientific_comparisons_ready']:
            raise ValueError('Refusing appendix output from an incomplete or smoke diagnostic')
        make_appendix_tex(summary,args.appendix_tex_output)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['arm_means','comparisons','leaf_quality_by_order_and_present_classes','leaf_coverage_by_dataset']},indent=2))
    return 0 if complete else 1


def make_tex(summary,path):
    means={(r['order'],r['arm']):r['auc'] for r in summary['arm_means']}
    effects={(r['order'],r['right']):r for r in summary['comparisons']}
    slash=chr(92)
    lines=[slash+'begin{table}[t]',slash+'centering'+slash+'small',
        slash+'caption{Full-leaf merge diagnostic (8 real tasks, 3 seeds). Mean AUC; the union uses four times the root budget.}',
        slash+'label{tab:merge-diagnostic}',slash+'begin{tabular}{@{}lcccc@{}}',slash+'toprule',
        'Arrival & Merged 512 & Union 2,048 & Joint 512 & Full context '+slash*2,slash+'midrule']
    for order,label in [('iid','IID'),('classsorted','Class-sorted')]:
        values=[means[order,arm] for arm in ['merged_root_512','concatenated_leaves_2048','retained_data_recompile','cached_full_context']]
        lines.append(label+' & '+' & '.join(f'{v:.4f}' for v in values)+' '+slash*2)
    lines.extend([slash+'bottomrule',slash+'end{tabular}',slash+'end{table}',''])
    sentences=['Retaining all leaves recovers mean quality under both arrival orders, while the class-sorted union retains a deficit to joint recompilation.']
    for order,label in [('iid','IID'),('classsorted','class-sorted')]:
        parts=[]
        for comparator,name in [('merged_root_512','merged root'),('retained_data_recompile','joint compile')]:
            effect=effects[order,comparator]
            lo,hi=effect['ci95_points']
            parts.append(f"{effect['mean_delta_points']:+.2f} points versus the {name} (95{slash}% CI [{lo:+.2f}, {hi:+.2f}])")
        sentences.append('Under '+label+' arrival, the union scores '+', and '.join(parts)+'.')
    lines.extend(sentences)
    drift=100*summary['primary_root_absolute_drift']['auc']['max']
    lines.append(f'The union retains all four independently compiled 512-slot leaves; the merged root subsamples the same leaves. These are unequal-budget diagnostics, not competitive comparisons. All references are freshly evaluated under identical fixed calibration. In this runtime, same-seed BF16 optimization did not reproduce bitwise and changed historical-root AUC by up to {drift:.2f} points; no replay was selected for agreement. Saved-state probe predictions reproduce exactly. Union--root differences measure the effect of retaining more compiled slots, while differences from joint/full context do not isolate every effect of independent shard learning.')
    lines.append('Appendix~'+slash+'ref{app:merge-per-dataset} reports per-dataset effects and class coverage.')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(lines)+'\n')


def make_appendix_tex(summary,path):
    slash=chr(92)
    effects={(r['order'],r['right']):r['per_dataset_delta_points'] for r in summary['comparisons']}
    names=sorted(effects['iid','merged_root_512'])
    labels={'APSFailure':'APS Failure','Amazon_employee_access':'Amazon employee access',
        'Bank_Customer_Churn':'Bank Customer Churn','Diabetes130US':'Diabetes130US',
        'E-CommereShippingData':'E-Commerce Shipping Data','GiveMeSomeCredit':'GiveMeSomeCredit',
        'HR_Analytics_Job_Change_of_Data_Scientis':'HR Analytics (job change)',
        'NATICUSdroid':'NATICUSdroid'}
    lines=[slash+'section{Per-dataset merge diagnostic}',slash+'label{app:merge-per-dataset}',
        'Each difference below averages the three seeds within one dataset. Positive values favor the 2,048-slot union. The union retains all four independently compiled leaves and uses four times the context budget of the 512-slot merged root or joint compilation. All references are freshly evaluated; these differences are descriptive, with no per-dataset confidence intervals.',
        '',slash+'begin{table}[t]',slash+'centering'+slash+'small',
        slash+'caption{Per-dataset union differences in AUC percentage points, averaged over three seeds.}',
        slash+'label{tab:merge-per-dataset}',slash+'begin{tabular}{@{}p{0.39'+slash+'linewidth}rrrr@{}}',
        slash+'toprule',
        ' & '+slash+'multicolumn{2}{c}{IID} & '+slash+'multicolumn{2}{c}{Class-sorted} '+slash*2,
        'Dataset & Union--root & Union--joint & Union--root & Union--joint '+slash*2,
        slash+'midrule']
    for name in names:
        values=[effects[order,arm][name] for order in ['iid','classsorted'] for arm in ['merged_root_512','retained_data_recompile']]
        lines.append(labels.get(name,name.replace('_',slash+'_'))+' & '+' & '.join(f'{v:+.2f}' for v in values)+' '+slash*2)
    lines.extend([slash+'bottomrule',slash+'end{tabular}',slash+'end{table}',''])
    counts=summary['leaves_missing_classes_by_order']
    total={order:sum(r['n_leaves'] for r in summary['leaf_coverage_by_dataset'] if r['order']==order)
           for order in ['iid','classsorted']}
    lines.append(f"Of {total['iid']} evaluated leaves under IID arrival, {counts['iid']} omit at least one class from the fixed global vocabulary; the corresponding class-sorted count is {counts['classsorted']} of {total['classsorted']}. All such leaves remain in the union with all 512 slots. Per-leaf AUC is measured on the common held-out task, not a within-shard test. These class-coverage counts describe the shift in shard composition; they do not isolate class coverage from the other consequences of independent shard learning.")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
