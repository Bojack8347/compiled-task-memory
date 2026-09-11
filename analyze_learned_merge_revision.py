#!/usr/bin/env python3
"""Audit a complete fixed-budget learned-merger pilot and apply declared gates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ARMS = ('current_root_512', 'learned_root_512', 'historical_checkpoint_flat512',
        'selected_rows_512', 'joint_recompile_512', 'cached_full_context', 'concatenated_leaves')
STATES = ('fourth_arrival', 'after_removal')
N_BOOTSTRAP = 10000
BOOTSTRAP_SEED = 2027
MERGER_PRECISION = 'cuda_bfloat16_rebuild_cpu_full_precision_v1'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(value, path):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT/path


def finite_positive(value, label):
    need(np.isfinite(value) and value > 0, 'Invalid positive value: '+label)


def audit(directory):
    protocol_path = directory/'protocol.json'
    result_path = directory/'results.csv'
    completion_path = directory/'completion.json'
    need(all(p.exists() for p in [protocol_path, result_path, completion_path]), 'Pilot outputs are incomplete')
    protocol = json.loads(protocol_path.read_text())
    completion = json.loads(completion_path.read_text())
    pid = protocol['protocol_id']
    body = {k:v for k,v in protocol.items() if k != 'protocol_id'}
    need(hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16] == pid,
         'Pilot protocol ID does not match its complete metadata')
    need(completion['status'] == 'complete' and completion['protocol_id'] == pid and completion['errors'] == 0,
         'Pilot did not finish cleanly')
    need(completion['results_sha256'] == sha(result_path), 'Result CSV changed after completion')
    need(protocol.get('merger_precision') == MERGER_PRECISION, 'Pilot merger precision does not match the trained BF16 recipe')
    need('learned_deployment_memory_bf16_revision.py' in protocol['source_sha256'],
         'BF16 merger wrapper is missing from frozen source provenance')
    need(tuple(protocol['arms']) == ARMS and tuple(protocol['states']) == STATES, 'Unexpected pilot arms/states')
    expected_screening = {'selected_checkpoint_must_have_training_steps':True, 'classsorted_arrival_min_gain_points':1., 'classsorted_arrival_ci_lower_above':0.,
        'iid_ci_lower_margin_points':-1., 'classsorted_removal_min_gain_points':0.,
        'median_root_work_to_joint_compile_max_ratio':.1}
    need(protocol['screening'] == expected_screening, 'Screening rules differ from the locked pilot protocol')
    names = sorted(protocol['datasets']); seeds = sorted(protocol['seeds']); orders = sorted(protocol['orders'])
    need(len(set(names)) == len(names) and len(set(seeds)) == len(seeds), 'Duplicate task/seed declarations')
    if not protocol['smoke']:
        need(len(names) == 8 and seeds == [41,42,43] and orders == ['classsorted','iid'], 'Primary cohort is not8x3x2')
    expected_conditions = {(d,s,o) for d in names for s in seeds for o in orders}
    expected_cells = {(d,s,o,t,a) for d,s,o in expected_conditions for t in STATES for a in ARMS}
    need(protocol['expected_conditions'] == len(expected_conditions), 'Declared condition count mismatch')
    need(protocol['expected_rows'] == len(expected_cells), 'Declared metric count mismatch')
    frame = pd.read_csv(result_path)
    keys = ['dataset','seed','order','state','arm']
    observed = set(frame[keys].itertuples(index=False, name=None))
    need(observed == expected_cells and len(frame) == len(expected_cells) and not frame.duplicated(keys).any(),
         'Missing, unexpected, or duplicated pilot cells')
    need(set(frame.protocol_id) == {pid} and set(frame.fold) == {0}, 'Mixed protocol/fold rows')
    need(completion['conditions'] == len(expected_conditions) and completion['rows'] == len(frame),
         'Completion counts do not match the exact grid')
    for field in ['auc','accuracy','log_loss','batch1_seconds','batch1000_seconds',
                  'retained_task_bytes','retained_raw_bytes','serving_context_bytes','shared_merger_bytes',
                  'resident_merger_instance_bytes','task_plus_resident_merger_bytes']:
        need(np.isfinite(frame[field]).all() and (frame[field] >= 0).all(), 'Invalid values in '+field)
    need(np.array_equal(frame.task_plus_resident_merger_bytes.to_numpy(),
                        (frame.retained_task_bytes+frame.resident_merger_instance_bytes).to_numpy()),
         'Resident-merger-inclusive task accounting does not add up')
    need((frame.loc[frame.state == 'fourth_arrival','n_leaves'] == 4).all()
         and (frame.loc[frame.state == 'after_removal','n_leaves'] == 3).all(), 'Incorrect surviving-leaf counts')
    need(((frame.auc >= 0) & (frame.auc <= 1)).all() and (frame.accuracy <= 1).all(), 'Invalid score range')
    need((frame.loc[~frame.arm.isin(['cached_full_context','concatenated_leaves']), 'k'] == 512).all(),
         'Matched root/reference budget changed')
    need((frame.loc[(frame.arm == 'concatenated_leaves') & (frame.state == 'fourth_arrival'),'k'] == 2048).all()
         and (frame.loc[(frame.arm == 'concatenated_leaves') & (frame.state == 'after_removal'),'k'] == 1536).all(),
         'Unexpected union budget')
    for name, expected in protocol['source_sha256'].items():
        need(sha(absolute(name)) == expected, 'Frozen source changed: '+name)
    for path_key, hash_key in [('checkpoint','checkpoint_sha256'),('legacy_checkpoint','legacy_checkpoint_sha256'),
                               ('selection','selection_sha256')]:
        need(sha(absolute(protocol[path_key])) == protocol[hash_key], 'Changed '+path_key)
    selected = json.loads(absolute(protocol['selection']).read_text())
    need(selected == protocol['selection_record'] and selected['checkpoint_sha256'] == protocol['checkpoint_sha256']
         and selected['beta'] == protocol['beta'], 'Synthetic selection differs from evaluated checkpoint/blend')
    training_dir = absolute(protocol['selection']).parent
    for filename, key in [('training_protocol.json','synthetic_training_protocol_sha256'),
                          ('training_completion.json','synthetic_training_completion_sha256')]:
        need(sha(training_dir/filename) == protocol[key], 'Changed synthetic training provenance: '+filename)
    for name, expected in protocol['checkpoint_manifest']['library_sources'].items():
        need(sha(absolute(name)) == expected, 'Changed frozen backbone library: '+name)
    condition_records = {}; checks_by_state = {}; probability_paths = []
    for d,s,o in sorted(expected_conditions):
        key = f'{d}--s{s}--{o}'
        path = directory/'conditions'/f'{key}.json'
        need(path.exists(), 'Missing condition record: '+key)
        record = json.loads(path.read_text())
        need(record['complete'] and record['protocol_id'] == pid and record['condition_key'] == key,
             'Invalid condition identity: '+key)
        need((record['dataset'],record['seed'],record['order']) == (d,s,o), 'Condition key/data identity mismatch')
        recorded = pd.DataFrame(record['rows']).sort_values(keys).reset_index(drop=True)
        table = frame[(frame.dataset == d) & (frame.seed == s) & (frame.order == o)].sort_values(keys).reset_index(drop=True)
        need(set(recorded.columns) == set(frame.columns), 'Condition/CSV columns differ')
        for field in frame.columns:
            a, b = recorded[field], table[field]
            if pd.api.types.is_numeric_dtype(b):
                need(np.allclose(pd.to_numeric(a, errors='coerce'), b, atol=1e-12, rtol=1e-12, equal_nan=True),
                     'Condition/CSV numeric disagreement: '+key+'/'+field)
            else:
                need(a.fillna('').astype(str).tolist() == b.fillna('').astype(str).tolist(),
                     'Condition/CSV text disagreement: '+key+'/'+field)
        probability_path = absolute(record['probability_artifact'])
        need(sha(probability_path) == record['probability_sha256'], 'Changed probability artifact: '+key)
        with np.load(probability_path, allow_pickle=False) as arrays:
            need(set(arrays.files) == {'y_test'} | {t+'__'+a for t in STATES for a in ARMS}, 'Probability array grid mismatch')
            y = arrays['y_test']; need(np.isfinite(y).all(), 'Nonfinite saved query labels')
            for row in table.itertuples(index=False):
                p = arrays[row.state+'__'+row.arm]
                need(p.shape == (row.n_test,row.n_classes) and len(y) == row.n_test,
                     'Probability/query shape mismatch')
                need(np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
                     and np.allclose(p.sum(1),1,atol=2e-6,rtol=0), 'Invalid saved probabilities')
        probability_paths.append(str(probability_path))
        need({c['state'] for c in record['checks']} == set(STATES) and len(record['checks']) == 2,
             'Missing or duplicate state verification')
        for check in record['checks']:
            state = check['state']; state_key = (d,s,o,state)
            artifact = absolute(check['artifact'])
            need(sha(artifact) == check['artifact_sha256'], 'Changed learned-memory artifact')
            probe = absolute(check.get('probe', artifact.with_suffix('.probe.pkl')))
            need('probe_sha256' in check and sha(probe) == check['probe_sha256'], 'Missing or changed held-out probe hash')
            expected_ids = ['batch-0','batch-1','batch-2','batch-3'] if state == 'fourth_arrival' else ['batch-1','batch-2','batch-3']
            need(check['expected_leaf_ids'] == expected_ids and sorted(check['leaf_fingerprints']) == expected_ids,
                 'Retained leaf identity mismatch')
            need(check['blend_zero_identity_exact'] and check['leaves_unchanged'], 'Zero-blend/immutable-leaf verification failed')
            if state == 'after_removal':
                need(check['fresh_survivor_reconstruction_exact'], 'Fresh surviving-leaf reconstruction failed')
            if state == 'fourth_arrival':
                error = check['source_root_score_error']
                need(np.isfinite(error) and 0 <= error <= 1e-6, 'Saved current-root score replay failed')
            need(set(check['reload_errors']) == {'128','256','512'}
                 and all(np.isfinite(v) and 0 <= v <= 1e-6 for v in check['reload_errors'].values()),
                 'Exported-prefix inference replay failed')
            for arm, timing in check['root_rebuild_timings'].items():
                samples = np.asarray(timing['samples_seconds']); finite_positive(timing['median_seconds'], 'root rebuild')
                need(len(samples) == protocol['timing_repeats'] and np.isfinite(samples).all() and (samples > 0).all(),
                     'Invalid rebuild timer samples')
                need(abs(float(np.median(samples))-timing['median_seconds']) <= 1e-12, 'Rebuild median mismatch')
                row = table[(table.state == state) & (table.arm == arm)].iloc[0]
                need(abs(row.rebuild_seconds-timing['median_seconds']) <= 1e-12, 'Rebuild CSV mismatch')
            if state == 'after_removal':
                for arm, timing in check['removal_timings'].items():
                    samples = np.asarray(timing['samples_seconds']); finite_positive(timing['median_seconds'], 'removal')
                    need(len(samples) == protocol['timing_repeats'] and np.isfinite(samples).all() and (samples > 0).all(),
                         'Invalid removal timer samples')
                    row = table[(table.state == state) & (table.arm == arm)].iloc[0]
                    need(abs(float(np.median(samples))-row.removal_seconds) <= 1e-12, 'Removal median/CSV mismatch')
            joint = table[(table.state == state) & (table.arm == 'joint_recompile_512')].iloc[0]
            finite_positive(joint.joint_compile_seconds, 'joint compile')
            need(abs(joint.joint_compile_seconds-check['joint_compile']['compile_seconds']) <= 1e-12,
                 'Joint timer CSV mismatch')
            checks_by_state[state_key] = check
        condition_records[(d,s,o)] = record
    fresh_paths = [directory/'fresh_process_protocol.json', directory/'fresh_process_verification.jsonl',
                   directory/'fresh_process_completion.json']
    need(all(p.exists() for p in fresh_paths), 'Fresh-process artifact verification is pending')
    fresh_protocol = json.loads(fresh_paths[0].read_text()); fresh_completion = json.loads(fresh_paths[2].read_text())
    fresh_records = [json.loads(line) for line in fresh_paths[1].read_text().splitlines()]
    need(fresh_protocol.get('merger_precision') == MERGER_PRECISION, 'Fresh verifier merger precision differs')
    need(fresh_protocol['experiment_protocol_id'] == pid and fresh_protocol['protocol_id'] == pid,
         'Fresh verifier protocol refers to a different pilot')
    source_directory = Path(fresh_protocol['source_directory'])
    for name, expected in protocol['source_evidence_sha256'].items():
        need(sha(source_directory/name) == expected, 'Changed original source evidence: '+name)
    need(sha(source_directory/'results.csv') == protocol['source_csv_sha256'], 'Changed original source CSV')
    for key, expected in protocol['input_artifacts'].items():
        need(sha(source_directory/'artifacts'/f'{key}.pkl') == expected, 'Changed original source memory: '+key)
        need(sha(source_directory/'conditions'/f'{key}.json') == protocol['input_condition_manifests'][key],
             'Changed original source condition: '+key)
    expected_fresh = {(d,s,o,t) for d,s,o in expected_conditions for t in STATES}
    fresh_keys = [(r['dataset'],r['seed'],r['order'],r['state']) for r in fresh_records]
    need(set(fresh_keys) == expected_fresh and len(fresh_keys) == len(expected_fresh), 'Fresh verification grid mismatch')
    need(fresh_completion.get('merger_precision') == MERGER_PRECISION, 'Fresh completion merger precision differs')
    need(fresh_completion['status'] == 'complete' and fresh_completion['protocol_id'] == pid
         and fresh_completion['all_passed'] and fresh_completion['verified_artifacts'] == len(expected_fresh)
         and fresh_completion['expected_artifacts'] == len(expected_fresh), 'Fresh verification incomplete')
    need(fresh_completion['expected_conditions'] == len(expected_conditions)
         and fresh_completion['exact_condition_state_grid'] is True and fresh_completion['tolerance'] == 1e-6,
         'Fresh verification condition count/grid/tolerance mismatch')
    need(fresh_protocol['prefixes'] == [128,256,512] and fresh_protocol['tolerance'] == 1e-6,
         'Fresh verification prefix/tolerance scope mismatch')
    for name, expected in fresh_protocol['source_sha256'].items():
        need(sha(absolute(name)) == expected, 'Fresh verifier source changed: '+name)
    need(fresh_completion['loaded_training_dataset'] is False and fresh_completion['heldout_probe_only'] is True,
         'Fresh verification accessed training data')
    for field, path in [('checks_jsonl_sha256',fresh_paths[1]),('verification_protocol_sha256',fresh_paths[0]),
                        ('experiment_protocol_sha256',protocol_path),('results_sha256',result_path)]:
        need(fresh_completion[field] == sha(path), 'Stale fresh verification: '+field)
    need(fresh_completion['smoke'] == protocol['smoke'], 'Fresh/experiment smoke mismatch')
    for record in fresh_records:
        need(record.get('merger_precision') == MERGER_PRECISION, 'Fresh artifact merger precision differs')
        need(record['passed'] and np.isfinite(record['max_logprob_error']) and 0 <= record['max_logprob_error'] <= 1e-6,
             'Fresh inference check failed')
        check = checks_by_state[(record['dataset'],record['seed'],record['order'],record['state'])]
        source_key = f"{record['dataset']}--s{record['seed']}--{record['order']}"
        need(record['condition_key'] == source_key and record['protocol_id'] == pid,
             'Fresh condition/protocol identity mismatch')
        need(record['checkpoint_sha256'] == protocol['checkpoint_sha256']
             and record['backbone_sha256'] == protocol['backbone_sha256']
             and record['source_artifact_sha256'] == protocol['input_artifacts'][source_key]
             and record['source_condition_sha256'] == protocol['input_condition_manifests'][source_key],
             'Fresh shared/source identities differ from experiment')
        need(record['expected_leaf_ids'] == check['expected_leaf_ids']
             and record['surviving_leaf_ids'] == check['expected_leaf_ids']
             and record['leaf_fingerprints'] == check['leaf_fingerprints'], 'Fresh surviving leaves differ')
        for flag in ['source_leaf_fingerprints_match','calibration_encoder_identity_exact','serialized_root_exact',
                     'reverse_survivor_reconstruction_exact','blend_zero_identity_exact','leaves_unchanged',
                     'merger_unchanged','fresh_process','heldout_probe_only']:
            need(record[flag] is True, 'Fresh mandatory flag failed: '+flag)
        need(record['loaded_training_dataset'] is False, 'Fresh artifact check loaded training data')
        need(record['removal_check_applicable'] == (record['state'] == 'after_removal'), 'Fresh removal scope mismatch')
        if record['state'] == 'after_removal':
            need(record['deleted_batch0_absent'] is True, 'Deleted batch remains in fresh artifact')
        errors = []
        for field in ['prefix_errors','fresh_survivor_prefix_errors']:
            need(set(record[field]) == {'128','256','512'}, 'Fresh prefix error grid mismatch')
            errors.extend(record[field].values())
        need(all(np.isfinite(v) and 0 <= v <= 1e-6 for v in errors)
             and abs(max(errors)-record['max_logprob_error']) <= 1e-15, 'Fresh prefix/max errors disagree')
        need(record['artifact_sha256'] == check['artifact_sha256'] and record['probe_sha256'] == check['probe_sha256'],
             'Fresh artifact/probe does not match experiment')
    need(abs(max(r['max_logprob_error'] for r in fresh_records)-fresh_completion['max_logprob_error']) <= 1e-15,
         'Fresh maximum does not match ledger')
    return protocol, frame, {'experiment_protocol_sha256':sha(protocol_path), 'results_sha256':sha(result_path),
        'conditions':len(expected_conditions), 'metric_cells':len(frame), 'fresh_artifacts':len(fresh_records),
        'fresh_verification':fresh_completion, 'fresh_protocol':fresh_protocol,
        'probability_artifacts':probability_paths, 'analyzer_sha256':sha(Path(__file__))}


def contrast(values, dataset_names):
    values = np.asarray(values, dtype=float)
    if len(values) >= 2:
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0,len(values),(N_BOOTSTRAP,len(values)))
        bootstrap = values[draws].mean(1)
        low, high = map(float,np.quantile(bootstrap,[.025,.975])*100)
    else:
        low = high = None
    return {'mean_delta_points':float(values.mean()*100), 'ci95_low_points':low,
        'ci95_high_points':high, 'datasets':len(values), 'wins':int((values>1e-12).sum()),
        'ties':int((np.abs(values)<=1e-12).sum()), 'losses':int((values < -1e-12).sum()),
        'per_dataset_delta_points':dict(zip(dataset_names,map(float,values*100)))}


def analyze(protocol, frame, audited):
    names = sorted(protocol['datasets']); seeds = sorted(protocol['seeds'])
    dataset_means = frame.groupby(['dataset','order','state','arm'],as_index=False).mean(numeric_only=True)
    means = dataset_means.groupby(['order','state','arm'],as_index=False).mean(numeric_only=True)
    comparisons = {}; timing = {}; timing_rows = []
    for order in sorted(protocol['orders']):
        for state in STATES:
            rows = frame[(frame.order == order) & (frame.state == state)]
            pivot = rows.pivot(index=['dataset','seed'],columns='arm',values='auc')
            per_dataset = pivot.groupby('dataset').mean().reindex(names)
            for reference in ARMS:
                if reference == 'learned_root_512':
                    continue
                values = per_dataset.learned_root_512-per_dataset[reference]
                comparisons[f'{order}/{state}/learned_minus_{reference}'] = contrast(values,names)
            learned = rows[rows.arm == 'learned_root_512'].set_index(['dataset','seed'])
            joint = rows[rows.arm == 'joint_recompile_512'].set_index(['dataset','seed'])
            timer = 'rebuild_seconds' if state == 'fourth_arrival' else 'removal_seconds'
            ratio = (learned[timer]/joint.joint_compile_seconds).reindex(pd.MultiIndex.from_product([names,seeds]))
            need(np.isfinite(ratio).all() and (ratio > 0).all(), 'Missing or invalid paired timing ratio')
            matrix = ratio.to_numpy().reshape(len(names),len(seeds))
            draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0,len(names),(N_BOOTSTRAP,len(names)))
            boot = np.median(matrix[draws].reshape(N_BOOTSTRAP,-1),axis=1)
            low,high = map(float,np.quantile(boot,[.025,.975])) if len(names) >= 2 else (None,None)
            timing[f'{order}/{state}'] = {'timer':timer,'paired_conditions':len(ratio),'datasets':len(names),
                'median_paired_ratio':float(np.median(matrix)), 'ci95_low_ratio':low, 'ci95_high_ratio':high,
                'mean_paired_ratio':float(np.mean(matrix)), 'max_paired_ratio':float(np.max(matrix)),
                'p95_paired_ratio':float(np.quantile(matrix,.95)),
                'per_dataset_mean_ratio':dict(zip(names,map(float,matrix.mean(1)))),
                'bootstrap_unit':'dataset, retaining all seed ratios; median over equally represented paired conditions'}
            for (dataset,seed),value in ratio.items():
                timing_rows.append({'dataset':dataset,'seed':seed,'order':order,'state':state,'timer':timer,
                                    'learned_to_joint_ratio':float(value)})
    gates = {'applicable':not protocol['smoke'], 'selected_nonzero_blend':protocol['beta'] > 0,
             'selected_trained_checkpoint':protocol['selection_record']['step'] > 0,
             'mandatory_integrity_passed':True}
    if not protocol['smoke']:
        q = lambda o,t: comparisons[f'{o}/{t}/learned_minus_current_root_512']
        arrival = q('classsorted','fourth_arrival')
        gates['classsorted_arrival_mean_at_least_one_point'] = arrival['mean_delta_points'] >= 1
        gates['classsorted_arrival_ci_lower_positive'] = arrival['ci95_low_points'] > 0
        gates['iid_arrival_noninferiority'] = q('iid','fourth_arrival')['ci95_low_points'] > -1
        gates['iid_removal_noninferiority'] = q('iid','after_removal')['ci95_low_points'] > -1
        gates['classsorted_removal_mean_nonnegative'] = q('classsorted','after_removal')['mean_delta_points'] >= 0
        gates['timing_by_order_state'] = {k:v['median_paired_ratio'] <= .1 for k,v in timing.items()}
        gates['all_timing_medians_at_most_ten_percent'] = all(gates['timing_by_order_state'].values())
        gates['screening_passed'] = all(v for k,v in gates.items() if k not in ['applicable','timing_by_order_state'])
    else:
        gates['screening_passed'] = False
        gates['reason'] = 'Smoke runs cannot advance the scientific pilot.'
    report = {'status':'complete','protocol_id':protocol['protocol_id'],'smoke':protocol['smoke'],
        'protocol':protocol,'audit':audited,'bootstrap':{'unit':'dataset','seed_averaging':'within dataset before quality contrasts',
            'resamples':N_BOOTSTRAP,'seed':BOOTSTRAP_SEED,'interval':'percentile95%, unadjusted across comparisons'},
        'quality_comparisons':comparisons,'timing_ratios':timing,'screening':gates,
        'arm_means':means.replace({np.nan:None}).to_dict(orient='records'),
        'scope':'Previously inspected eight-task development cohort; advancement requires nonzero blend and a selected checkpoint after training step0. Screening is not untouched confirmation or an acceptance guarantee.',
        'memory_scope':'Report logical task/shared checkpoint bytes separately from actual task-plus-resident-merger bytes. Shared prediction backbone excluded.'}
    return report,dataset_means,pd.DataFrame(timing_rows)


def interval(low, high, *, signed=False, precision=3):
    if low is None or high is None:
        return 'not estimated (one dataset)'
    spec = ('+' if signed else '')+'.'+str(precision)+'f'
    return '['+format(low,spec)+', '+format(high,spec)+']'


def markdown(report):
    if report['status'] != 'complete':
        return '# Learned-merger pilot audit\n\nNo scientific summary is released: '+report['reason']+'\n'
    s=report['screening'];lines=['# Learned-merger pilot results','',
        f"Complete audit: {report['audit']['conditions']} conditions, {report['audit']['metric_cells']} metric cells, "
        f"{report['audit']['fresh_artifacts']} fresh-process artifact checks.",
        'This is development evidence on previously inspected tasks. Intervals resample datasets after averaging seeds; no acceptance guarantee follows.', '',
        '**Screening outcome: '+('PASS' if s['screening_passed'] else 'DOES NOT PASS')+'**'+(' (smoke only)' if report['smoke'] else '')+'.','',
        '| Order | State | Learned minus current512 (AUC points) |95% dataset interval | Wins / datasets |',
        '|---|---|---:|---|---:|']
    for key,value in report['quality_comparisons'].items():
        if key.endswith('/learned_minus_current_root_512'):
            o,t,_=key.split('/')
            lines.append(f"| {o} | {t} | {value['mean_delta_points']:+.3f} | {interval(value['ci95_low_points'],value['ci95_high_points'],signed=True)} | {value['wins']}/{value['datasets']} |")
    lines+=['','| Order / state | Median paired root-work / joint cost |95% dataset interval | Maximum paired ratio |',
            '|---|---:|---|---:|']
    for key,value in report['timing_ratios'].items():
        lines.append(f"| {key} | {value['median_paired_ratio']:.5f} | {interval(value['ci95_low_ratio'],value['ci95_high_ratio'],precision=5)} | {value['max_paired_ratio']:.5f} |")
    lines+=['','| Order | State | Arm | Mean AUC | Logical task MiB | Shared merger MiB | Task + resident merger MiB |',
            '|---|---|---|---:|---:|---:|---:|']
    for row in report['arm_means']:
        lines.append(f"| {row['order']} | {row['state']} | {row['arm']} | {row['auc']:.5f} | {row['retained_task_bytes']/2**20:.3f} | {row['shared_merger_bytes']/2**20:.3f} | {row['task_plus_resident_merger_bytes']/2**20:.3f} |")
    lines+=['','Root work covers rebuild or removal through warm ready state. It excludes compilation of a new leaf and is not an end-to-end arrival timer.',
            'All comparator means, contrasts, logical/resident memory fields, and exact gate booleans are retained in the JSON and per-dataset CSVs. The historical checkpoint is exploratory; concatenation has a larger budget.', '',
            '| Gate | Passed |','|---|---|']
    for key,value in s.items():
        if isinstance(value,bool):lines.append(f'| {key} | {value} |')
    lines+=['','Artifacts and source links:','',
            f"- Experiment protocol: [protocol.json]({report['input_directory']}/protocol.json)",
            f"- Raw results: [results.csv]({report['input_directory']}/results.csv)",
            f"- Conditions and complete timer samples: [conditions]({report['input_directory']}/conditions/)",
            f"- Exported states: [artifacts]({report['input_directory']}/artifacts/)",
            f"- Full scoring probabilities: [probabilities]({report['input_directory']}/probabilities/)",
            f"- Fresh-process ledger: [fresh_process_verification.jsonl]({report['input_directory']}/fresh_process_verification.jsonl)",
            '- Per-dataset means: [per_dataset.csv](per_dataset.csv)',
            '- Every paired timing ratio: [paired_timing_ratios.csv](paired_timing_ratios.csv)',
            f"- Analysis source: [analyze_learned_merge_revision.py]({ROOT/'analyze_learned_merge_revision.py'})",'']
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path)
    args=parser.parse_args();directory=args.input_dir.resolve();output=(args.output_dir or directory/'analysis').resolve()
    output.mkdir(parents=True,exist_ok=True)
    try:
        protocol,frame,audited=audit(directory)
        report,per_dataset,timing=analyze(protocol,frame,audited)
        per_dataset.to_csv(output/'per_dataset.csv',index=False)
        timing.to_csv(output/'paired_timing_ratios.csv',index=False)
    except (ValueError,KeyError,FileNotFoundError) as exc:
        report={'status':'incomplete','reason':str(exc),'analyzer_sha256':sha(Path(__file__))}
    report['input_directory']=str(directory)
    atomic_json(report,output/'summary.json')
    (output/'LEARNED_MERGE_RESULTS.md').write_text(markdown(report))
    print(json.dumps({'status':report['status'],'output_directory':str(output),
        'screening':report.get('screening'),'reason':report.get('reason')},indent=2))
    return 0 if report['status']=='complete' else 2


if __name__=='__main__':
    raise SystemExit(main())
