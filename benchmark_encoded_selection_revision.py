#!/usr/bin/env python3
"""New paired encoded-selection versus CE+KL deployment experiment.

CPU preparation: .venv/bin/python benchmark_encoded_selection_revision.py prepare [--smoke]
Coordinated GPU: .venv/bin/python benchmark_encoded_selection_revision.py run [--smoke]
Serving/removal repetitions are a separate saved-artifact pass owned elsewhere.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from benchmark_deployment_revision import scores, select_test
from deployment_memory_revision import CalibrationEncoder, LeafMemory, synchronize
from encoded_selection_revision import (
    ImmutableDeploymentMemory, UnionMemory, UNION_SOURCE, array_sha, initial_indices,
    compile_paired_leaves, union_add, assert_matched_layout, load_pinned_runtime,
    root_state_accounting, union_state_accounting,
)
from frame_preprocessing import processed_cache_dir, read_frame_bundle
from grouped_merge_confirmation_partition import (
    MANIFEST, load_locked_candidates, partition_for_dataset, raw_frame_fingerprint,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/'results/review_revision/encoded_selection'
LOCK = ROOT/'experiments/revision_encoded_selection_2026_09_09/PROTOCOL.md'
SOURCES = {'original': ROOT/'results/review_revision/deployment_combined',
           'natural': ROOT/'results/review_revision/deployment_natural_groups'}
OBJECTIVES = ['encoded_selected', 'compiled_kl']
LEVELS = [128, 256, 512]
SEEDS = [41, 42, 43]
STATES = [('arrival', i, f'arrival_{i}') for i in range(4)]+[('delete_batch0', 4, 'delete_batch0')]
SOURCE_FILES = [Path(__file__), ROOT/'encoded_selection_revision.py',
                ROOT/'deployment_memory_revision.py', ROOT/'benchmark_deployment_revision.py',
                ROOT/'latent_context_runtime.py', ROOT/'frame_preprocessing.py',
                ROOT/'grouped_merge_confirmation_partition.py', UNION_SOURCE]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def relative(path):
    return str(Path(path).relative_to(ROOT))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n'); handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_pickle(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(data, handle, protocol=5)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush(); os.fsync(handle.fileno())


def append_event(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        handle.write(json.dumps(data, allow_nan=False)+'\n')
        handle.flush(); os.fsync(handle.fileno())


def protocol_id(protocol):
    body = {key: value for key, value in protocol.items() if key != 'protocol_id'}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def source_metadata():
    metadata = {cohort: json.loads((path/'deployment_metadata.json').read_text()) for cohort, path in SOURCES.items()}
    require(len(metadata['original']['datasets']) == 8 and len(metadata['natural']['datasets']) == 4, 'Locked cohort size differs')
    for value in metadata.values():
        args = value['arguments']
        require(args['seeds'] == SEEDS and args['levels'] == LEVELS and args['steps'] == 100 and
                args['shards'] == 4 and args['calibration_rows'] == 512 and args['test_cap'] == 2000,
                'Original deployment recipe changed')
        # The benchmark later gained the natural-group branch, but these actual
        # model/encoder/root implementations must match both original records.
        for name in ['deployment_memory_revision.py', 'latent_context_runtime.py', 'frame_preprocessing.py']:
            require(sha(ROOT/name) == value['source_sha256'][name], 'Immutable implementation changed: '+name)
    return metadata


def cache_directory():
    return processed_cache_dir('tabarena_classification', suite='tabarena-v0.1', fold=0,
        max_classes=10, min_train=600, max_train=16000, max_features=100,
        subset=None, split_seed=2027, min_class_count=4)


def partition(bundle, cohort, name, seed, order):
    y = np.asarray(bundle.y_train)
    if cohort == 'natural':
        manifest = load_locked_candidates()
        record = next(item for item in manifest['candidate_records'] if item['dataset'] == name)
        calibration, blocks, quarantine, provenance = partition_for_dataset(
            bundle, record, seed, 'grouped' if order == 'grouped' else 'iid')
    else:
        calibration, pool = train_test_split(np.arange(len(y)), train_size=512, stratify=y, random_state=2027)
        calibration = np.sort(calibration)
        rng = np.random.default_rng(seed)
        arrival = rng.permutation(pool) if order == 'iid' else pool[np.argsort(y[pool]+rng.uniform(0, .5, len(pool)))]
        blocks = list(np.array_split(arrival, 4))
        quarantine = np.asarray([], dtype=np.int64)
        provenance = {'version': 'original-fixed-calibration-partition', 'order': order,
                      'calibration_rng': 2027, 'arrival_rng': seed}
    vocabulary = np.unique(y[calibration])
    require(np.array_equal(vocabulary, np.arange(len(vocabulary))) and np.array_equal(vocabulary, np.unique(y)),
            'Calibration class vocabulary changed')
    require(len(blocks) == 4 and min(map(len, blocks)) >= 512, 'Insufficient or incorrect leaf blocks')
    all_positions = np.concatenate([calibration, quarantine, *blocks])
    require(np.array_equal(np.sort(all_positions), np.arange(len(y))), 'Training positions overlap or omit rows')
    return calibration, blocks, quarantine, provenance


def verify_protocol(protocol, output):
    require(protocol_id(protocol) == protocol['protocol_id'], 'Protocol digest mismatch')
    for name, digest in protocol['source_sha256'].items():
        require(sha(ROOT/name) == digest, 'Source changed after lock: '+name)
        require(sha(output/'source_snapshot'/name) == digest, 'Source snapshot changed: '+name)
    for name, digest in protocol['original_source_files'].items():
        require(sha(ROOT/name) == digest, 'Original evidence changed: '+name)
    require(sha(ROOT/protocol['locked_protocol_file']) == protocol['locked_protocol_sha256'], 'Scope protocol changed')
    checkpoint = protocol['checkpoint']
    require(sha(ROOT/checkpoint['path']) == checkpoint['sha256'], 'TabDPT checkpoint changed')
    for record in protocol['conditions']:
        for field in ['preparation', 'preparation_metadata', 'fixture', 'prequential']:
            require(sha(output/record[field+'_file']) == record[field+'_sha256'], 'Preparation evidence changed: '+field)
        require(sha(ROOT/record['source_cache']) == record['source_cache_sha256'], 'Raw cache changed')
        require(sha(ROOT/record['original_artifact']) == record['original_artifact_sha256'], 'Original memory artifact changed')


def prepare(args, output):
    existing = output/'protocol.json'
    if existing.exists():
        protocol = json.loads(existing.read_text())
        require(protocol['smoke'] == args.smoke, 'Smoke/full output mismatch')
        verify_protocol(protocol, output)
        return protocol
    metadata = source_metadata()
    conditions = []
    for cohort, meta in metadata.items():
        for name, seed, order in itertools.product(meta['datasets'], SEEDS, meta['arguments']['orders']):
            if args.smoke and (name, seed, order) not in [
                ('APSFailure', 41, 'classsorted'), ('students_dropout_and_academic_success', 41, 'grouped')]:
                continue
            conditions.append((cohort, name, seed, order))
    require(len(conditions) == (2 if args.smoke else 72), 'Unexpected condition grid')
    output.mkdir(parents=True, exist_ok=True)
    files = {relative(path): sha(path) for path in SOURCE_FILES}
    for name, digest in files.items():
        destination = output/'source_snapshot'/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists(): require(sha(destination) == digest, 'Source differs from preparation snapshot')
        else: destination.write_bytes((ROOT/name).read_bytes())
    original_sources = {relative(path): sha(path) for source in SOURCES.values()
                        for path in [source/'deployment_metadata.json', source/'deployment_raw.csv', source/'deployment_audit.jsonl']}
    original_sources[relative(MANIFEST)] = sha(MANIFEST)
    checkpoint_manifest = ROOT/'results/review_revision/modern_checkpoint_manifest.json'
    original_sources[relative(checkpoint_manifest)] = sha(checkpoint_manifest)
    checkpoint = next(item for item in json.loads(checkpoint_manifest.read_text())['checkpoints'] if 'TabDPT' in item['workspace_path'])
    require(checkpoint['sha256'] == '06680220fd66c4524051706b98c1c659a674d19d3a766cd0bb276505e99faccd', 'Unexpected TabDPT checkpoint identity')
    require(sha(checkpoint['workspace_path']) == checkpoint['sha256'], 'Pinned checkpoint mismatch')
    records = []
    for cohort, name, seed, order in conditions:
        cache = cache_directory()/(name+'.pkl')
        require(cache.exists(), 'Existing pinned local cache is required; no dataset download permitted')
        bundle = read_frame_bundle(cache)
        calibration, blocks, quarantine, provenance = partition(bundle, cohort, name, seed, order)
        test = select_test(bundle.y_test, 128 if args.smoke else 2000)
        key = f'{name}--s{seed}--{order}'
        arrays = {'calibration': calibration, 'quarantine': quarantine, 'test': test}
        for i, positions in enumerate(blocks):
            initial = initial_indices(np.asarray(bundle.y_train)[positions], 512, seed*10000+i)
            arrays.update({f'shard_{i}': positions, f'initial_{i}': initial, f'initial_global_{i}': positions[initial]})
        preparation = output/'preparation'/(key+'.npz')
        write_npz(preparation, **arrays)
        fixture = output/'fixtures'/(key+'.pkl')
        atomic_pickle(fixture, {'raw_test_frame': bundle.raw_X_test.iloc[test], 'y_test': np.asarray(bundle.y_test)[test]})
        prequential = output/'prequential_fixtures'/(key+'.pkl')
        atomic_pickle(prequential, {i: {'raw_frame': bundle.raw_X_train.iloc[blocks[i+1]], 'y': np.asarray(bundle.y_train)[blocks[i+1]]}
                                   for i in range(3)})
        original_artifact = SOURCES[cohort]/'artifacts'/f'{name}-{order}-{seed}.pkl'
        require(original_artifact.exists(), 'Missing original deployment calibration artifact')
        with original_artifact.open('rb') as handle: original = pickle.load(handle)
        for i in range(1, 4):
            leaf = next(leaf for leaf in original['leaves'] if leaf.leaf_id == f'batch-{i}')
            np.testing.assert_array_equal(leaf.labels.cpu().numpy(), np.asarray(bundle.y_train)[arrays[f'initial_global_{i}']].astype(np.float32))
        prep_meta = output/'preparation'/(key+'.json')
        atomic_json(prep_meta, {'condition_key': key, 'cohort': cohort, 'dataset': name, 'seed': seed, 'order': order,
            'source_cache': relative(cache), 'source_cache_sha256': sha(cache),
            'raw_train_fingerprint': raw_frame_fingerprint(bundle.raw_X_train),
            'raw_test_fingerprint': raw_frame_fingerprint(bundle.raw_X_test),
            'training_labels_sha256': array_sha(bundle.y_train), 'test_labels_sha256': array_sha(bundle.y_test),
            'array_sha256': {name: array_sha(value) for name, value in arrays.items()},
            'partition_provenance': provenance,
            'source_row_position_scope': 'positions address the exact pinned capped raw training/test frames',
            'original_surviving_initial_labels_exact': True})
        records.append({'condition_key': key, 'cohort': cohort, 'dataset': name, 'seed': seed, 'order': order,
            'n_classes': len(np.unique(bundle.y_train)), 'n_test': len(test),
            'source_cache': relative(cache), 'source_cache_sha256': sha(cache),
            'preparation_file': str(preparation.relative_to(output)), 'preparation_sha256': sha(preparation),
            'preparation_metadata_file': str(prep_meta.relative_to(output)), 'preparation_metadata_sha256': sha(prep_meta),
            'fixture_file': str(fixture.relative_to(output)), 'fixture_sha256': sha(fixture),
            'prequential_file': str(prequential.relative_to(output)), 'prequential_sha256': sha(prequential),
            'original_artifact': relative(original_artifact), 'original_artifact_sha256': sha(original_artifact)})
        del bundle, original
    protocol = {'version': 'matched-encoded-selection-deployment-v1', 'smoke': args.smoke,
        'conditions': records, 'expected_conditions': len(records), 'expected_leaves': len(records)*4,
        'expected_quality_rows': len(records)*40, 'objectives': OBJECTIVES, 'levels': LEVELS,
        'steps': 3 if args.smoke else 100, 'learning_rate': .03, 'kl_weight': 1.,
        'test_cap': 128 if args.smoke else 2000, 'seeds': [41] if args.smoke else SEEDS,
        'cohorts': {name: {'datasets': meta['datasets'], 'orders': meta['arguments']['orders']} for name, meta in metadata.items()},
        'source_sha256': files, 'original_source_files': original_sources,
        'locked_protocol_file': relative(LOCK), 'locked_protocol_sha256': sha(LOCK),
        'checkpoint': {'path': relative(Path(checkpoint['workspace_path'])), 'sha256': checkpoint['sha256']},
        'leaf_seed': 'dataset_seed*10000+arrival_index', 'merge_seed': 'dataset_seed',
        'selected_construction': 'standalone full-shard FP32 encode, deterministic ordered selection, compact copy; no teacher/optimizer/shared pool',
        'initialization_assertion': 'independent selected tokens/labels equal actual compiled full-pool initialization exactly',
        'training_precision': 'unchanged TabDPT BF16 transformer/FP32 slots and row encoder',
        'score_convention': 'unchanged deployment scores: float32 exp(log_probs), row normalization, macro evaluable OvR AUC',
        'fit_timing': 'synchronized standalone construction and root/union assembly; exclusive coordinated GPU',
        'calibration': 'exact original fixed encoder reused by both arms; independent CPU refit is a checked timing reference only, excluded from scientific state and update costs',
        'serving_timing': 'separate saved-artifact pass; no repeated serving/removal timing in fitting pass',
        'resume': 'only complete identity-matched conditions are reused; no test-based retry or selection',
        'cpu_threads': 10, 'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__}
    protocol['protocol_id'] = protocol_id(protocol)
    atomic_json(existing, protocol)
    print(f'PREPARED {protocol["protocol_id"]}: {len(records)} conditions; {output}', flush=True)
    return protocol


def finite_scores(lp, labels, n_classes, prefix=''):
    result = scores(lp, labels, n_classes)
    return {prefix+key: (None if not np.isfinite(value) else value) for key, value in result.items()}


def root_reconstruction_audit(memory):
    rebuilt = ImmutableDeploymentMemory(memory.encoder, memory.n_classes, memory.levels, memory.merge_seed)
    for leaf in reversed(list(memory.leaves.values())): rebuilt.add(leaf)
    require(torch.equal(rebuilt.root_tokens, memory.root_tokens), 'Reverse-order root token reconstruction differs')
    require(torch.equal(rebuilt.root_labels, memory.root_labels), 'Reverse-order root label reconstruction differs')
    require(rebuilt.root_lineage == memory.root_lineage, 'Reverse-order root lineage differs')
    return True


def state_evaluation(protocol, output, record, fixture, roots, unions, event, step, state_key, construction, assembly):
    key = record['condition_key']
    artifacts, prediction_arrays, probe_arrays, rows = {}, {}, {}, []
    prediction_arrays['y_test'] = fixture['y_test']
    prequential = fixture['prequential'].get(step) if event == 'arrival' else None
    if prequential is not None: prediction_arrays['y_prequential'] = prequential['y']
    for objective in OBJECTIVES:
        root, union = roots[objective], unions[objective]
        directory = output/'artifacts'/key/state_key
        root_file, union_file = directory/(objective+'.root.pkl'), directory/(objective+'.union.pkl')
        root_bytes, union_bytes = root.export(root_file), union.export(union_file)
        artifacts[objective] = {'root_file': str(root_file.relative_to(output)), 'root_sha256': sha(root_file),
                               'union_file': str(union_file.relative_to(output)), 'union_sha256': sha(union_file)}
        require(root_reconstruction_audit(root), 'Root reconstruction failed')
        contexts = [(f'root{k}', 'root', k) for k in LEVELS]+[('full_union', 'full_union', len(union.tokens))]
        for stem, representation, k in contexts:
            predictor = (lambda frame, root=root, k=k: root.predict(frame, state_evaluation.runtime, k)) if representation == 'root' else (
                lambda frame, union=union: union.predict(frame, state_evaluation.runtime))
            test_lp = predictor(fixture['raw_test_frame'])
            require(torch.isfinite(test_lp).all().item(), 'Nonfinite test predictions')
            metric = finite_scores(test_lp, fixture['y_test'], record['n_classes'])
            require(all(metric[name] is not None for name in ['auc', 'accuracy', 'log_loss']), 'Nonfinite test quality metric')
            full_stem = objective+'_'+stem
            prediction_arrays[full_stem+'_test_log_probs'] = test_lp.detach().float().cpu().numpy()
            probe_arrays[full_stem] = predictor(fixture['raw_test_frame'].iloc[:32]).detach().float().cpu().numpy()
            if prequential is not None:
                preq_lp = predictor(prequential['raw_frame'])
                require(torch.isfinite(preq_lp).all().item(), 'Nonfinite prequential predictions')
                metric.update(finite_scores(preq_lp, prequential['y'], record['n_classes'], prefix='prequential_'))
                prediction_arrays[full_stem+'_prequential_log_probs'] = preq_lp.detach().float().cpu().numpy()
            state = root_state_accounting(root, k) if representation == 'root' else union_state_accounting(union)
            state['serialized_artifact_bytes'] = root_bytes if representation == 'root' else union_bytes
            raw_to_leaf = construction[objective]['construction_seconds'] if event == 'arrival' else 0.
            assembly_seconds = assembly[objective][representation]
            rows.append({'protocol_id': protocol['protocol_id'], 'condition_key': key, 'cohort': record['cohort'],
                'dataset': record['dataset'], 'seed': record['seed'], 'order': record['order'],
                'event': event, 'step': step, 'state_key': state_key, 'objective': objective,
                'n_classes': record['n_classes'], 'n_test': record['n_test'], 'n_calibration': 512,
                'representation': representation, 'k': k, **metric, **state,
                'leaf_construction_seconds': raw_to_leaf, 'assembly_seconds': assembly_seconds,
                'update_seconds': raw_to_leaf+assembly_seconds, 'timing_status': 'single synchronized preparation pass; fresh repeated serving/removal measured separately'})
    if step == 0 and event == 'arrival':
        for objective in OBJECTIVES:
            require(np.array_equal(probe_arrays[objective+'_root512'], probe_arrays[objective+'_full_union']),
                    'First-arrival root512 and full union predictions differ')
    prediction = output/'predictions'/key/(state_key+'.npz')
    probe = output/'probes'/key/(state_key+'.npz')
    write_npz(prediction, **prediction_arrays); write_npz(probe, **probe_arrays)
    return {'state_key': state_key, 'event': event, 'step': step,
        'live_leaf_ids': sorted(roots['encoded_selected'].leaves),
        'layout_audit': assert_matched_layout(roots, unions), 'artifacts': artifacts,
        'probe_file': str(probe.relative_to(output)), 'probe_sha256': sha(probe),
        'prediction_file': str(prediction.relative_to(output)), 'prediction_sha256': sha(prediction), 'rows': rows}


def run_condition(protocol, output, record, runtime):
    key, seed = record['condition_key'], record['seed']
    bundle = read_frame_bundle(ROOT/record['source_cache'])
    with np.load(output/record['preparation_file']) as saved: arrays = {name: saved[name].copy() for name in saved.files}
    with (output/record['fixture_file']).open('rb') as handle: fixture = pickle.load(handle)
    with (output/record['prequential_file']).open('rb') as handle: fixture['prequential'] = pickle.load(handle)
    runtime._deployment_n_classes = record['n_classes']
    synchronize(runtime.device); start = time.perf_counter()
    encoder = CalibrationEncoder.fit(bundle.raw_X_train.iloc[arrays['calibration']], runtime)
    synchronize(runtime.device); calibration_seconds = time.perf_counter()-start
    with (ROOT/record['original_artifact']).open('rb') as handle: old = pickle.load(handle)
    check_frame = bundle.raw_X_train.iloc[arrays['calibration']]
    np.testing.assert_array_equal(encoder.normalized(check_frame), old['encoder'].normalized(check_frame))
    refit_serialization_equal = pickle.dumps(encoder, protocol=5) == pickle.dumps(old['encoder'], protocol=5)
    encoder = old['encoder']  # Exact fixed calibration state; refit cost was measured separately.
    encoder_sha256 = hashlib.sha256(pickle.dumps(encoder, protocol=5)).hexdigest()
    del old
    roots = {arm: ImmutableDeploymentMemory(encoder, record['n_classes'], LEVELS, merge_seed=seed) for arm in OBJECTIVES}
    unions = {arm: None for arm in OBJECTIVES}
    leaf_records, states, fingerprints = [], [], {arm: {} for arm in OBJECTIVES}
    state_evaluation.runtime = runtime
    for step in range(4):
        positions = arrays[f'shard_{step}']; leaf_id = f'batch-{step}'
        leaves, initial, construction, provenance = compile_paired_leaves(
            runtime, encoder, bundle.raw_X_train.iloc[positions], np.asarray(bundle.y_train)[positions],
            leaf_id=leaf_id, seed=seed*10000+step, levels=LEVELS, steps=protocol['steps'])
        np.testing.assert_array_equal(initial, arrays[f'initial_{step}'])
        leaf_dir = output/'leaves'/key
        initial_file = leaf_dir/(leaf_id+'.initial.npz')
        write_npz(initial_file, local_positions=initial, global_positions=positions[initial],
                  tokens=leaves['encoded_selected'].tokens.cpu().numpy(), labels=leaves['encoded_selected'].labels.cpu().numpy())
        leaf_record = {'leaf_id': leaf_id, 'leaf_index': step, 'initial_file': str(initial_file.relative_to(output)),
                       'initial_sha256': sha(initial_file), 'provenance': provenance, 'construction': construction}
        assembly = {}
        for arm in OBJECTIVES:
            leaf_file = leaf_dir/(leaf_id+'.'+arm+'.pkl')
            atomic_pickle(leaf_file, leaves[arm].cpu_copy())
            prefix = 'selected' if arm == 'encoded_selected' else 'compiled'
            leaf_record[prefix+'_leaf_file'] = str(leaf_file.relative_to(output))
            leaf_record[prefix+'_leaf_sha256'] = sha(leaf_file)
            root_seconds = roots[arm].add(leaves[arm])
            unions[arm], union_seconds = union_add(unions[arm], leaves[arm], encoder=encoder,
                n_classes=record['n_classes'], provenance={'protocol_id': protocol['protocol_id'], 'objective': arm, 'condition_key': key})
            assembly[arm] = {'root': root_seconds, 'full_union': union_seconds}
            fingerprints[arm][leaf_id] = leaves[arm].fingerprint()
        leaf_records.append(leaf_record)
        states.append(state_evaluation(protocol, output, record, fixture, roots, unions,
                                       'arrival', step, f'arrival_{step}', construction, assembly))
        print(f'OK {key} arrival {step}; {len(leaf_records)} paired leaves', flush=True)
    assembly = {}
    for arm in OBJECTIVES:
        root_seconds = roots[arm].delete('batch-0'); union_seconds = unions[arm].delete('batch-0')
        assembly[arm] = {'root': root_seconds, 'full_union': union_seconds}
        require('batch-0' not in roots[arm].leaves and all(name != 'batch-0' for name, _ in roots[arm].root_lineage), 'Deleted root leaf remains')
        require(all(shard['leaf_id'] != 'batch-0' for shard in unions[arm].shards), 'Deleted union leaf remains')
        surviving = {name: leaf.fingerprint() for name, leaf in roots[arm].leaves.items()}
        require(surviving == {name: value for name, value in fingerprints[arm].items() if name != 'batch-0'}, 'Surviving root leaves changed')
        require(unions[arm].fingerprints() == surviving, 'Surviving union leaves changed')
    states.append(state_evaluation(protocol, output, record, fixture, roots, unions,
                                   'delete_batch0', 4, 'delete_batch0', {}, assembly))
    result = {**record, 'protocol_id': protocol['protocol_id'], 'condition_complete': True,
        'calibration_refit_reference_seconds': calibration_seconds, 'calibration_matches_original_encoder': True,
        'calibration_state_source': 'original_saved_encoder',
        'calibration_refit_used_for_scientific_state': False,
        'calibration_refit_excluded_from_update_cost': True,
        'calibration_refit_normalized_calibration_exact': True,
        'calibration_encoder_source': record['original_artifact'], 'calibration_encoder_sha256': encoder_sha256,
        'calibration_refit_serialization_equal': refit_serialization_equal,
        'leaf_records': leaf_records, 'states': states,
        'deletion_audit': {'deleted_leaf_absent': True, 'surviving_leaf_fingerprints_unchanged': True,
                           'reverse_root_tokens_labels_lineage_equal': True,
                           'scope': 'structural whole-shard removal conditional on fixed nondeletable calibration'},
        'rows': [row for state in states for row in state['rows']]}
    return result


def validate_completed(condition, protocol, output):
    require(condition.get('condition_complete') is True and condition['protocol_id'] == protocol['protocol_id'], 'Invalid completed condition')
    require(len(condition['leaf_records']) == 4 and len(condition['states']) == 5 and len(condition['rows']) == 40, 'Incomplete condition grid')
    expected = {(event, step, arm, rep, k) for event, step, state in STATES for arm in OBJECTIVES
                for rep, k in [('root', k) for k in LEVELS]+[('full_union', (step+1)*512 if event == 'arrival' else 1536)]}
    observed = [(row['event'], row['step'], row['objective'], row['representation'], row['k']) for row in condition['rows']]
    require(len(set(observed)) == 40 and set(observed) == expected, 'Condition result grid mismatch')
    for leaf in condition['leaf_records']:
        for field in ['initial', 'selected_leaf', 'compiled_leaf']:
            require(sha(output/leaf[field+'_file']) == leaf[field+'_sha256'], 'Completed leaf artifact changed')
    for state in condition['states']:
        for field in ['probe', 'prediction']:
            require(sha(output/state[field+'_file']) == state[field+'_sha256'], 'Completed prediction artifact changed')
        for artifact in state['artifacts'].values():
            for field in ['root', 'union']:
                require(sha(output/artifact[field+'_file']) == artifact[field+'_sha256'], 'Completed serving artifact changed')


def write_ledger(output, conditions):
    rows = [row for condition in conditions for row in condition['rows']]
    if not rows: return
    path = output/'results.csv'; temporary = path.with_suffix('.csv.tmp')
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader(); writer.writerows(rows)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=['prepare', 'run'])
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--output-dir', type=Path)
    args = ap.parse_args()
    output = args.output_dir.resolve() if args.output_dir else OUTPUT/('smoke' if args.smoke else 'primary')
    torch.set_num_threads(10)
    protocol = prepare(args, output)
    if args.command == 'prepare': return 0
    verify_protocol(protocol, output)
    run_info = {'started_unix': time.time(), 'pid': os.getpid(), 'torch': torch.__version__,
                'numpy': np.__version__, 'cpu_threads': torch.get_num_threads(),
                'nvidia_before': subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout,
                'python': sys.version, 'protocol_id': protocol['protocol_id']}
    append_event(output/'execution_events.jsonl', run_info)
    runtime = load_pinned_runtime(ROOT/protocol['checkpoint']['path'], protocol['checkpoint']['sha256'])
    append_event(output/'execution_events.jsonl', {'actual_loaded_checkpoint': runtime._encoded_selection_checkpoint, 'protocol_id': protocol['protocol_id']})
    require(all(not p.requires_grad for p in runtime.model.parameters()), 'Backbone is not frozen')
    completed = []
    try:
        for record in protocol['conditions']:
            destination = output/'conditions'/(record['condition_key']+'.json')
            if destination.exists():
                condition = json.loads(destination.read_text()); validate_completed(condition, protocol, output)
            else:
                condition = run_condition(protocol, output, record, runtime)
                validate_completed(condition, protocol, output)
                atomic_json(destination, condition)
            completed.append(condition); write_ledger(output, completed)
            print(f'COMPLETE CONDITION {len(completed)}/{protocol["expected_conditions"]}: {record["condition_key"]}', flush=True)
            gc.collect(); torch.cuda.empty_cache()
    except Exception as exc:
        append_event(output/'errors.jsonl', {'condition': record['condition_key'], 'error': repr(exc), 'traceback': traceback.format_exc()})
        raise
    verify_protocol(protocol, output)
    require(len(completed) == protocol['expected_conditions'], 'Incomplete campaign')
    require(sum(len(item['rows']) for item in completed) == protocol['expected_quality_rows'], 'Incomplete quality grid')
    atomic_json(output/'completion.json', {'complete': True, 'protocol_id': protocol['protocol_id'],
        'conditions': len(completed), 'compiled_leaves': len(completed)*4,
        'quality_rows': sum(len(item['rows']) for item in completed), 'source_immutability_verified': True,
        'results_sha256': sha(output/'results.csv'), 'conditions_sha256': {
            record['condition_key']: sha(output/'conditions'/(record['condition_key']+'.json')) for record in protocol['conditions']}})
    print(f'COMPLETE {protocol["expected_quality_rows"]} quality cells; {output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
