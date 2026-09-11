#!/usr/bin/env python3
"""Fixed K=512 learned-root pilot on immutable corrected deployment leaves.

The eight previously inspected tasks are development evidence. The revised
checkpoint and blend must be selected on synthetic validation before this run.
Fresh joint references are fitted once, never selected for matching old scores.
Timing runs require an otherwise idle GPU; root work is not total arrival cost.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from benchmark_deployment_revision import measure, scores, select_test
from deployment_memory_revision import (
    DeploymentMemory, compile_leaf, ordered_stratified_indices, synchronize, tensor_bytes,
)
from latent_context_runtime import TabDPTLatentRuntime
from learned_deployment_memory_bf16_revision import BF16LearnedDeploymentMemory as LearnedDeploymentMemory
from slot_compiler import load_compiler
from sparse_context_runtime import SparseContextServer
from tabarena_suite import build_tabarena_datasets

ROOT = Path(__file__).resolve().parent
STATES = ('fourth_arrival', 'after_removal')
ARMS = ('current_root_512', 'learned_root_512', 'historical_checkpoint_flat512',
        'selected_rows_512', 'joint_recompile_512', 'cached_full_context',
        'concatenated_leaves')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def frame_fingerprint(frame, y):
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    h.update(json.dumps(list(map(str, frame.columns))).encode())
    h.update(np.asarray(y).tobytes())
    return h.hexdigest()


def key(name, seed, order):
    return f'{name}--s{seed}--{order}'


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--beta', type=float, required=True)
    p.add_argument('--selection', type=Path, required=True)
    p.add_argument('--legacy-checkpoint', type=Path, default=ROOT/'results/merge_operator_v2.pt')
    p.add_argument('--source-dir', type=Path, default=ROOT/'results/review_revision/merge_diagnostic')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--timing-repeats', type=int, default=5)
    p.add_argument('--smoke', action='store_true')
    return p.parse_args()


def timed(call, repeats):
    call()
    values = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        call()
        synchronize()
        values.append(time.perf_counter()-start)
    return {'median_seconds': float(np.median(values)), 'samples_seconds': values}


def new_base(source, leaves):
    result = DeploymentMemory(source.encoder, source.n_classes,
                              source.levels, source.merge_seed)
    result.leaves = dict(leaves)
    result.rebuild()
    return result


def new_learned(source, leaves, compiler, checkpoint, beta, backbone_sha):
    result = LearnedDeploymentMemory(source.encoder, source.n_classes, compiler,
        source.levels, source.merge_seed, beta=beta, checkpoint_path=checkpoint,
        backbone_identity=backbone_sha)
    result.leaves = dict(leaves)
    result.rebuild()
    return result


def run_condition(args, protocol, runtime, bundle, name, seed, order, compiler, legacy):
    source_key = key(name, seed, order)
    condition_path = args.source_dir/'conditions'/f'{source_key}.json'
    if sha(condition_path) != protocol['input_condition_manifests'][source_key]:
        raise AssertionError('Changed source condition manifest')
    condition = json.loads(condition_path.read_text())
    if (not condition['condition_complete'] or condition['protocol_id'] != protocol['source_protocol']['protocol_id']
            or condition['condition_key'] != source_key):
        raise AssertionError('Source condition identity/completeness mismatch')
    source_path = args.source_dir/'artifacts'/f'{source_key}.pkl'
    if sha(source_path) != protocol['input_artifacts'][source_key]:
        raise AssertionError('Changed source artifact')
    source = DeploymentMemory.load(source_path, runtime.device)
    if set(source.leaves) != {f'batch-{i}' for i in range(4)} or tuple(source.levels) != (128,256,512):
        raise AssertionError('Source artifact leaf/prefix grid differs')
    if source.n_classes != condition['rows'][0]['n_classes']:
        raise AssertionError('Source class vocabulary differs')
    original_fingerprints = {k: v.fingerprint() for k, v in source.leaves.items()}
    if original_fingerprints != {v['leaf_id']: v['leaf_fingerprint'] for v in condition['leaves']}:
        raise AssertionError('Leaf identity differs from source manifest')
    config = protocol['source_protocol']['deployment_protocol']['arguments']
    y = bundle.y_train
    calibration, pool = train_test_split(np.arange(len(y)), train_size=512,
                                         stratify=y, random_state=2027)
    calibration = np.sort(calibration)
    if hashlib.sha256(calibration.tobytes()).hexdigest() != condition['rows'][0]['calibration_sha256']:
        raise AssertionError('Calibration indices differ')
    rng = np.random.default_rng(seed)
    arrival = (rng.permutation(pool) if order == 'iid' else
               pool[np.argsort(y[pool] + rng.uniform(0, .5, len(pool)))])
    batches = np.array_split(arrival, 4)
    for i, batch in enumerate(batches):
        record = next(r for r in condition['leaves'] if r['leaf_id'] == f'batch-{i}')
        if hashlib.sha256(batch.tobytes()).hexdigest() != record['split_sha256']:
            raise AssertionError('Shard indices differ from saved leaves')
    test_indices = select_test(bundle.y_test, config['test_cap'])
    test_frame = bundle.raw_X_test.iloc[test_indices]
    y_test = bundle.y_test[test_indices]
    query = source.encoder.encode(test_frame, runtime)
    runtime._deployment_n_classes = source.n_classes
    n_classes = source.n_classes
    backbone_sha = protocol['backbone_sha256']
    rows, checks, probability_arrays = [], [], {'y_test': y_test}
    for state in STATES:
        retained_ids = sorted(source.leaves)
        if state == 'after_removal':
            retained_ids.remove('batch-0')
        leaves = {leaf_id: source.leaves[leaf_id] for leaf_id in retained_ids}
        base = new_base(source, leaves)
        learned = new_learned(source, leaves, compiler, args.checkpoint, args.beta, backbone_sha)
        old = new_learned(source, leaves, legacy, args.legacy_checkpoint, 1., backbone_sha)
        zero = new_learned(source, leaves, compiler, args.checkpoint, 0., backbone_sha)
        if not torch.equal(base.root_tokens, zero.root_tokens) or not torch.equal(base.root_labels, zero.root_labels):
            raise AssertionError('Blend-zero root must exactly match the current selection')
        del zero
        root_rebuild = {arm: timed(memory.rebuild, args.timing_repeats)
                       for arm, memory in [('current_root_512', base), ('learned_root_512', learned),
                                           ('historical_checkpoint_flat512', old)]}
        deletion_times = {}
        if state == 'after_removal':
            for arm, memory in [('current_root_512', base), ('learned_root_512', learned),
                                ('historical_checkpoint_flat512', old)]:
                values = []
                for _ in range(args.timing_repeats + 1):
                    memory.leaves = dict(source.leaves)
                    memory.rebuild()
                    elapsed = memory.delete('batch-0')
                    values.append(elapsed)
                deletion_times[arm] = {'median_seconds': float(np.median(values[1:])),
                                       'samples_seconds': values[1:]}
        fresh = new_learned(source, dict(reversed(list(leaves.items()))), compiler,
                            args.checkpoint, args.beta, backbone_sha)
        if (not torch.equal(fresh.root_tokens, learned.root_tokens) or
                not torch.equal(fresh.root_labels, learned.root_labels) or
                fresh.root_lineage != learned.root_lineage):
            raise AssertionError('Root differs from fresh reverse-order survivor reconstruction')
        del fresh
        current_root_scores = scores(runtime.forward_tokens(base.root_tokens, base.root_labels,
                                                              query, n_classes), y_test, n_classes)
        source_root_score_error = None
        if state == 'fourth_arrival':
            prior = next(r for r in condition['rows'] if r['arm'] == 'merged_root_512')
            source_root_score_error = max(abs(current_root_scores[m]-prior[m])
                                          for m in ('auc', 'accuracy', 'log_loss'))
            if source_root_score_error > 1e-6:
                raise AssertionError(f'Saved-root metric replay failed: {source_root_score_error}')

        retained = np.concatenate([batches[int(leaf_id.split('-')[-1])] for leaf_id in retained_ids])
        raw_retained = bundle.raw_X_train.iloc[retained]
        retained_y = y[retained]
        retained_raw_bytes = len(pickle.dumps(raw_retained, protocol=5)) + retained_y.nbytes
        selected_indices = ordered_stratified_indices(retained_y, 512, seed)
        selected_tokens = source.encoder.encode(raw_retained.iloc[selected_indices], runtime)
        selected_labels = torch.as_tensor(retained_y[selected_indices], dtype=torch.float32,
                                          device=runtime.device)
        # Joint fitting is not timed concurrently with any other GPU job. Its
        # entire encode/teacher/100-step compile is measured by compile_leaf.
        joint, joint_stats = compile_leaf(runtime, source.encoder, raw_retained, retained_y,
            leaf_id='joint', seed=seed*10000+(9003 if state == 'fourth_arrival' else 9999),
            levels=tuple(source.levels), steps=config['steps'])
        full_tokens = source.encoder.encode(raw_retained, runtime)
        full_labels = torch.as_tensor(retained_y, dtype=torch.float32, device=runtime.device)
        server = SparseContextServer(runtime)
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            server.build_cache(full_tokens, full_labels)
        union_tokens = torch.cat([leaves[k].tokens for k in sorted(leaves)])
        union_labels = torch.cat([leaves[k].labels for k in sorted(leaves)])

        def token_predict(tokens, labels, frame):
            return runtime.forward_tokens(tokens, labels, source.encoder.encode(frame, runtime), n_classes)

        def full_predict(frame):
            encoded = source.encoder.encode(frame, runtime)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                return server.query_forward(encoded, n_classes)[0].float()

        predictions = {
            'current_root_512': lambda frame: base.predict(frame, runtime, 512),
            'learned_root_512': lambda frame: learned.predict(frame, runtime, 512),
            'historical_checkpoint_flat512': lambda frame: old.predict(frame, runtime, 512),
            'selected_rows_512': lambda frame: token_predict(selected_tokens, selected_labels, frame),
            'joint_recompile_512': lambda frame: token_predict(joint.tokens, joint.labels, frame),
            'cached_full_context': full_predict,
            'concatenated_leaves': lambda frame: token_predict(union_tokens, union_labels, frame),
        }
        for arm in ARMS:
            lp = predictions[arm](test_frame)
            metrics = scores(lp, y_test, n_classes)
            if not all(np.isfinite(metrics[m]) for m in ('auc', 'accuracy', 'log_loss')):
                raise AssertionError(f'Nonfinite {arm} metrics')
            # Preserve exactly the probability array consumed by scores().
            p = lp.detach().float().cpu().exp().numpy()
            p /= p.sum(axis=1, keepdims=True)
            probability_arrays[f'{state}__{arm}'] = p
            metrics.update(measure(predictions[arm], test_frame, args.timing_repeats))
            state_accounting = ({'current_root_512': base, 'learned_root_512': learned,
                                 'historical_checkpoint_flat512': old}[arm].state_accounting()
                                if arm in root_rebuild else {})
            if arm == 'selected_rows_512':
                context_bytes = tensor_bytes(selected_tokens)+tensor_bytes(selected_labels)
            elif arm == 'joint_recompile_512':
                context_bytes = tensor_bytes(joint.tokens)+tensor_bytes(joint.labels)
            elif arm == 'cached_full_context':
                context_bytes = server.cache_bytes()+tensor_bytes(full_tokens)+tensor_bytes(full_labels)
            elif arm == 'concatenated_leaves':
                context_bytes = tensor_bytes(union_tokens)+tensor_bytes(union_labels)
            else:
                context_bytes = state_accounting['root_tensor_bytes']
            raw_bytes = retained_raw_bytes if arm in ('selected_rows_512','joint_recompile_512','cached_full_context') else 0
            task_bytes = (state_accounting['retained_tensor_and_preprocessing_bytes'] if state_accounting else
                          context_bytes+source.encoder.state_bytes+raw_bytes)
            context_k = (len(union_tokens) if arm == 'concatenated_leaves' else
                         len(full_tokens) if arm == 'cached_full_context' else 512)
            row = {'dataset': name, 'fold': 0, 'seed': seed, 'order': order, 'state': state,
                'arm': arm, 'k': context_k, 'n_test': len(y_test), 'n_classes': n_classes,
                'n_retained_rows': len(retained), 'n_leaves': len(leaves), 'protocol_id': protocol['protocol_id'],
                'rebuild_seconds': root_rebuild.get(arm, {}).get('median_seconds'),
                'removal_seconds': deletion_times.get(arm, {}).get('median_seconds'),
                'joint_compile_seconds': joint_stats['compile_seconds'] if arm == 'joint_recompile_512' else None,
                'retained_task_bytes': task_bytes, 'retained_raw_bytes': raw_bytes,
                'serving_context_bytes': context_bytes,
                'shared_merger_bytes': state_accounting.get('shared_merger_tensor_bytes', 0),
                'resident_merger_instance_bytes': state_accounting.get('shared_merger_tensor_bytes', 0),
                'task_plus_resident_merger_bytes': task_bytes+state_accounting.get('shared_merger_tensor_bytes', 0),
                **metrics}
            rows.append(row)

        artifact_path = args.output_dir/'artifacts'/f'{source_key}--{state}.pkl'
        learned.export(artifact_path)
        probe_frame = test_frame.iloc[:32]
        probe = {k: learned.predict(probe_frame, runtime, k).detach().cpu().numpy()
                 for k in source.levels}
        with artifact_path.with_suffix('.probe.pkl').open('wb') as f:
            pickle.dump({'raw_test_frame': probe_frame, 'expected_log_probs': probe,
                         'state': state, 'expected_leaf_ids': retained_ids}, f, protocol=5)
        loaded = LearnedDeploymentMemory.load(artifact_path, runtime.device,
                   merger_path=args.checkpoint, expected_backbone_identity=backbone_sha)
        errors = {str(k): float(np.max(np.abs(loaded.predict(probe_frame, runtime, k)
                                            .cpu().numpy()-probe[k]))) for k in source.levels}
        if max(errors.values()) > 1e-6:
            raise AssertionError(f'Export inference drift: {errors}')
        remaining_fingerprints = {k: v.fingerprint() for k, v in learned.leaves.items()}
        if remaining_fingerprints != {k: original_fingerprints[k] for k in retained_ids}:
            raise AssertionError('Learning/merging altered an immutable leaf')
        checks.append({'state': state, 'artifact': str(artifact_path), 'artifact_sha256': sha(artifact_path),
                       'probe_sha256': sha(artifact_path.with_suffix('.probe.pkl')),
                       'expected_leaf_ids': retained_ids, 'leaf_fingerprints': remaining_fingerprints,
                       'reload_errors': errors, 'source_root_score_error': source_root_score_error,
                       'root_rebuild_timings': root_rebuild, 'removal_timings': deletion_times,
                       'joint_compile': joint_stats, 'learned_state_accounting': learned.state_accounting(),
                       'fresh_survivor_reconstruction_exact': True,
                       'blend_zero_identity_exact': True, 'leaves_unchanged': True})
        del base, learned, old, loaded, joint, server, full_tokens, full_labels, union_tokens, union_labels
        predictions.clear()
        gc.collect()
        torch.cuda.empty_cache()
    if original_fingerprints != {k: v.fingerprint() for k, v in source.leaves.items()}:
        raise AssertionError('Source leaves changed')
    probability_path = args.output_dir/'probabilities'/f'{source_key}.npz'
    np.savez_compressed(probability_path, **probability_arrays)
    return {'condition_key': source_key, 'dataset': name, 'seed': seed, 'order': order,
            'protocol_id': protocol['protocol_id'], 'complete': True, 'rows': rows, 'checks': checks,
            'source_artifact': str(source_path), 'source_artifact_sha256': sha(source_path),
            'source_condition': str(condition_path), 'source_condition_sha256': sha(condition_path),
            'source_leaf_fingerprints': original_fingerprints,
            'probability_artifact': str(probability_path), 'probability_sha256': sha(probability_path)}


def main():
    args = parse_args()
    if not 0 <= args.beta <= 1 or args.timing_repeats < 3:
        raise ValueError('Require beta in [0,1] and at least three timing repeats')
    selection = json.loads(args.selection.read_text())
    if selection['checkpoint_sha256'] != sha(args.checkpoint) or float(selection['beta']) != args.beta:
        raise ValueError('Checkpoint/blend must equal the recorded synthetic validation selection')
    training_protocol_path = args.selection.parent/'training_protocol.json'
    training_completion_path = args.selection.parent/'training_completion.json'
    training_protocol = json.loads(training_protocol_path.read_text())
    training_completion = json.loads(training_completion_path.read_text())
    if (not training_completion['complete'] or
            training_completion['selected_checkpoint_sha256'] != sha(args.checkpoint)):
        raise ValueError('Require complete synthetic training with the selected checkpoint')
    if training_protocol['protocol_id'] != selection['protocol_id']:
        raise ValueError('Selection and synthetic training protocols disagree')
    if not args.smoke and training_protocol['config']['smoke']:
        raise ValueError('A smoke checkpoint cannot supply a scientific pilot')
    for name, expected in training_protocol['source_sha256'].items():
        if sha(ROOT/name) != expected:
            raise AssertionError('Locked merger training source changed: '+name)
    for sub in ('conditions', 'artifacts', 'probabilities'):
        (args.output_dir/sub).mkdir(parents=True, exist_ok=True)
    source_protocol = json.loads((args.source_dir/'protocol.json').read_text())
    source_summary = json.loads((args.source_dir/'summary.json').read_text())
    expected_source_names = {'APSFailure','Amazon_employee_access','Bank_Customer_Churn','Diabetes130US',
        'E-CommereShippingData','GiveMeSomeCredit','HR_Analytics_Job_Change_of_Data_Scientis','NATICUSdroid'}
    if (source_protocol['smoke'] or set(source_protocol['datasets']) != expected_source_names or
            source_protocol['seeds'] != [41,42,43] or set(source_protocol['orders']) != {'iid','classsorted'} or
            source_summary['protocol_id'] != source_protocol['protocol_id'] or
            not source_summary['protocol_complete'] or not source_summary['fresh_process_verification_complete'] or
            source_summary['observed_conditions'] != 48 or source_summary['observed_rows'] != 240):
        raise AssertionError('Require the complete verified original48-condition merge source')
    names = source_protocol['datasets'][:1] if args.smoke else source_protocol['datasets']
    seeds = [41] if args.smoke else source_protocol['seeds']
    orders = ['iid'] if args.smoke else source_protocol['orders']
    cohort = list(itertools.product(names, seeds, orders))
    for name, expected in source_protocol['source_sha256'].items():
        if sha(ROOT/name) != expected:
            raise AssertionError(f'Frozen upstream source changed: {name}')
    datasets = build_tabarena_datasets(subset=names, verbose=False)
    if set(datasets) != set(names):
        raise AssertionError('Incomplete dataset cohort')
    checkpoint_manifest = json.loads((ROOT/'results/review_revision/modern_checkpoint_manifest.json').read_text())
    candidates = [r for r in checkpoint_manifest['checkpoints'] if Path(r['workspace_path']).name == 'tabdpt1_2.safetensors']
    if len(candidates) != 1:
        raise ValueError('Require one pinned TabDPT checkpoint')
    backbone_path = Path(candidates[0]['workspace_path'])
    if sha(backbone_path) != candidates[0]['sha256']:
        raise AssertionError('Backbone checkpoint changed')
    for name, expected in checkpoint_manifest['library_sources'].items():
        if sha(ROOT/name) != expected:
            raise AssertionError('Frozen upstream library changed: '+name)
    source_files = ['benchmark_learned_merge_revision.py', 'learned_deployment_memory_revision.py',
        'learned_deployment_memory_bf16_revision.py',
        'slot_compiler.py', 'deployment_memory_revision.py', 'benchmark_deployment_revision.py',
        'latent_context_runtime.py', 'sparse_context_runtime.py', 'frame_preprocessing.py', 'tabarena_suite.py']
    protocol = {'version': 'synthetic_selected_flat_learned_merger_pilot_v1', 'smoke': args.smoke,
        'datasets': names, 'seeds': seeds, 'orders': orders, 'states': list(STATES), 'arms': list(ARMS),
        'primary_k': 512, 'merger_precision': 'cuda_bfloat16_rebuild_cpu_full_precision_v1',
        'expected_conditions': len(cohort), 'expected_rows': len(cohort)*len(STATES)*len(ARMS),
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': sha(args.checkpoint),
        'beta': args.beta, 'selection': str(args.selection.resolve()), 'selection_sha256': sha(args.selection),
        'synthetic_training_protocol_sha256': sha(training_protocol_path),
        'synthetic_training_completion_sha256': sha(training_completion_path),
        'selection_record': selection,
        'legacy_checkpoint': str(args.legacy_checkpoint.resolve()), 'legacy_checkpoint_sha256': sha(args.legacy_checkpoint),
        'legacy_scope': 'Frozen historical checkpoint applied once to the same canonical flat union/init; exploratory, not a reproduction of its old pairwise serving pipeline.',
        'backbone_sha256': sha(backbone_path), 'checkpoint_manifest': checkpoint_manifest,
        'source_protocol': source_protocol, 'source_csv_sha256': sha(args.source_dir/'results.csv'),
        'source_evidence_sha256': {n: sha(args.source_dir/n) for n in ['protocol.json','summary.json','fresh_process_verification.jsonl']},
        'source_sha256': {name: sha(ROOT/name) for name in source_files},
        'input_artifacts': {key(d,s,o): sha(args.source_dir/'artifacts'/f'{key(d,s,o)}.pkl') for d,s,o in cohort},
        'input_condition_manifests': {key(d,s,o): sha(args.source_dir/'conditions'/f'{key(d,s,o)}.json') for d,s,o in cohort},
        'data_fingerprints': {name: {'train': frame_fingerprint(b.raw_X_train, b.y_train),
                                     'test': frame_fingerprint(b.raw_X_test, b.y_test)} for name,b in datasets.items()},
        'timing_repeats': args.timing_repeats, 'timing_scope': 'isolated GPU; warm raw-query serving and full root rebuild/removal; no end-to-end arrival timing from reused leaves',
        'statistical_scope': 'Previously inspected development tasks; pair seeds then average within datasets; unadjusted dataset-bootstrap intervals.',
        'screening': {'selected_checkpoint_must_have_training_steps': True,
                      'classsorted_arrival_min_gain_points': 1., 'classsorted_arrival_ci_lower_above': 0.,
                      'iid_ci_lower_margin_points': -1., 'classsorted_removal_min_gain_points': 0.,
                      'median_root_work_to_joint_compile_max_ratio': .1},
        'state_accounting_scope': 'Task state plus logical shared-checkpoint storage reported separately; the current wrapper owns one physical compiler copy per loaded memory, also included in task_plus_resident_merger_bytes. No claim of resident weight sharing across task objects.',
        'torch': torch.__version__, 'cuda': torch.version.cuda}
    protocol['protocol_id'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    path = args.output_dir/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError('Changed pilot protocol: use a fresh output directory')
    atomic_json(protocol, path)
    runtime = TabDPTLatentRuntime()
    compiler, _ = load_compiler(args.checkpoint, runtime.device)
    legacy, _ = load_compiler(args.legacy_checkpoint, runtime.device)
    compiler.eval().requires_grad_(False)
    legacy.eval().requires_grad_(False)
    if any(p.requires_grad for p in runtime.model.parameters()):
        raise AssertionError('Prediction backbone must remain frozen')
    completed, errors = [], 0
    for name, seed, order in cohort:
        condition_path = args.output_dir/'conditions'/f'{key(name,seed,order)}.json'
        if condition_path.exists():
            record = json.loads(condition_path.read_text())
            if record.get('complete') and record.get('protocol_id') == protocol['protocol_id']:
                if (sha(record['probability_artifact']) != record['probability_sha256'] or
                    any(sha(c['artifact']) != c['artifact_sha256'] or
                        sha(Path(c['artifact']).with_suffix('.probe.pkl')) != c['probe_sha256'] for c in record['checks'])):
                    raise AssertionError('Resumed artifact hash mismatch')
                completed.append(record)
                continue
        try:
            record = run_condition(args, protocol, runtime, datasets[name], name, seed, order, compiler, legacy)
            atomic_json(record, condition_path)
            completed.append(record)
            print(json.dumps({'completed': len(completed), 'expected': len(cohort), 'condition': record['condition_key'],
                'auc': {r['state']+'/'+r['arm']: r['auc'] for r in record['rows']}}), flush=True)
        except Exception as exc:
            errors += 1
            with (args.output_dir/'errors.jsonl').open('a') as f:
                f.write(json.dumps({'condition': key(name,seed,order), 'error': str(exc),
                                    'traceback': traceback.format_exc()})+'\n')
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    frame = pd.DataFrame([r for c in completed for r in c['rows']])
    csv_tmp = args.output_dir/'results.csv.tmp'
    frame.to_csv(csv_tmp, index=False)
    os.replace(csv_tmp, args.output_dir/'results.csv')
    complete = len(completed) == len(cohort) and len(frame) == protocol['expected_rows'] and not errors
    atomic_json({'status': 'complete' if complete else 'incomplete', 'protocol_id': protocol['protocol_id'],
        'conditions': len(completed), 'rows': len(frame), 'errors': errors,
        'results_sha256': sha(args.output_dir/'results.csv'), 'fresh_process_verification': 'pending'},
        args.output_dir/'completion.json')
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
