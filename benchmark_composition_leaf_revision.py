#!/usr/bin/env python3
"""Locked, paired anchored-leaf development diagnostic; no hyperparameter search.

Each fresh ordinary/mapped leaf pair has identical own-shard inputs, local OOF
teacher, row initialization, minibatches and prefix draws. Only the anchored
parameterization changes. Complete compilation includes lightweight GPU audit
hooks for both recipes. No benchmark result selects the shared synthetic model.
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
from compile_composition_leaf_revision import compile_composition_leaf
from deployment_memory_revision import CalibrationEncoder, DeploymentMemory, compile_leaf, ordered_stratified_indices, synchronize, tensor_bytes
from latent_context_runtime import TabDPTLatentRuntime
from learned_deployment_memory_bf16_revision import BF16LearnedDeploymentMemory
from slot_compiler import load_compiler
from tabarena_suite import build_tabarena_datasets

ROOT = Path(__file__).resolve().parent
PILOT = ROOT/'results/review_revision/learned_merge_pilot'
DATASETS = ('APSFailure', 'Amazon_employee_access', 'Bank_Customer_Churn', 'Diabetes130US',
            'E-CommereShippingData', 'GiveMeSomeCredit',
            'HR_Analytics_Job_Change_of_Data_Scientis', 'NATICUSdroid')
STATES = ('fourth_arrival', 'after_removal')
ARMS = ('A00', 'A01', 'A10', 'A11', 'selected_rows_512', 'joint_recompile_512',
        'ordinary_union', 'mapped_union')
LEVELS = (128, 256, 512)
STEPS = 100


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def tensor_sha(value):
    return array_sha(value.detach().cpu().contiguous().numpy())


def model_sha(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    os.replace(temporary, path)


def atomic_pickle(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    with temporary.open('wb') as handle:
        pickle.dump(value, handle, protocol=5)
    os.replace(temporary, path)


def frame_sha(frame, y):
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    h.update(json.dumps(list(map(str, frame.columns))).encode())
    h.update(np.asarray(y).tobytes())
    return h.hexdigest()


def key(name, seed, order):
    return f'{name}--s{seed}--{order}'


def local_plan(y, seed, steps=STEPS, levels=LEVELS):
    """Independent replay of the frozen compiler's explicit local CPU RNG."""
    y = np.asarray(y)
    n = len(y)
    halves = np.array_split(np.random.default_rng(seed+1234).permutation(n), 2)
    initial = np.resize(ordered_stratified_indices(y, min(max(levels), n), seed), max(levels))
    generator = torch.Generator(device='cpu').manual_seed(seed)
    draws = []
    h = hashlib.sha256()
    for _ in range(steps):
        sample = torch.randint(n, (min(512, n),), generator=generator)
        prefix = levels[int(torch.randint(len(levels), (1,), generator=generator))]
        h.update(sample.numpy().tobytes())
        h.update(np.asarray([prefix], dtype=np.int64).tobytes())
        draws.append((sample, prefix))
    return {'halves': halves, 'initial': initial, 'draws': draws,
            'initial_indices_sha256': array_sha(initial),
            'oof_half_sha256': [array_sha(v) for v in halves],
            'minibatch_prefix_sha256': h.hexdigest()}


class FitAudit:
    """Observe actual teacher/gradient calls, without modifying frozen compilers.

    Finite/identity reductions remain on device during compilation; CPU reads
    and hashes occur after its timer. The same checks instrument both recipes.
    """
    def __init__(self, runtime, y, seed, steps=STEPS, levels=LEVELS):
        self.runtime = runtime
        self.y = np.asarray(y)
        self.plan = local_plan(y, seed, steps, levels)
        self.pool = None
        self.teacher_outputs = []
        self.input_checks = []
        self.context_gradients = []
        self.variable_gradients = []
        self.handles = []
        self.variable_id = None
        self.train_calls = 0
        self.first_context = None

    def __getattr__(self, name):
        return getattr(self.runtime, name)

    def observe_variables(self, value):
        if self.variable_id is None:
            if not value.requires_grad or not value.is_leaf:
                raise AssertionError('Expected the local trainable variable matrix')
            self.variable_id = id(value)
            self.handles.append(value.register_hook(lambda grad: self.variable_gradients.append(
                torch.stack((torch.isfinite(grad).all().float(), grad.float().norm())))))
        elif self.variable_id != id(value):
            raise AssertionError('Local optimization replaced its variable matrix')

    def forward_tokens(self, context, labels, query, n_classes, enable_grad=False):
        all_labels = torch.as_tensor(self.y, device=context.device, dtype=labels.dtype)
        if enable_grad:
            step = self.train_calls
            sample, prefix = self.plan['draws'][step]
            initial = torch.as_tensor(self.plan['initial'], device=context.device)
            expected_labels = all_labels[initial][:prefix]
            if len(context) != prefix:
                raise AssertionError('Actual sampled prefix differs from declared RNG')
            self.input_checks.extend(((labels == expected_labels).all(),
                (query == self.pool[sample.to(context.device)]).all()))
            if step == 0:
                self.first_context = context.detach().clone()
                self.input_checks.append((context == self.pool[initial][:prefix]).all())
            if context._base is not None and context._base.is_leaf:
                self.observe_variables(context._base)
            context.register_hook(lambda grad: self.context_gradients.append(
                torch.stack((torch.isfinite(grad).all().float(), grad.float().norm()))))
            self.train_calls += 1
        else:
            fold = len(self.teacher_outputs)
            if fold >= 2:
                raise AssertionError('Unexpected non-training prediction in local fitting')
            c = torch.as_tensor(self.plan['halves'][1-fold], device=context.device)
            q = torch.as_tensor(self.plan['halves'][fold], device=context.device)
            self.input_checks.extend(((context == self.pool[c]).all(),
                                      (labels == all_labels[c]).all(), (query == self.pool[q]).all()))
        output = self.runtime.forward_tokens(context, labels, query, n_classes, enable_grad=enable_grad)
        if not enable_grad:
            self.teacher_outputs.append(output.detach().clone())
        return output

    def finish(self):
        for handle in self.handles:
            handle.remove()
        expected = len(self.plan['draws'])
        if self.train_calls != expected or len(self.teacher_outputs) != 2:
            raise AssertionError('Incomplete teacher/optimization audit')
        if not bool(torch.stack(self.input_checks).all()):
            raise AssertionError('Actual local inputs/initialization/RNG differ from paired plan')
        gradient_summaries = {}
        for name, values in [('context', self.context_gradients), ('variables', self.variable_gradients)]:
            if len(values) != expected:
                raise AssertionError(f'Expected {expected} {name} gradients, observed {len(values)}')
            summary = torch.stack(values).cpu().numpy()
            if not np.isfinite(summary).all() or not np.all(summary[:, 0] == 1):
                raise AssertionError(f'Nonfinite {name} gradients')
            if not np.any(summary[:, 1] > 0):
                raise AssertionError(f'All {name} gradients are zero')
            gradient_summaries[name] = {'count': expected, 'all_finite': True,
                'nonzero_count': int(np.sum(summary[:, 1] > 0)),
                'norm_min': float(summary[:, 1].min()), 'norm_max': float(summary[:, 1].max())}
        return {'actual_local_inputs_match_plan': True, 'initial_context_exact': True,
            'encoded_pool_sha256': tensor_sha(self.pool),
            'initial_tokens_sha256': tensor_sha(self.pool[self.plan['initial']]),
            'initial_labels_sha256': array_sha(self.y[self.plan['initial']]),
            'teacher_fold_output_sha256': [tensor_sha(t) for t in self.teacher_outputs],
            'first_context_sha256': tensor_sha(self.first_context),
            'initial_indices_sha256': self.plan['initial_indices_sha256'],
            'oof_half_sha256': self.plan['oof_half_sha256'],
            'minibatch_prefix_sha256': self.plan['minibatch_prefix_sha256'],
            'gradient_checks': gradient_summaries}


class AuditEncoder:
    def __init__(self, encoder, audit):
        self.encoder, self.audit = encoder, audit

    def encode(self, frame, runtime):
        if self.audit.pool is not None:
            raise AssertionError('Unexpected repeated local encoding')
        self.audit.pool = self.encoder.encode(frame, runtime)
        return self.audit.pool


def audited_fit(runtime, encoder, frame, y, *, leaf_id, seed, compiler=None, beta=None):
    audit = FitAudit(runtime, y, seed, steps=STEPS, levels=LEVELS)
    hook = None
    try:
        if compiler is None:
            result, stats = compile_leaf(audit, AuditEncoder(encoder, audit), frame, y,
                leaf_id=leaf_id, seed=seed, levels=LEVELS, steps=STEPS)
        else:
            hook = compiler.register_forward_pre_hook(lambda module, args: audit.observe_variables(args[0]))
            result, stats = compile_composition_leaf(audit, AuditEncoder(encoder, audit), frame, y,
                compiler=compiler, beta=beta, leaf_id=leaf_id, seed=seed, levels=LEVELS, steps=STEPS)
            if stats['compiler_forward_calls'] != STEPS+1 or not stats['initial_output_exact']:
                raise AssertionError('Mapped fitting did not preserve initialization/materialization contract')
        checks = audit.finish()
        if not torch.isfinite(result.tokens).all() or result.tokens.requires_grad:
            raise AssertionError('Leaf must contain finite detached slots')
        return result, stats, checks
    finally:
        if hook is not None:
            hook.remove()
        for handle in audit.handles:
            handle.remove()


def paired_audit(ordinary, mapped):
    fields = ('encoded_pool_sha256', 'initial_tokens_sha256', 'initial_labels_sha256',
              'teacher_fold_output_sha256', 'first_context_sha256', 'initial_indices_sha256',
              'oof_half_sha256', 'minibatch_prefix_sha256')
    if any(ordinary[field] != mapped[field] for field in fields):
        raise AssertionError('Ordinary/mapped local inputs or actual OOF teacher differ')
    return {'all_paired_inputs_exact': True, 'matched_fields': list(fields),
            'ordinary': ordinary, 'mapped': mapped}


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


def memory_for(encoder, n_classes, seed, leaves, compiler=None, checkpoint=None, beta=None, backbone_sha=None):
    if compiler is None:
        result = DeploymentMemory(encoder, n_classes, LEVELS, seed)
    else:
        result = BF16LearnedDeploymentMemory(encoder, n_classes, compiler, LEVELS, seed,
            beta=beta, checkpoint_path=checkpoint, backbone_identity=backbone_sha)
    result.leaves = dict(leaves)
    result.rebuild()
    return result


def fingerprint_leaves(leaves):
    return {name: leaf.fingerprint() for name, leaf in sorted(leaves.items())}


def condition_grid(names, seeds, orders):
    return list(itertools.product(names, seeds, orders))


def expected_cells():
    return set(itertools.product(STATES, ARMS))


def validate_record(record, protocol, condition_key, check_files=True):
    if (record.get('complete') is not True or record.get('protocol_id') != protocol['protocol_id']
            or record.get('condition_key') != condition_key):
        raise ValueError('Incomplete or incompatible resumed condition')
    rows = record['rows']
    cells = [(r['state'], r['arm']) for r in rows]
    if len(cells) != len(set(cells)) or set(cells) != expected_cells():
        raise ValueError('Resumed condition has duplicate, missing or unexpected cells')
    for row in rows:
        if (key(row['dataset'], row['seed'], row['order']) != condition_key or
                row['protocol_id'] != protocol['protocol_id'] or
                not all(np.isfinite(row[m]) for m in ('auc', 'accuracy', 'log_loss', 'batch1_seconds', 'batch1000_seconds'))):
            raise ValueError('Invalid resumed row identity/metrics')
    if check_files:
        bindings = [(record['source_artifact'], record['source_sha256']),
                    (record['probability_artifact'], record['probability_sha256'])]
        if {c['state'] for c in record['checks']} != set(STATES) or len(record['checks']) != 2:
            raise ValueError('Incomplete state export checks')
        for check in record['checks']:
            bindings.extend([(check['artifact'], check['artifact_sha256']),
                             (check['probe'], check['probe_sha256'])])
        if any(sha(path) != expected for path, expected in bindings):
            raise ValueError('Resumed artifact hash mismatch')
        with np.load(record['probability_artifact'], allow_pickle=False) as archive:
            if set(archive.files) != {'y_test'} | {f'{s}__{a}' for s, a in expected_cells()}:
                raise ValueError('Incomplete probability archive')
            for row in rows:
                p = archive[f"{row['state']}__{row['arm']}"]
                if (p.shape != (row['n_test'], row['n_classes']) or not np.isfinite(p).all()
                        or not np.allclose(p.sum(1), 1., atol=1e-6)):
                    raise ValueError('Malformed scored probability array')


def run_condition(args, protocol, runtime, bundle, name, seed, order, compiler):
    condition_key = key(name, seed, order)
    original_path = args.source_dir/'conditions'/f'{condition_key}.json'
    if sha(original_path) != protocol['original_split_manifests'][condition_key]:
        raise AssertionError('Original split manifest changed')
    original = json.loads(original_path.read_text())
    y = np.asarray(bundle.y_train)
    calibration, pool = train_test_split(np.arange(len(y)), train_size=512, stratify=y, random_state=2027)
    calibration = np.sort(calibration)
    if array_sha(calibration) != original['rows'][0]['calibration_sha256']:
        raise AssertionError('Calibration split differs from original deployment')
    vocabulary = np.unique(y[calibration])
    if not np.array_equal(vocabulary, np.arange(len(vocabulary))) or not np.array_equal(vocabulary, np.unique(y)):
        raise AssertionError('Fixed calibration must cover the defined global class vocabulary')
    n_classes = len(vocabulary)
    runtime._deployment_n_classes = n_classes
    rng = np.random.default_rng(seed)
    arrival = rng.permutation(pool) if order == 'iid' else pool[np.argsort(y[pool]+rng.uniform(0, .5, len(pool)))]
    batches = np.array_split(arrival, 4)
    if set(calibration) & set(arrival) or len(np.unique(arrival)) != len(pool):
        raise AssertionError('Calibration/shards are not disjoint')
    for i, batch in enumerate(batches):
        old_leaf = next(r for r in original['leaves'] if r['leaf_id'] == f'batch-{i}')
        if array_sha(batch) != old_leaf['split_sha256']:
            raise AssertionError('Fresh leaf shard differs from original split')
    encoder = CalibrationEncoder.fit(bundle.raw_X_train.iloc[calibration], runtime)
    test_indices = select_test(bundle.y_test, 2000)
    test_frame = bundle.raw_X_test.iloc[test_indices]
    y_test = np.asarray(bundle.y_test)[test_indices]
    shared_before = {'compiler': model_sha(compiler), 'backbone': model_sha(runtime.model)}
    leaf_sets = {'ordinary': {}, 'mapped': {}}
    fit_records = []
    for i, batch in enumerate(batches):
        leaf_id, local_seed = f'batch-{i}', seed*10000+i
        raw, labels = bundle.raw_X_train.iloc[batch], y[batch]
        ordinary, ordinary_stats, ordinary_audit = audited_fit(runtime, encoder, raw, labels,
            leaf_id=leaf_id, seed=local_seed)
        mapped, mapped_stats, mapped_audit = audited_fit(runtime, encoder, raw, labels,
            leaf_id=leaf_id, seed=local_seed, compiler=compiler, beta=args.beta)
        audit = paired_audit(ordinary_audit, mapped_audit)
        if not torch.equal(ordinary.labels, mapped.labels):
            raise AssertionError('Paired fixed labels differ')
        leaf_sets['ordinary'][leaf_id], leaf_sets['mapped'][leaf_id] = ordinary, mapped
        fit_records.append({'leaf_id': leaf_id, 'compile_seed': local_seed,
            'n_rows': len(batch), 'rows_compiled': len(batch), 'split_sha256': array_sha(batch),
            'ordinary_fingerprint': ordinary.fingerprint(), 'mapped_fingerprint': mapped.fingerprint(),
            'same_fixed_labels': True,
            'class_counts': {str(c): int((labels == c).sum()) for c in vocabulary},
            'ordinary_compile': ordinary_stats, 'mapped_compile': mapped_stats, 'paired_audit': audit})
    original_fingerprints = {kind: fingerprint_leaves(leaves) for kind, leaves in leaf_sets.items()}
    source_path = args.output_dir/'sources'/f'{condition_key}.pkl'
    atomic_pickle({'format': 'paired-ordinary-anchored-leaves-v1', 'condition_key': condition_key,
        'protocol_id': protocol['protocol_id'], 'encoder': encoder, 'n_classes': n_classes,
        'levels': LEVELS, 'merge_seed': seed,
        'ordinary_leaves': {k: v.cpu_copy() for k, v in leaf_sets['ordinary'].items()},
        'mapped_leaves': {k: v.cpu_copy() for k, v in leaf_sets['mapped'].items()},
        'leaf_fingerprints': original_fingerprints, 'calibration_sha256': array_sha(calibration),
        'compiler_checkpoint_sha256': protocol['checkpoint_sha256'], 'backbone_sha256': protocol['backbone_sha256'],
        'beta': args.beta, 'merger_precision': 'cuda_bfloat16_rebuild_cpu_full_precision_v1', 'guarantee': 'structural shard removal conditional on fixed nondeletable calibration and shared synthetic weights'}, source_path)
    compile_totals = {kind: float(sum(r[f'{kind}_compile']['compile_seconds'] for r in fit_records)) for kind in leaf_sets}
    rows, checks, probabilities = [], [], {'y_test': y_test}
    for state in STATES:
        retained_ids = [f'batch-{i}' for i in range(4) if state == 'fourth_arrival' or i != 0]
        memories = {}
        for kind, arms in [('ordinary', ('A00', 'A01')), ('mapped', ('A10', 'A11'))]:
            leaves = {k: leaf_sets[kind][k] for k in retained_ids}
            memories[arms[0]] = memory_for(encoder, n_classes, seed, leaves)
            memories[arms[1]] = memory_for(encoder, n_classes, seed, leaves, compiler,
                args.checkpoint, args.beta, protocol['backbone_sha256'])
        rebuild = {arm: timed(memory.rebuild, args.timing_repeats) for arm, memory in memories.items()}
        removal = {}
        for arm, memory in memories.items():
            kind = 'ordinary' if arm in ('A00', 'A01') else 'mapped'
            if state == 'after_removal':
                values = []
                for _ in range(args.timing_repeats+1):
                    memory.leaves = dict(leaf_sets[kind])
                    memory.rebuild()
                    values.append(memory.delete('batch-0'))
                removal[arm] = {'median_seconds': float(np.median(values[1:])), 'samples_seconds': values[1:]}
            fresh = memory_for(encoder, n_classes, seed,
                {k: leaf_sets[kind][k] for k in reversed(retained_ids)},
                compiler if arm in ('A01', 'A11') else None, args.checkpoint, args.beta, protocol['backbone_sha256'])
            if (not torch.equal(fresh.root_tokens, memory.root_tokens) or
                    not torch.equal(fresh.root_labels, memory.root_labels) or fresh.root_lineage != memory.root_lineage):
                raise AssertionError('Root differs from independent survivor reconstruction')
            for prefix in LEVELS:
                tokens, labels = memory.context(prefix)
                if not torch.equal(tokens, memory.root_tokens[:prefix]) or not torch.equal(labels, memory.root_labels[:prefix]):
                    raise AssertionError('Serving prefixes do not slice the same root')
            if any(leaf_id not in retained_ids for leaf_id, _ in memory.root_lineage):
                raise AssertionError('Root lineage contains a removed leaf')
            del fresh
        retained = np.concatenate([batches[int(k.split('-')[-1])] for k in retained_ids])
        raw_retained, retained_y = bundle.raw_X_train.iloc[retained], y[retained]
        raw_bytes = len(pickle.dumps(raw_retained, protocol=5))+retained_y.nbytes
        selected = ordered_stratified_indices(retained_y, 512, seed)
        selected_tokens = encoder.encode(raw_retained.iloc[selected], runtime)
        selected_labels = torch.as_tensor(retained_y[selected], dtype=torch.float32, device=runtime.device)
        joint, joint_stats = compile_leaf(runtime, encoder, raw_retained, retained_y,
            leaf_id='joint', seed=seed*10000+(9003 if state == 'fourth_arrival' else 9999), levels=LEVELS, steps=STEPS)
        unions = {kind: (torch.cat([leaves[k].tokens for k in retained_ids]),
                         torch.cat([leaves[k].labels for k in retained_ids])) for kind, leaves in leaf_sets.items()}
        def token_predict(tokens, labels, frame):
            return runtime.forward_tokens(tokens, labels, encoder.encode(frame, runtime), n_classes)
        predictions = {arm: (lambda frame, memory=memory: memory.predict(frame, runtime, 512)) for arm, memory in memories.items()}
        predictions.update(selected_rows_512=lambda frame: token_predict(selected_tokens, selected_labels, frame),
            joint_recompile_512=lambda frame: token_predict(joint.tokens, joint.labels, frame),
            ordinary_union=lambda frame: token_predict(*unions['ordinary'], frame),
            mapped_union=lambda frame: token_predict(*unions['mapped'], frame))
        for arm in ARMS:
            lp = predictions[arm](test_frame)
            metrics = scores(lp, y_test, n_classes)
            if not all(np.isfinite(metrics[m]) for m in ('auc', 'accuracy', 'log_loss')):
                raise AssertionError(f'Nonfinite {arm} metrics')
            p = lp.detach().float().cpu().exp().numpy()
            p = p/p.sum(1, keepdims=True)
            probabilities[f'{state}__{arm}'] = p
            metrics.update(measure(predictions[arm], test_frame, args.timing_repeats))
            state_bytes = memories[arm].state_accounting() if arm in memories else {}
            kind = ('ordinary' if arm in ('A00', 'A01', 'ordinary_union') else
                    'mapped' if arm in ('A10', 'A11', 'mapped_union') else None)
            tokens, labels = ((selected_tokens, selected_labels) if arm == 'selected_rows_512' else
                             (joint.tokens, joint.labels) if arm == 'joint_recompile_512' else
                             unions[kind] if arm.endswith('_union') else memories[arm].context(512))
            context_bytes = tensor_bytes(tokens)+tensor_bytes(labels)
            retained_raw_bytes = raw_bytes if kind is None else 0
            task_bytes = state_bytes.get('retained_tensor_and_preprocessing_bytes', context_bytes+encoder.state_bytes+retained_raw_bytes)
            shared_bytes = state_bytes.get('shared_merger_tensor_bytes', 0)
            rows.append({'dataset': name, 'fold': 0, 'seed': seed, 'order': order, 'state': state, 'arm': arm,
                'protocol_id': protocol['protocol_id'], 'k': len(tokens), 'n_classes': n_classes,
                'n_test': len(y_test), 'n_retained_rows': len(retained), 'n_leaves': len(retained_ids),
                'rebuild_seconds': rebuild.get(arm, {}).get('median_seconds'),
                'removal_seconds': removal.get(arm, {}).get('median_seconds'),
                'joint_compile_seconds': joint_stats['compile_seconds'] if arm == 'joint_recompile_512' else None,
                'ordinary_leaf_compile_seconds': compile_totals['ordinary'],
                'mapped_leaf_compile_seconds': compile_totals['mapped'],
                'leaf_compile_seconds': compile_totals.get(kind),
                'retained_task_bytes': task_bytes, 'retained_raw_bytes': retained_raw_bytes,
                'serving_context_bytes': context_bytes, 'artifact_bytes': state_bytes.get('artifact_bytes'),
                'shared_merger_bytes': shared_bytes, 'resident_merger_instance_bytes': shared_bytes,
                'task_plus_resident_merger_bytes': task_bytes+shared_bytes,
                'leaf_compile_shared_merger_bytes': sum(tensor_bytes(t) for t in compiler.state_dict().values()) if kind == 'mapped' else 0,
                **metrics})
        learned = memories['A11']
        artifact_path = args.output_dir/'artifacts'/f'{condition_key}--{state}.pkl'
        learned.export(artifact_path)
        probe_frame = test_frame.iloc[:32]
        probe_values = {prefix: learned.predict(probe_frame, runtime, prefix).detach().cpu().numpy() for prefix in LEVELS}
        probe_path = artifact_path.with_suffix('.probe.pkl')
        atomic_pickle({'raw_test_frame': probe_frame, 'expected_log_probs': probe_values,
            'state': state, 'expected_leaf_ids': retained_ids, 'condition_key': condition_key}, probe_path)
        loaded = BF16LearnedDeploymentMemory.load(artifact_path, runtime.device, merger_path=args.checkpoint,
            expected_backbone_identity=protocol['backbone_sha256'])
        reload_errors = {str(prefix): float(np.max(np.abs(loaded.predict(probe_frame, runtime, prefix).cpu().numpy()-probe_values[prefix]))) for prefix in LEVELS}
        if max(reload_errors.values()) != 0.:
            raise AssertionError(f'Artifact inference is not exact: {reload_errors}')
        checks.append({'state': state, 'artifact': str(artifact_path.resolve()), 'artifact_sha256': sha(artifact_path),
            'probe': str(probe_path.resolve()), 'probe_sha256': sha(probe_path),
            'expected_leaf_ids': retained_ids, 'reload_errors': reload_errors,
            'fresh_survivor_reconstruction_exact': True, 'prefix_slices_exact': True,
            'removed_leaf_absent_from_lineage': True, 'root_rebuild_timings': rebuild, 'removal_timings': removal,
            'joint_compile': joint_stats, 'A11_state_accounting': learned.state_accounting(),
            'leaf_fingerprints': {kind: {k: original_fingerprints[kind][k] for k in retained_ids} for kind in leaf_sets}})
        del loaded, learned, memory, memories, joint, selected_tokens, selected_labels, unions
        predictions.clear()
        gc.collect()
        torch.cuda.empty_cache()
    final_fingerprints = {kind: fingerprint_leaves(leaves) for kind, leaves in leaf_sets.items()}
    shared_after = {'compiler': model_sha(compiler), 'backbone': model_sha(runtime.model)}
    if final_fingerprints != original_fingerprints or shared_before != shared_after:
        raise AssertionError('Shared weights or immutable leaves changed')
    if any(p.requires_grad for p in compiler.parameters()) or compiler.training or any(p.requires_grad for p in runtime.model.parameters()):
        raise AssertionError('Shared weights are not frozen/eval')
    probability_path = args.output_dir/'probabilities'/f'{condition_key}.npz'
    with probability_path.with_suffix('.npz.tmp').open('wb') as handle:
        np.savez_compressed(handle, **probabilities)
    os.replace(probability_path.with_suffix('.npz.tmp'), probability_path)
    return {'condition_key': condition_key, 'dataset': name, 'seed': seed, 'order': order,
        'protocol_id': protocol['protocol_id'], 'complete': True, 'rows': rows, 'checks': checks,
        'source_artifact': str(source_path.resolve()), 'source_sha256': sha(source_path),
        'probability_artifact': str(probability_path.resolve()), 'probability_sha256': sha(probability_path),
        'calibration_sha256': array_sha(calibration), 'test_indices_sha256': array_sha(test_indices),
        'fit_records': fit_records, 'leaf_compile_totals': compile_totals,
        'source_leaf_fingerprints_before': original_fingerprints, 'source_leaf_fingerprints_after': final_fingerprints,
        'shared_state_before': shared_before, 'shared_state_after': shared_after,
        'all_paired_inputs_exact': True, 'shared_weights_unchanged': True, 'source_leaves_unchanged': True}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=PILOT/'training/selected_merger.pt')
    parser.add_argument('--selection', type=Path, default=PILOT/'training/selection.json')
    parser.add_argument('--beta', type=float, default=.25)
    parser.add_argument('--source-dir', type=Path, default=ROOT/'results/review_revision/merge_diagnostic')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--timing-repeats', type=int, default=5)
    parser.add_argument('--seeds', nargs='+', type=int, default=[41], help='Initial screen:41; authorized repeatability extension:42 43 in a fresh directory')
    parser.add_argument('--smoke', action='store_true')
    return parser.parse_args()


def create_runtime(backbone_path, device='cuda'):
    """Preserve frozen runtime behavior while pinning its actual local weights."""
    from tabdpt import TabDPTClassifier
    runtime = TabDPTLatentRuntime.__new__(TabDPTLatentRuntime)
    runtime.estimator = TabDPTClassifier(device=device, use_flash=False, compile=False,
        context_reduction='subsample-balanced', verbose=False, model_weight_path=str(backbone_path))
    runtime.model = runtime.estimator.model.eval().requires_grad_(False)
    runtime.device, runtime.d = device, runtime.model.ninp
    runtime.n_think = runtime.model.n_thinking_rows
    runtime.max_features, runtime.max_num_classes = runtime.model.num_features, runtime.model.n_out
    runtime.installed_parameters = sum(p.numel() for p in runtime.model.parameters())
    return runtime


def main():
    args = parse_args()
    if args.beta != .25 or args.timing_repeats < 3:
        raise ValueError('Locked beta=.25; require at least three timing repeats')
    selection = json.loads(args.selection.read_text())
    if (selection['step'] != 900 or selection['beta'] != args.beta or
            selection['checkpoint_sha256'] != sha(args.checkpoint) or selection['identity_selected']):
        raise ValueError('Require the fixed synthetic-selected step900/beta.25 checkpoint')
    training_protocol_path = args.selection.parent/'training_protocol.json'
    training_completion_path = args.selection.parent/'training_completion.json'
    training_protocol = json.loads(training_protocol_path.read_text())
    training_completion = json.loads(training_completion_path.read_text())
    if (not training_completion['complete'] or training_protocol['config']['smoke'] or
            training_completion['selected_checkpoint_sha256'] != sha(args.checkpoint) or
            training_protocol['protocol_id'] != selection['protocol_id']):
        raise AssertionError('Synthetic training/selection binding is incomplete')
    for name, expected in training_protocol['source_sha256'].items():
        if sha(ROOT/name) != expected:
            raise AssertionError('Frozen synthetic training source changed: '+name)
    names = list(DATASETS[:1] if args.smoke else DATASETS)
    if args.seeds not in ([41], [42, 43]):
        raise ValueError('Use seed41 for the initial screen or seeds42 43 for the unchanged authorized extension')
    if args.smoke and args.seeds != [41]:
        raise ValueError('The smoke cohort uses seed41')
    seeds, orders = args.seeds, ['iid'] if args.smoke else ['iid', 'classsorted']
    cohort = condition_grid(names, seeds, orders)
    datasets = build_tabarena_datasets(subset=names, verbose=False)
    if set(datasets) != set(names):
        raise AssertionError('Incomplete fixed dataset cohort')
    manifest_path = ROOT/'results/review_revision/modern_checkpoint_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    candidates = [r for r in manifest['checkpoints'] if Path(r['workspace_path']).name == 'tabdpt1_2.safetensors']
    if len(candidates) != 1 or sha(candidates[0]['workspace_path']) != candidates[0]['sha256']:
        raise AssertionError('Frozen TabDPT checkpoint identity mismatch')
    for name, expected in manifest['library_sources'].items():
        if sha(ROOT/name) != expected:
            raise AssertionError('Frozen runtime library changed: '+name)
    source_files = ['benchmark_composition_leaf_revision.py', 'compile_composition_leaf_revision.py',
        'learned_deployment_memory_revision.py', 'learned_deployment_memory_bf16_revision.py',
        'deployment_memory_revision.py', 'benchmark_deployment_revision.py', 'slot_compiler.py',
        'latent_context_runtime.py', 'frame_preprocessing.py', 'tabarena_suite.py']
    protocol_path = PILOT/'COMPOSITION_VARIANT_PROTOCOL.md'
    protocol = {'version': 'paired_anchored_leaf_factorial_v1', 'smoke': args.smoke,
        'datasets': names, 'seeds': seeds, 'orders': orders, 'states': list(STATES), 'arms': list(ARMS),
        'expected_conditions': len(cohort), 'expected_rows': len(cohort)*len(expected_cells()),
        'expected_exports': len(cohort)*2, 'expected_source_leaves': len(cohort)*8,
        'levels': list(LEVELS), 'steps': STEPS, 'lr': .03, 'kl_weight': 1.,
        'calibration_rows': 512, 'calibration_seed': 2027, 'shards': 4, 'test_cap': 2000,
        'leaf_seed_rule': 'seed*10000+batch_index', 'joint_seed_rule': 'seed*10000+9003 arrival; +9999 after removal',
        'leaf_parameterization': 'anchored frozen nonlinear residual, first gradient-enabled anchor detached once, full512 before prefix, final gradient-enabled materialization',
        'merger_precision': 'cuda_bfloat16_rebuild_cpu_full_precision_v1',
        'checkpoint': str(args.checkpoint.resolve()), 'checkpoint_sha256': sha(args.checkpoint),
        'beta': args.beta, 'selection': str(args.selection.resolve()), 'selection_sha256': sha(args.selection),
        'selection_record': selection, 'training_protocol_sha256': sha(training_protocol_path),
        'training_completion_sha256': sha(training_completion_path),
        'backbone_sha256': candidates[0]['sha256'], 'checkpoint_manifest_sha256': sha(manifest_path),
        'checkpoint_manifest_path': str(manifest_path.resolve()),
        'source_directory': str(args.source_dir.resolve()),
        'original_split_source_directory': str(args.source_dir.resolve()),
        'original_evidence_sha256': {name: sha(args.source_dir/name) for name in ('protocol.json', 'summary.json', 'fresh_process_verification.jsonl')},
        'source_sha256': {name: sha(ROOT/name) for name in source_files},
        'original_split_manifests': {key(d,s,o): sha(args.source_dir/'conditions'/f'{key(d,s,o)}.json') for d,s,o in cohort},
        'data_fingerprints': {name: {'train': frame_sha(b.raw_X_train,b.y_train), 'test': frame_sha(b.raw_X_test,b.y_test)} for name,b in datasets.items()},
        'locked_protocol_path': str(protocol_path.resolve()), 'locked_protocol_sha256': sha(protocol_path),
        'locked_protocol_text': protocol_path.read_text(), 'timing_repeats': args.timing_repeats,
        'timing_scope': 'isolated GPU; warm raw-query batch1/batch1000, complete root rebuild/removal, local encoding+teacher+optimization for each fresh recipe; both fits include on-device input/gradient audit reductions; hashes/audit CPU reads excluded',
        'compile_cost_scope': 'Four-leaf historical compilation total per recipe repeated on both state rows; removal never recompiles survivor leaves. Shared compiler weights required for mapped compilation even with selection root.',
        'statistical_scope': 'Previously inspected development tasks; seed41 initial screen or a separate unchanged seeds42/43 repeatability extension; no natural-group confirmation.',
        'screening': {'classsorted_arrival_net_min_gain_points': 1., 'classsorted_arrival_net_ci_lower_above': 0.,
            'classsorted_arrival_interaction_mean_above': 0., 'iid_net_ci_lower_margin_points': -1.,
            'classsorted_removal_net_min_gain_points': 0., 'median_root_work_to_joint_compile_max_ratio': .1,
            'nonzero_blend_required': True, 'positive_training_step_required': True},
        'torch': torch.__version__, 'cuda': torch.version.cuda}
    protocol['protocol_id'] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    for sub in ('conditions', 'sources', 'artifacts', 'probabilities'):
        (args.output_dir/sub).mkdir(parents=True, exist_ok=True)
    stored_protocol = args.output_dir/'protocol.json'
    if stored_protocol.exists() and json.loads(stored_protocol.read_text()) != protocol:
        raise ValueError('Protocol changed; use a fresh output directory')
    atomic_json(protocol, stored_protocol)
    atomic_json({'protocol_id': protocol['protocol_id'], 'conditions': [key(*c) for c in cohort],
        'cells': [dict(condition_key=key(*c),state=s,arm=a) for c in cohort for s,a in itertools.product(STATES,ARMS)]}, args.output_dir/'expected_grid.json')
    atomic_json({'protocol_id': protocol['protocol_id'], 'protocol_sha256': sha(stored_protocol),
        'expected_grid_sha256': sha(args.output_dir/'expected_grid.json'),
        'checkpoint_sha256': protocol['checkpoint_sha256'], 'source_sha256': protocol['source_sha256'],
        'expected_conditions': len(cohort), 'expected_rows': protocol['expected_rows'],
        'stage': 'initial_seed41' if seeds == [41] else 'fixed_seed42_43_extension'}, args.output_dir/'run_manifest.json')
    runtime = create_runtime(Path(candidates[0]['workspace_path']))
    atomic_json({'protocol_id': protocol['protocol_id'], 'backbone_path': candidates[0]['workspace_path'],
        'backbone_sha256': sha(candidates[0]['workspace_path']), 'model_state_sha256': model_sha(runtime.model),
        'loader': 'TabDPTClassifier(model_weight_path=manifest.workspace_path)',
        'max_features': runtime.max_features, 'max_num_classes': runtime.max_num_classes,
        'n_think': runtime.n_think, 'installed_parameters': runtime.installed_parameters}, args.output_dir/'runtime_manifest.json')
    compiler, _ = load_compiler(args.checkpoint, runtime.device)
    compiler.eval().requires_grad_(False)
    if any(p.requires_grad for p in runtime.model.parameters()):
        raise AssertionError('Backbone must remain frozen')
    completed, errors = [], 0
    for name, seed, order in cohort:
        condition_key = key(name,seed,order)
        condition_path = args.output_dir/'conditions'/f'{condition_key}.json'
        if condition_path.exists():
            record = json.loads(condition_path.read_text())
            validate_record(record, protocol, condition_key)
            completed.append(record)
            continue
        try:
            record = run_condition(args, protocol, runtime, datasets[name], name, seed, order, compiler)
            validate_record(record, protocol, condition_key)
            atomic_json(record, condition_path)
            completed.append(record)
            print(json.dumps({'completed': len(completed), 'expected': len(cohort), 'condition': condition_key,
                'auc': {r['state']+'/'+r['arm']: r['auc'] for r in record['rows']},
                'compile_seconds': record['leaf_compile_totals']}), flush=True)
        except Exception as exc:
            errors += 1
            with (args.output_dir/'errors.jsonl').open('a') as handle:
                handle.write(json.dumps({'condition': condition_key, 'error': str(exc), 'traceback': traceback.format_exc()})+'\n')
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    frame = pd.DataFrame([r for c in completed for r in c['rows']])
    temporary = args.output_dir/'results.csv.tmp'
    frame.to_csv(temporary, index=False)
    os.replace(temporary, args.output_dir/'results.csv')
    complete = len(completed) == len(cohort) and len(frame) == protocol['expected_rows'] and errors == 0
    atomic_json({'status': 'complete' if complete else 'incomplete', 'complete': complete,
        'protocol_id': protocol['protocol_id'], 'conditions': len(completed), 'rows': len(frame), 'errors': errors,
        'results_sha256': sha(args.output_dir/'results.csv'), 'protocol_sha256': sha(stored_protocol),
        'expected_grid_sha256': sha(args.output_dir/'expected_grid.json'),
        'run_manifest_sha256': sha(args.output_dir/'run_manifest.json'),
        'runtime_manifest_sha256': sha(args.output_dir/'runtime_manifest.json'),
        'fresh_process_verification': 'pending'}, args.output_dir/'completion.json')
    return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
