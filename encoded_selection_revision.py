"""Matched encoded initial leaves and optimized leaves for deployment controls.

The original deployment optimizer and root implementation remain unchanged.
The selected arm retains the exact encoded rows used to initialize each paired
compile, with the same labels, shard seeds, root lineage, and storage layout.
"""
from __future__ import annotations

import hashlib
import importlib.util
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from deployment_memory_revision import (
    DeploymentMemory as ImmutableDeploymentMemory, LeafMemory, compile_leaf,
    ordered_stratified_indices, synchronize, tensor_bytes,
)

ROOT = Path(__file__).resolve().parent
UNION_SOURCE = ROOT/'experiments/revision_2026_09_08_comments/root_union_memory.py'
if 'root_union_memory' not in sys.modules:
    spec = importlib.util.spec_from_file_location('root_union_memory', UNION_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
else:
    if Path(sys.modules['root_union_memory'].__file__).resolve() != UNION_SOURCE:
        raise RuntimeError('A different root_union_memory implementation is already loaded')
UnionMemory = sys.modules['root_union_memory'].UnionMemory


def load_pinned_runtime(checkpoint_path, checkpoint_sha256, device='cuda'):
    """Load the unchanged runtime, then prove the actual opened checkpoint."""
    path = Path(checkpoint_path).resolve()
    expected = '06680220fd66c4524051706b98c1c659a674d19d3a766cd0bb276505e99faccd'
    if checkpoint_sha256 != expected or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Pinned TabDPT checkpoint does not match')
    from latent_context_runtime import TabDPTLatentRuntime
    runtime = TabDPTLatentRuntime(device=device)
    actual = Path(runtime.estimator.path).resolve()
    if actual != path or hashlib.sha256(actual.read_bytes()).hexdigest() != expected:
        raise ValueError('The runtime actually loaded a different checkpoint')
    runtime._encoded_selection_checkpoint = {'path': str(actual), 'sha256': expected}
    return runtime


def array_sha(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def initial_indices(labels, budget, seed):
    """Exact initialization rule used by the immutable compile_leaf function."""
    labels = np.asarray(labels)
    if len(labels) < 2:
        raise ValueError('Each leaf needs at least two source rows')
    return np.resize(ordered_stratified_indices(labels, min(budget, len(labels)), seed), budget)


class _CaptureEncoder:
    """Observe the actual full encoder output without altering compile inputs."""
    def __init__(self, encoder):
        self.encoder = encoder
        self.calls = 0
        self.pool = None

    def encode(self, frame, runtime):
        self.calls += 1
        if self.calls != 1:
            raise RuntimeError('The frozen compile recipe changed its encoding call count')
        pool = self.encoder.encode(frame, runtime)
        if pool.dtype != torch.float32:
            raise ValueError('Expected FP32 encoded initialization rows')
        self.pool = pool
        return pool


def initialize_encoded_leaf(runtime, encoder, raw_frame, labels, *, leaf_id, seed, budget=512):
    """Standalone full-shard encode, ordered selection, and compact retained copy.

    The full batch shape matches compile_leaf's encoding exactly. All this work
    is paid by the selected arm; no encoded pool is shared with compilation.
    """
    synchronize(runtime.device)
    start = time.perf_counter()
    pool = encoder.encode(raw_frame, runtime)
    synchronize(runtime.device)
    encoded = time.perf_counter()
    initial = initial_indices(labels, budget, seed)
    selected = LeafMemory(str(leaf_id),
        pool[torch.as_tensor(initial, device=runtime.device)].detach().clone().float(),
        torch.as_tensor(np.asarray(labels)[initial], dtype=torch.float32, device=runtime.device).clone(),
        len(labels), int(seed))
    synchronize(runtime.device)
    finished = time.perf_counter()
    del pool
    stats = {'encoding_seconds': encoded-start, 'selection_and_copy_seconds': finished-encoded,
             'teacher_seconds': 0., 'optimize_seconds': 0., 'construction_seconds': finished-start,
             'encoding_scope': 'full source shard for exact optimizer initialization batch-shape parity',
             'optimized': False, 'shares_encoded_pool_with_compiled_arm': False}
    return selected, initial, stats


def compile_paired_leaves(runtime, encoder, raw_frame, labels, *, leaf_id, seed,
                          levels=(128, 256, 512), steps=100, lr=.03, kl_weight=1.):
    """Independently construct selected and optimized leaves; abort any mismatch."""
    selected, initial, selected_stats = initialize_encoded_leaf(
        runtime, encoder, raw_frame, labels, leaf_id=leaf_id, seed=seed, budget=max(levels))
    capture = _CaptureEncoder(encoder)
    synchronize(runtime.device)
    start = time.perf_counter()
    optimized, original_stats = compile_leaf(
        runtime, capture, raw_frame, labels, leaf_id=leaf_id, seed=seed,
        levels=tuple(levels), steps=steps, lr=lr, kl_weight=kl_weight)
    synchronize(runtime.device)
    complete_seconds = time.perf_counter()-start
    actual_initial = capture.pool[torch.as_tensor(initial, device=runtime.device)].detach().float()
    if not torch.equal(selected.tokens, actual_initial):
        raise AssertionError('Independent selected tokens differ from actual optimizer initialization')
    if not torch.equal(selected.labels, optimized.labels):
        raise AssertionError('Selected and optimized leaves have different initialization labels')
    if selected.tokens.shape != optimized.tokens.shape:
        raise AssertionError('Selected and optimized leaf shapes differ')
    if not torch.isfinite(optimized.tokens).all():
        raise FloatingPointError('Compiled slots contain nonfinite values')
    actual_initial_hash = array_sha(actual_initial)
    capture.pool = None
    del actual_initial
    stats = {'encoded_selected': selected_stats,
             'compiled_kl': {**original_stats, 'construction_seconds': complete_seconds,
                             'optimized': True, 'shares_encoded_pool_with_selected_arm': False}}
    provenance = {
        'leaf_id': str(leaf_id), 'leaf_seed': int(seed), 'source_rows': len(labels),
        'budget': max(levels), 'levels': list(levels), 'steps': steps, 'learning_rate': lr,
        'kl_weight': kl_weight, 'initial_indices_sha256': array_sha(initial),
        'initial_tokens_sha256': array_sha(selected.tokens),
        'actual_compiled_initial_tokens_sha256': actual_initial_hash,
        'initial_labels_sha256': array_sha(selected.labels),
        'selected_fingerprint': selected.fingerprint(), 'compiled_fingerprint': optimized.fingerprint(),
        'initialization_rule': 'np.resize(ordered_stratified_indices(y,min(K,n),seed),K)',
        'encoder_calls_observed_in_compile': capture.calls,
        'same_labels_exact': True, 'independent_encoded_initialization_exact': True,
        'compiled_observer_pool_released': True,
        'source_row_values_retained_in_serving_state': False,
        'statistical_role': 'fresh paired optimization comparison; no selection or retries by test score',
    }
    return {'encoded_selected': selected, 'compiled_kl': optimized}, initial, stats, provenance


def union_from_leaves(encoder, n_classes, leaves, provenance=None):
    return UnionMemory.from_original_payload(
        {'encoder': encoder, 'n_classes': n_classes, 'leaves': list(leaves)}, provenance)


def union_add(union, leaf, *, encoder=None, n_classes=None, provenance=None):
    """Operational contiguous append; each union owns its arrays and scalar map."""
    synchronize(leaf.tokens.device)
    start = time.perf_counter()
    if union is None:
        if encoder is None or n_classes is None:
            raise ValueError('First union arrival requires encoder and class vocabulary')
        out = union_from_leaves(encoder, n_classes, [leaf], provenance)
    else:
        if leaf.leaf_id in {s['leaf_id'] for s in union.shards}:
            raise ValueError('Duplicate union shard')
        begin = len(union.tokens)
        union.tokens = torch.cat((union.tokens, leaf.tokens), dim=0)
        union.labels = torch.cat((union.labels, leaf.labels), dim=0)
        union.shards.append({'leaf_id': leaf.leaf_id, 'start': begin, 'stop': begin+len(leaf.tokens),
                             'rows_compiled': leaf.rows_compiled, 'compile_seed': leaf.compile_seed})
        union.validate()
        out = union
    synchronize(leaf.tokens.device)
    return out, time.perf_counter()-start


def clone_root(source):
    out = ImmutableDeploymentMemory(source.encoder, source.n_classes, source.levels, source.merge_seed)
    out.leaves = {key: LeafMemory(leaf.leaf_id, leaf.tokens.clone(), leaf.labels.clone(),
                                 leaf.rows_compiled, leaf.compile_seed)
                  for key, leaf in source.leaves.items()}
    out.rebuild()
    return out


def assert_matched_layout(roots, unions):
    left, right = roots['encoded_selected'], roots['compiled_kl']
    if sorted(left.leaves) != sorted(right.leaves) or left.root_lineage != right.root_lineage:
        raise AssertionError('Optimization changed paired shard/root provenance')
    for key in left.leaves:
        a, b = left.leaves[key], right.leaves[key]
        if a.tokens.shape != b.tokens.shape or not torch.equal(a.labels, b.labels):
            raise AssertionError('Paired leaf retention or labels differ')
    if not torch.equal(left.root_labels, right.root_labels):
        raise AssertionError('Paired root labels differ')
    ua, ub = unions['encoded_selected'], unions['compiled_kl']
    if ua.shards != ub.shards or ua.tokens.shape != ub.tokens.shape or not torch.equal(ua.labels, ub.labels):
        raise AssertionError('Paired operational unions differ in representation')
    for model in (left, right):
        if len(model.root_tokens) != max(model.levels):
            raise AssertionError('Unexpected root budget')
    for memory in (left, right, ua, ub):
        if any(torch.is_tensor(value) for value in getattr(memory, 'shards', [])):
            raise AssertionError('Union shard metadata contains tensor copies')
    return {'same_leaf_ids': True, 'same_leaf_labels': True, 'same_root_lineage': True,
            'same_union_offsets_and_labels': True, 'root_lineage': left.root_lineage,
            'live_leaf_ids': sorted(left.leaves)}


def root_state_accounting(memory, k):
    state = memory.state_accounting()
    serving = tensor_bytes(memory.root_tokens[:k])+tensor_bytes(memory.root_labels[:k])
    return {**state, 'total_task_state_bytes': state['retained_tensor_and_preprocessing_bytes'],
            'serving_context_bytes': serving, 'serving_context_rows': k, 'retained_raw_bytes': 0,
            'retained_source_positions_bytes': 0, 'serialized_artifact_bytes': state['artifact_bytes']}


def union_state_accounting(memory):
    state = memory.state_accounting()
    payload = {'format': memory.FORMAT, 'encoder': memory.encoder, 'n_classes': memory.n_classes,
               'tokens': memory.tokens.detach().cpu(), 'labels': memory.labels.detach().cpu(),
               'shards': memory.shards, 'provenance': memory.provenance}
    return {**state, 'serving_context_bytes': state['leaf_tensor_bytes'],
            'serving_context_rows': len(memory.tokens), 'retained_source_positions_bytes': 0,
            'serialized_artifact_bytes': len(pickle.dumps(payload, protocol=5))}
