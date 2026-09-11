#!/usr/bin/env python3
"""Fresh-process artifact verification and paired endpoint serving/removal costs.

This process loads serving artifacts and separate held-out query fixtures only.
It does not load a training dataset or fit preprocessing, slots, or model weights.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'experiments/revision_2026_09_08_comments'))

import numpy as np
import pandas as pd
import torch

from deployment_memory_revision import DeploymentMemory, LeafMemory, synchronize
from root_union_memory import UnionMemory

OBJECTIVES = ('encoded_selected', 'compiled_kl')
MODES = ('root512', 'full_union')
ARMS = tuple((objective, mode) for objective in OBJECTIVES for mode in MODES)
LEVELS = (128, 256, 512)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def frame_hash(frame):
    schema = {'columns': [str(c) for c in frame.columns],
              'dtypes': [str(d) for d in frame.dtypes],
              'index_names': [str(n) for n in frame.index.names],
              'shape': list(frame.shape)}
    h = hashlib.sha256(json.dumps(schema, sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def check_file(run, record, field):
    path = run / record[field + '_file']
    if sha(path) != record[field + '_sha256']:
        raise AssertionError(f'Changed {field} file: {path}')
    return path


def clone_root(source):
    out = DeploymentMemory(source.encoder, source.n_classes, source.levels, source.merge_seed)
    out.leaves = {key: LeafMemory(leaf.leaf_id, leaf.tokens.clone(), leaf.labels.clone(),
                                leaf.rows_compiled, leaf.compile_seed)
                  for key, leaf in source.leaves.items()}
    out.rebuild()
    return out


def fingerprints(memory):
    if isinstance(memory, UnionMemory):
        return memory.fingerprints()
    return {key: leaf.fingerprint() for key, leaf in memory.leaves.items()}


def compact_tensor(tensor):
    assert tensor.dtype == torch.float32 and tensor.is_contiguous()
    assert tensor.storage_offset() == 0
    assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()


def check_compact(memory):
    if isinstance(memory, UnionMemory):
        tensors = [memory.tokens, memory.labels]
    else:
        tensors = [memory.root_tokens, memory.root_labels]
        for leaf in memory.leaves.values():
            tensors.extend([leaf.tokens, leaf.labels])
    pointers = []
    for tensor in tensors:
        compact_tensor(tensor)
        pointers.append(tensor.untyped_storage().data_ptr())
    assert len(pointers) == len(set(pointers)), 'Duplicate serving tensor storage'


def nvidia():
    p = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=False)
    return {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr}


def protocol_for(run):
    original = json.loads((run / 'protocol.json').read_text())
    checkpoint_manifest = ROOT / 'results/review_revision/modern_checkpoint_manifest.json'
    checkpoint = json.loads(checkpoint_manifest.read_text())['checkpoints'][0]
    assert sha(checkpoint['workspace_path']) == checkpoint['sha256']
    expected_hf_home = ROOT / '.cache/huggingface'
    if Path(os.environ.get('HF_HOME', '')).resolve() != expected_hf_home:
        raise RuntimeError('Set HF_HOME to the checked workspace .cache/huggingface directory')
    conditions = []
    for record in original['conditions']:
        path = run / 'conditions' / (record['condition_key'] + '.json')
        condition = json.loads(path.read_text())
        if not condition.get('condition_complete'):
            raise AssertionError(f'Incomplete source condition: {path}')
        assert len(condition['states']) == 5
        check_file(run, record, 'fixture')
        for state in condition['states']:
            check_file(run, state, 'probe')
            for artifact in state['artifacts'].values():
                check_file(run, artifact, 'root')
                check_file(run, artifact, 'union')
        conditions.append({**record, 'condition_file': str(path.relative_to(run)),
                           'condition_sha256': sha(path)})
    sources = [Path(__file__), ROOT / 'encoded_selection_revision.py', ROOT / 'deployment_memory_revision.py',
               ROOT / 'latent_context_runtime.py', ROOT / 'frame_preprocessing.py',
               ROOT / 'experiments/revision_2026_09_08_comments/root_union_memory.py']
    return {'version': 'paired-encoded-compiled-serving-v1',
            'source_protocol_sha256': sha(run / 'protocol.json'),
            'checkpoint': checkpoint,
            'written_protocol_sha256': sha(HERE / 'PROTOCOL.md'),
            'source_hashes': {str(p.relative_to(ROOT)): sha(p) for p in sources},
            'conditions': conditions, 'warmups': 2, 'repeats': 5,
            'batch_sizes': [1, 1000], 'cpu_threads': 10,
            'precision': 'bf16_flash', 'query_chunk': 1024,
            'timed_states': ['arrival_3', 'delete_batch0'],
            'timed_modes': list(MODES), 'parity_all_five_states_all_prefixes': True,
            'query_policy': 'B1 first row; B1000 first 1000 deterministic capped test rows, repeated modulo only if fewer than 1000.',
            'timing': 'Raw frame through fixed preprocessing, FP32 encoding, BF16 transformer; synchronized perf_counter; rotating objective/representation order.',
            'removal': 'Fresh clone outside timer; complete batch-0 removal plus root rebuild or compact union allocation; synchronization included.',
            'retained_state': 'Independent deployment representation; shared checkpoint and inference workspace excluded; fixtures excluded.',
            'training_dataset_loaded': False}


def measure_condition(run, record, runtime, protocol, index):
    source_path = run / record['condition_file']
    assert sha(source_path) == record['condition_sha256']
    condition = json.loads(source_path.read_text())
    fixture_path = check_file(run, record, 'fixture')
    with fixture_path.open('rb') as f:
        fixture = pickle.load(f)
    frame = fixture['raw_test_frame']
    probe_frame = frame.iloc[:32]
    identity = {key: record[key] for key in ('condition_key', 'cohort', 'dataset', 'seed', 'order')}
    parity, timing_rows, deletion_rows, removal_parity = [], [], [], []
    removed = {}
    for state in condition['states']:
        arrays = np.load(check_file(run, state, 'probe'), allow_pickle=False)
        models, predictors = {}, {}
        for objective in OBJECTIVES:
            paths = state['artifacts'][objective]
            root = DeploymentMemory.load(check_file(run, paths, 'root'), runtime.device)
            union = UnionMemory.load(check_file(run, paths, 'union'), runtime.device)
            assert fingerprints(root) == fingerprints(union)
            check_compact(root); check_compact(union)
            runtime._deployment_n_classes = root.n_classes
            models[(objective, 'root512')] = root
            models[(objective, 'full_union')] = union
            predictors[(objective, 'root512')] = lambda raw, m=root: m.predict(raw, runtime, 512)
            predictors[(objective, 'full_union')] = lambda raw, m=union: m.predict(raw, runtime)
            for mode in ('root128', 'root256', 'root512', 'full_union'):
                model = union if mode == 'full_union' else root
                actual = (model.predict(probe_frame, runtime) if mode == 'full_union'
                          else model.predict(probe_frame, runtime, int(mode[4:]))).detach().float().cpu().numpy()
                expected = arrays[objective + '_' + mode]
                assert actual.shape == expected.shape
                error = float(np.max(np.abs(actual - expected)))
                if not np.isfinite(error) or error > 1e-6:
                    raise AssertionError(f'Fresh-process parity failure {identity} {state["state_key"]} {objective} {mode}: {error}')
                parity.append({**identity, 'state_key': state['state_key'], 'objective': objective,
                               'mode': mode, 'max_logprob_error': error})
                if state['state_key'] == 'delete_batch0':
                    removed_model = removed[(objective, 'full_union' if mode == 'full_union' else 'root512')]
                    assert fingerprints(removed_model) == fingerprints(model)
                    if mode == 'full_union':
                        assert torch.equal(removed_model.tokens, model.tokens)
                        assert torch.equal(removed_model.labels, model.labels)
                        removed_lp = removed_model.predict(probe_frame, runtime)
                    else:
                        assert torch.equal(removed_model.root_tokens, model.root_tokens)
                        assert torch.equal(removed_model.root_labels, model.root_labels)
                        assert removed_model.root_lineage == model.root_lineage
                        removed_lp = removed_model.predict(probe_frame, runtime, int(mode[4:]))
                    deletion_error = float(np.max(np.abs(removed_lp.detach().float().cpu().numpy() - expected)))
                    assert deletion_error <= 1e-6
                    removal_parity.append({**identity, 'objective': objective, 'mode': mode,
                                           'max_logprob_error': deletion_error})
        arrays.close()
        if state['state_key'] in protocol['timed_states']:
            for size in protocol['batch_sizes']:
                raw = frame.iloc[np.arange(size) % len(frame)]
                samples = {key: [] for key in ARMS}
                for iteration in range(protocol['warmups'] + protocol['repeats']):
                    offset = (iteration + index) % len(ARMS)
                    for key in ARMS[offset:] + ARMS[:offset]:
                        synchronize(); start = time.perf_counter()
                        output = predictors[key](raw)
                        synchronize(); elapsed = time.perf_counter() - start
                        if iteration >= protocol['warmups']:
                            samples[key].append(elapsed)
                        del output
                for (objective, mode), elapsed in samples.items():
                    timing_rows.append({**identity, 'state_key': state['state_key'],
                                        'objective': objective, 'mode': mode, 'batch_size': size,
                                        'samples_seconds': elapsed, 'median_seconds': statistics.median(elapsed),
                                        'raw_query_frame_sha256': frame_hash(raw),
                                        'n_query_rows': len(raw), 'n_unique_source_rows': min(size, len(frame))})
        if state['state_key'] == 'arrival_3':
            samples = {key: [] for key in ARMS}
            peaks = {key: [] for key in ARMS}
            for iteration in range(protocol['warmups'] + protocol['repeats']):
                offset = (iteration + index) % len(ARMS)
                for key in ARMS[offset:] + ARMS[:offset]:
                    base = models[key]
                    copy = base.clone() if key[1] == 'full_union' else clone_root(base)
                    synchronize()
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    copy.delete('batch-0')
                    synchronize(); elapsed = time.perf_counter() - start
                    peak = torch.cuda.max_memory_allocated() - allocated
                    check_compact(copy)
                    surviving = {k: v for k, v in fingerprints(base).items() if k != 'batch-0'}
                    assert fingerprints(copy) == surviving
                    if iteration >= protocol['warmups']:
                        samples[key].append(elapsed); peaks[key].append(int(peak))
                    removed[key] = copy
            for (objective, mode), elapsed in samples.items():
                deletion_rows.append({**identity, 'objective': objective, 'mode': mode,
                                      'samples_seconds': elapsed, 'median_seconds': statistics.median(elapsed),
                                      'peak_extra_allocated_bytes': peaks[(objective, mode)]})
        del predictors, models, root, union
    assert len(parity) == 40 and len(timing_rows) == 16 and len(deletion_rows) == 4
    assert len(removal_parity) == 8
    return {**identity, 'passed': True, 'fresh_process': True, 'training_dataset_loaded': False,
            'source_condition_sha256': record['condition_sha256'],
            'probe_parity': parity, 'serving': timing_rows, 'removal': deletion_rows,
            'removal_parity': removal_parity, 'probe_raw_frame_sha256': frame_hash(probe_frame)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve(); out = run / 'serving'
    protocol = protocol_for(run)
    protocol_path = out / 'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, 'Cost protocol changed on resume'
    else:
        atomic_json(protocol, protocol_path)
    torch.set_num_threads(protocol['cpu_threads'])
    info = {'started_unix': time.time(), 'pid': os.getpid(), 'python': sys.version,
            'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
            'nvidia_before': nvidia(), 'source_protocol_sha256': sha(run / 'protocol.json'),
            'serving_protocol_sha256': sha(protocol_path),
            'environment': {k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}}
    atomic_json(info, out / 'run_info.json')
    from encoded_selection_revision import load_pinned_runtime
    runtime = load_pinned_runtime(protocol['checkpoint']['workspace_path'], protocol['checkpoint']['sha256'])
    info['actual_loaded_checkpoint'] = runtime._encoded_selection_checkpoint
    info['device_name'] = torch.cuda.get_device_name()
    info['runtime'] = {'d': runtime.d, 'max_features': runtime.max_features,
                       'num_threads': torch.get_num_threads()}
    completed = []
    for index, record in enumerate(protocol['conditions']):
        path = out / 'conditions' / (record['condition_key'] + '.json')
        if path.exists():
            result = json.loads(path.read_text())
            assert result['passed'] and result['serving_protocol_sha256'] == sha(protocol_path)
            assert result['source_condition_sha256'] == record['condition_sha256']
        else:
            result = measure_condition(run, record, runtime, protocol, index)
            result['serving_protocol_sha256'] = sha(protocol_path)
            atomic_json(result, path)
        completed.append(result)
        print(json.dumps({'completed': index + 1, 'total': len(protocol['conditions']),
                          'condition': record['condition_key'],
                          'max_probe_error': max(r['max_logprob_error'] for r in result['probe_parity'])}), flush=True)
        gc.collect(); torch.cuda.empty_cache()
    raw = []
    for result in completed:
        for operation, field in [('serving', 'serving'), ('removal', 'removal')]:
            for row in result[field]:
                for repeat, seconds in enumerate(row['samples_seconds']):
                    raw.append({**{k: row.get(k) for k in ('cohort', 'dataset', 'seed', 'order', 'state_key', 'objective', 'mode', 'batch_size')},
                                'operation': operation, 'repeat': repeat, 'seconds': seconds})
    pd.DataFrame(raw).to_csv(out / 'timing_raw.csv', index=False)
    info.update(finished_unix=time.time(), nvidia_after=nvidia(), completed=True)
    atomic_json(info, out / 'run_info.json')
    summary = {'completed_conditions': len(completed), 'serving_calls': sum(len(r['serving']) * 5 for r in completed),
               'removal_calls': sum(len(r['removal']) * 5 for r in completed),
               'probe_checks': sum(len(r['probe_parity']) for r in completed),
               'removal_probe_checks': sum(len(r['removal_parity']) for r in completed),
               'max_probe_error': max(p['max_logprob_error'] for r in completed for p in r['probe_parity']),
               'max_removal_probe_error': max(p['max_logprob_error'] for r in completed for p in r['removal_parity']),
               'serving_protocol_sha256': sha(protocol_path), 'passed': True}
    atomic_json(summary, out / 'completion.json')
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
