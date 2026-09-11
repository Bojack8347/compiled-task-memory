#!/usr/bin/env python3
"""Convert pinned original-eight deployment artifacts to plain numeric NPZ.

No checkpoint or GPU is loaded. No calibration is refitted. Legacy pickles are
decoded only by the strict, SHA-bound allowlisted loader in this directory.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from safe_legacy_loader import checked_bytes, sha256, allowed_globals, load_local_legacy

PRIMARY = ROOT/'results/review_revision/encoded_selection/primary'
OUTPUT = ROOT/'results/review_revision/failure_mechanism/prepared'
PROTOCOL_SHA256 = 'bce993379dc789d30defad693d911048a5814a47d78c21e6ef6d67cae82c4d09'
COMPLETION_SHA256 = 'f535d73dd56eab3cbc43897e7178fc509c55cc69efae8a21c514740a59a1476f'


def array_sha(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(str((value.dtype.str, value.shape)).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def atomic_json(path, value):
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    os.replace(temporary, path)


def load_npz(path, expected):
    import io
    with np.load(io.BytesIO(checked_bytes(path, expected)), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=None, help='Optional partial smoke conversion')
    args = parser.parse_args()
    torch.set_num_threads(4)
    protocol = json.loads(checked_bytes(PRIMARY/'protocol.json', PROTOCOL_SHA256))
    completion = json.loads(checked_bytes(PRIMARY/'completion.json', COMPLETION_SHA256))
    require(protocol['protocol_id'] == completion['protocol_id'] == 'b08d581bf3d1c334', 'Unexpected protocol')
    for name in ('frame_preprocessing.py', 'deployment_memory_revision.py'):
        checked_bytes(ROOT/name, protocol['source_sha256'][name])
    globals_map = allowed_globals()
    conditions = [r for r in protocol['conditions'] if r['cohort'] == 'original']
    expected = set(itertools.product(protocol['cohorts']['original']['datasets'], [41,42,43], ['iid','classsorted']))
    require(len(conditions) == 48 and {(r['dataset'],r['seed'],r['order']) for r in conditions} == expected,
            'Original cohort is not the expected 48 conditions')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    finished = []
    bundle_cache = {}
    for record in conditions[:args.limit]:
        key = record['condition_key']
        condition_file = PRIMARY/'conditions'/(key+'.json')
        condition_sha = completion['conditions_sha256'][key]
        condition = json.loads(checked_bytes(condition_file, condition_sha))
        for field, value in record.items():
            require(condition[field] == value, f'Protocol/condition mismatch {key}: {field}')
        require(condition['condition_complete'] and len(condition['leaf_records']) == 4, 'Incomplete condition')
        cache_path = ROOT/record['source_cache']
        if record['dataset'] not in bundle_cache:
            bundle_cache[record['dataset']] = load_local_legacy(cache_path, record['source_cache_sha256'], globals_map)
        bundle = bundle_cache[record['dataset']]
        require(bundle.name == record['dataset'], 'Cache dataset mismatch')
        original = load_local_legacy(ROOT/record['original_artifact'], record['original_artifact_sha256'], globals_map)
        encoder = original['encoder']
        require(encoder.max_features == 128, 'Unexpected encoder width')
        partition = load_npz(PRIMARY/record['preparation_file'], record['preparation_sha256'])
        test_positions = partition['test']
        arrays = {
            'normalized_test_features': encoder.normalized(bundle.raw_X_test.iloc[test_positions]),
            'test_labels': np.ascontiguousarray(np.asarray(bundle.y_test)[test_positions], dtype=np.int64),
            'test_positions': test_positions,
            'calibration_positions': partition['calibration'],
        }
        sources = {record['source_cache']: record['source_cache_sha256'],
                   record['original_artifact']: record['original_artifact_sha256'],
                   str(condition_file.relative_to(ROOT)): condition_sha,
                   str((PRIMARY/record['preparation_file']).relative_to(ROOT)): record['preparation_sha256']}
        leaf_metadata = []
        for index, leaf_record in enumerate(condition['leaf_records']):
            require(leaf_record['leaf_index'] == index, 'Leaf order changed')
            positions = partition[f'shard_{index}']
            labels = np.ascontiguousarray(np.asarray(bundle.y_train)[positions], dtype=np.int64)
            initial = load_npz(PRIMARY/leaf_record['initial_file'], leaf_record['initial_sha256'])
            selected = load_local_legacy(PRIMARY/leaf_record['selected_leaf_file'], leaf_record['selected_leaf_sha256'], globals_map)
            compiled = load_local_legacy(PRIMARY/leaf_record['compiled_leaf_file'], leaf_record['compiled_leaf_sha256'], globals_map)
            for prefix in ('initial', 'selected_leaf', 'compiled_leaf'):
                sources[str((PRIMARY/leaf_record[prefix+'_file']).relative_to(ROOT))] = leaf_record[prefix+'_sha256']
            np.testing.assert_array_equal(initial['local_positions'], partition[f'initial_{index}'])
            np.testing.assert_array_equal(initial['global_positions'], positions[initial['local_positions']])
            np.testing.assert_array_equal(initial['labels'], labels[initial['local_positions']].astype(np.float32))
            np.testing.assert_array_equal(initial['tokens'], selected.tokens.numpy())
            np.testing.assert_array_equal(initial['labels'], selected.labels.numpy())
            np.testing.assert_array_equal(initial['labels'], compiled.labels.numpy())
            require(selected.fingerprint() == leaf_record['provenance']['selected_fingerprint'], 'Selected fingerprint differs')
            require(compiled.fingerprint() == leaf_record['provenance']['compiled_fingerprint'], 'Compiled fingerprint differs')
            for field in ('tokens', 'labels'):
                require(array_sha(initial[field]) == leaf_record['provenance']['initial_'+field+'_sha256'], 'Initial array hash differs')
            arrays.update({
                f'shard_{index}_features': encoder.normalized(bundle.raw_X_train.iloc[positions]),
                f'shard_{index}_labels': labels,
                f'shard_{index}_positions': positions,
                f'initial_{index}_indices': initial['local_positions'],
                f'initial_{index}_global_positions': initial['global_positions'],
                f'initial_{index}_tokens': initial['tokens'],
                f'initial_{index}_labels': initial['labels'],
                f'compiled_{index}_tokens': compiled.tokens.numpy().copy(),
                f'compiled_{index}_labels': compiled.labels.numpy().copy(),
            })
            counts = np.bincount(labels, minlength=record['n_classes'])
            initial_counts = np.bincount(initial['labels'].astype(np.int64), minlength=record['n_classes'])
            leaf_metadata.append({'leaf_index': index, 'leaf_seed': selected.compile_seed,
                'source_rows': len(labels), 'class_counts': counts.tolist(),
                'initial_class_counts': initial_counts.tolist(), 'class_coverage': int(np.count_nonzero(counts)),
                'missing_classes': np.flatnonzero(counts == 0).tolist(),
                'initialization_tokens_and_labels_exact': True,
                'compiled_labels_unchanged_exact': True,
                'tokens_displacement_l2': float(np.linalg.norm(arrays[f'compiled_{index}_tokens']-initial['tokens']))})
        for name, array in arrays.items():
            require(array.dtype.kind in 'iufb' and np.isfinite(array).all(), 'Non-numeric/nonfinite fixture: '+name)
        require(len(arrays) == 40, 'Unexpected fixture schema')
        destination = OUTPUT/(key+'.npz')
        temporary = OUTPUT/(key+'.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, destination)
        metadata = {'condition_key': key, 'cohort': 'original', 'dataset': record['dataset'],
            'seed': record['seed'], 'order': record['order'], 'n_classes': record['n_classes'],
            'n_test': record['n_test'], 'parent_protocol_id': protocol['protocol_id'],
            'parent_protocol_sha256': PROTOCOL_SHA256, 'parent_completion_sha256': COMPLETION_SHA256,
            'fixture_file': destination.name, 'fixture_sha256': sha256(destination),
            'normalization': 'Exact saved CalibrationEncoder.normalized; no refit or checkpoint loaded',
            'legacy_loading': 'Pinned SHA256 plus explicit globals allowlist; torch storage weights_only=True on CPU',
            'source_sha256': sources, 'leaf_records': leaf_metadata,
            'arrays': {name: {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': array_sha(value)}
                       for name, value in arrays.items()}}
        metadata_file = OUTPUT/(key+'.json')
        atomic_json(metadata_file, metadata)
        finished.append({'condition_key': key, 'fixture_file': destination.name, 'fixture_sha256': sha256(destination),
                         'metadata_file': metadata_file.name, 'metadata_sha256': sha256(metadata_file)})
        print(f'Prepared {len(finished)}/48 {key}', flush=True)
    result = {'complete': len(finished) == 48, 'expected_conditions': 48, 'conditions_prepared': len(finished),
              'expected_leaves': 192, 'leaves_prepared': len(finished)*4,
              'parent_protocol_sha256': PROTOCOL_SHA256, 'parent_completion_sha256': COMPLETION_SHA256,
              'script_sha256': sha256(Path(__file__)), 'loader_sha256': sha256(HERE/'safe_legacy_loader.py'),
              'conditions': finished}
    atomic_json(OUTPUT/('completion.json' if len(finished) == 48 else 'partial_completion.json'), result)
    print(json.dumps({k:v for k,v in result.items() if k != 'conditions'}), flush=True)


if __name__ == '__main__':
    main()
