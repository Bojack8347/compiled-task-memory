#!/usr/bin/env python3
"""Source-bound numeric fixtures; no model loading and no performance selection."""
from __future__ import annotations
import csv
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from regression_runtime import ROOT, HERE, BASE, ARMS, ah, arrays, dump, save, sha
sys.path.insert(0, str(ROOT / 'experiments/revision_mechanism_2026_09_09'))
from deployment_memory_revision import CalibrationEncoder, ordered_stratified_indices
from prepare_confirmation import export_encoder
META = HERE / 'dataset_feasibility_metadata.json'
DOC = HERE / 'PREFLIGHT_PROTOCOL.md'
NS = {'o': 'http://openml.org/openml'}


def quantiles(y):
    return np.asarray(pd.qcut(y, q=min(10, max(2, len(np.unique(y)) // 4)), labels=False, duplicates='drop'), np.int64)


def split_source(record):
    for p, digest in record['source_sha256'].items():
        assert sha(ROOT / p) == digest
    paths = record['source_paths']; task = ET.parse(ROOT / paths['task_xml']).getroot()
    assert int(task.find('.//o:data_set_id', NS).text) == record['dataset_id']
    assert task.find('.//o:target_feature', NS).text == record['target']
    table = pd.read_parquet(ROOT / paths['parquet'])
    raw_y = pd.to_numeric(table[record['target']], errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
    finite = np.isfinite(raw_y); y32 = raw_y.astype(np.float32)
    assert np.isfinite(y32[finite]).all()
    official = {'TRAIN': [], 'TEST': []}
    with (ROOT / paths['splits_arff']).open() as stream:
        for line in stream:
            if line.strip().lower() == '@data': break
        for row in csv.reader(stream):
            if len(row) == 4 and row[2] == '0' and row[3] == '0': official[row[0]].append(int(row[1]))
    train0 = np.asarray(official['TRAIN'], np.int64); test0 = np.asarray(official['TEST'], np.int64)
    train = train0[finite[train0]]; test = test0[finite[test0]]
    cap = np.arange(len(train), dtype=np.int64)
    if len(train) > 16000:
        cap, _ = train_test_split(cap, train_size=16000, stratify=quantiles(y32[train]), random_state=2027)
    train = train[cap]
    cal0, pool = train_test_split(np.arange(len(train)), train_size=512, stratify=quantiles(y32[train]), random_state=2027)
    cal = np.sort(cal0)
    assert ah(train) == record['capped_train_raw_rows_sha256']
    assert ah(test) == record['official_test_raw_rows_sha256']
    assert record['calibration_positions_sha256'] in (ah(cal), ah(cal0))
    # Outcome-independent uniform test subsampling; all arms share this panel.
    panel = np.arange(len(test), dtype=np.int64)
    if len(panel) > 2000: panel = np.sort(np.random.default_rng(4040).choice(len(test), 2000, replace=False))
    features_path = BASE / 'raw_metadata' / f"{record['dataset_id']}_features.xml"
    ignored = []
    for node in ET.parse(features_path).getroot().findall('o:feature', NS):
        if any(node.find('o:' + flag, NS) is not None and node.find('o:' + flag, NS).text == 'true'
               for flag in ['is_ignore', 'is_row_identifier']): ignored.append(node.find('o:name', NS).text)
    frame = table.drop(columns=list(dict.fromkeys([record['target'], *ignored])))
    return {'train_rows': train, 'official_train_rows': train0, 'official_test_rows': test0,
            'test_rows': test, 'cap_indices': cap, 'calibration': cal, 'pool': pool, 'test_panel': panel,
            'train_raw_y': raw_y[train], 'test_raw_y': raw_y[test], 'train_selection_y32': y32[train],
            'train_frame': frame.iloc[train].reset_index(drop=True),
            'test_frame': frame.iloc[test].reset_index(drop=True),
            'features_path': features_path, 'ignored_features': ignored, 'feature_names': list(frame.columns)}


def make_condition(record, split, normalized, test_x, scale, mu, seed):
    y = split['train_raw_y']; pool = split['pool']
    tie = np.random.default_rng(seed).uniform(size=len(pool))
    order = pool[np.lexsort((tie, y[pool]))]
    parts = np.array_split(order, 4)
    assert min(map(len, parts)) >= 512
    n = len(parts[0]); compile_seed = seed * 10000
    strata = np.empty(n, np.int64)
    for i, positions in enumerate(np.array_split(np.arange(n), 10)): strata[positions] = i
    initial = ordered_stratified_indices(strata, 512, compile_seed)
    assert len(np.unique(initial)) == 512
    rng = np.random.default_rng(compile_seed + 23001)
    outgoing = rng.permutation(np.setdiff1d(np.arange(n), initial))
    streams = [rng.permutation(np.flatnonzero(y[parts[i]] > y[parts[0]].max())) for i in [1, 2, 3]]
    q5 = int(round(.05 * n)); q1 = int(round(.01 * n))
    assert 0 < q1 < q5 <= len(outgoing)
    assert all(len(v) >= (q5 + 2) // 3 for v in streams)
    donors = np.asarray([(1 + j % 3, streams[j % 3][j // 3]) for j in range(q5)], np.int64)
    key = f"{record['dataset']}--s{seed}--targetsorted"; dest = BASE / 'prepared' / key
    source = {'normalized_train': normalized, 'normalized_test': test_x,
              'train_raw_y': y, 'test_raw_y': split['test_raw_y'][split['test_panel']],
              'train_scaled_y': ((y - mu) / scale).astype(np.float32),
              'train_raw_rows': split['train_rows'], 'test_raw_rows': split['test_rows'][split['test_panel']],
              'calibration': split['calibration'], 'test_panel': split['test_panel'],
              'target_mean': np.asarray(mu, np.float64), 'target_scale': np.asarray(scale, np.float64),
              'original_initial_indices': initial, 'original_strata': strata,
              'outgoing_stream': outgoing, 'donor_stream': donors}
    for i, part in enumerate(parts): source[f'shard_{i}_positions'] = part
    save(dest / 'source.npz', **source)
    arm_meta = {}
    for arm, dose in zip(ARMS, [0, q1, q5, q5]):
        new_parts = [v.copy() for v in parts]; arm_strata = strata.copy()
        for j, (i, k) in zip(outgoing[:dose], donors[:dose]):
            new_parts[0][j], new_parts[i][k] = new_parts[i][k], new_parts[0][j]
            arm_strata[j] = 9 + i
        first = new_parts[0]
        idx = initial.copy() if arm != ARMS[-1] else ordered_stratified_indices(arm_strata, 512, compile_seed)
        assert np.array_equal(first[initial], parts[0][initial])
        assert np.array_equal(np.sort(np.concatenate(new_parts)), np.sort(order))
        assert np.all(y[first[outgoing[:dose]]] > y[parts[0]].max())
        assert np.array_equal(normalized[first[initial]], normalized[parts[0][initial]])
        if arm == ARMS[-1]:
            for k in [128, 256, 512]: assert set(arm_strata[idx[:k]]) == set(range(13))
        a = {'positions': first, 'features': normalized[first], 'raw_y': y[first],
             'scaled_y': source['train_scaled_y'][first], 'initial_indices': idx,
             'strata': arm_strata, 'replaced_positions': outgoing[:dose], 'donor_positions': donors[:dose]}
        for i in [1, 2, 3]: a[f'counterfactual_shard_{i}_positions'] = new_parts[i]
        save(dest / (arm + '.npz'), **a)
        reloaded = arrays(dest / (arm + '.npz'))
        assert all(np.array_equal(reloaded[k], v) for k, v in a.items())
        arm_meta[arm] = {'sha256': sha(dest / (arm + '.npz')), 'swapped_rows': dose,
                         'initial_prefix_strata': {str(k): np.bincount(arm_strata[idx[:k]], minlength=13).tolist() for k in [128, 256, 512]}}
    info = {'dataset': record['dataset'], 'task_id': record['task_id'], 'seed': seed, 'condition_key': key,
            'source_sha256': sha(dest / 'source.npz'), 'arms': arm_meta, 'shard_sizes': list(map(len, parts)),
            'target_mean': mu, 'target_scale': scale, 'strict_donor_candidates': list(map(len, streams)),
            'train_tail_counts': [int(np.sum(source['train_scaled_y'] < -10)), int(np.sum(source['train_scaled_y'] > 10))],
            'test_tail_counts': [int(np.sum((source['test_raw_y'] - mu) / scale < -10)), int(np.sum((source['test_raw_y'] - mu) / scale > 10))]}
    dump(dest / 'preparation.json', info)
    print('PREPARED', key, flush=True)
    return info


def main():
    metadata = json.loads(META.read_text()); records = [r for r in metadata['records'] if r['eligible']]
    assert len(records) == 8 and len(metadata['records']) == 13
    deps = [Path(__file__), HERE / 'regression_runtime.py', DOC, META, ROOT / 'deployment_memory_revision.py',
            ROOT / 'frame_preprocessing.py', ROOT / 'experiments/revision_mechanism_2026_09_09/prepare_confirmation.py',
            ROOT / '.venv/lib/python3.12/site-packages/tabdpt/utils.py', BASE / 'raw_metadata/downloads.json']
    protocol = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in deps},
                'datasets': [r['dataset'] for r in records], 'seeds': [41, 42, 43], 'arms': ARMS,
                'scope': 'All eligible fixtures; only parity and the one-condition smoke are executed by this preflight.'}
    assert not (BASE / 'preparation_protocol.json').exists(), 'Do not overwrite a sealed preparation.'
    dump(BASE / 'preparation_protocol.json', protocol)
    all_conditions = []; dataset_bindings = {}
    for record in records:
        split = split_source(record); y = split['train_raw_y']; cal = split['calibration']
        mu = float(y[cal].mean(dtype=np.float64)); std = float(y[cal].std(ddof=1, dtype=np.float64))
        assert std > 0 and np.isfinite(std); scale = std + 1e-6
        encoder = CalibrationEncoder.fit(split['train_frame'].iloc[cal], SimpleNamespace(max_features=128, model=SimpleNamespace(clip_sigma=8.)))
        state = BASE / 'calibration_state' / record['dataset']; export_encoder(encoder, state)
        normalized = encoder.normalized(split['train_frame'])
        test_x = encoder.normalized(split['test_frame'].iloc[split['test_panel']])
        assert np.isfinite(normalized).all() and np.isfinite(test_x).all()
        ds = BASE / 'splits' / (record['dataset'] + '.npz')
        save(ds, **{k: v for k, v in split.items() if isinstance(v, np.ndarray)})
        dataset_bindings[record['dataset']] = {'split_sha256': sha(ds), 'features_metadata_path': str(split['features_path'].relative_to(ROOT)),
                'features_metadata_sha256': sha(split['features_path']), 'ignored_features': split['ignored_features'],
                'feature_names': split['feature_names'], 'encoder_json_sha256': sha(state.with_suffix('.json')),
                'encoder_npz_sha256': sha(state.with_suffix('.npz'))}
        all_conditions.extend(make_condition(record, split, normalized, test_x, scale, mu, seed) for seed in [41, 42, 43])
    assert len(all_conditions) == 24
    dump(BASE / 'prepared/completion.json', {'complete': True, 'conditions': all_conditions, 'datasets': dataset_bindings,
         'preparation_protocol_sha256': sha(BASE / 'preparation_protocol.json'),
         'condition_json_sha256': {r['condition_key']: sha(BASE / 'prepared' / r['condition_key'] / 'preparation.json') for r in all_conditions}})
    print('COMPLETE 8 datasets; 24 conditions; 96 arm fixtures', flush=True)


if __name__ == '__main__': main()
