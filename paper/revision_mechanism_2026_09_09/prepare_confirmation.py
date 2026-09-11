#!/usr/bin/env python3
"""Numeric, calibration-only fixtures for the sealed six-family confirmation.

No model is loaded and no predictions are computed. Only official OpenML
Parquet files and JSON metadata are read; this module never reads pickle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from deployment_memory_revision import CalibrationEncoder, ordered_stratified_indices

OUT = ROOT / 'results/review_revision/mechanism_confirmation'
SELECTION_SHA = '0bda931e75525c2fc486d0814ac68b86e82760107a2ff46fc66ea63db7161d40'
SEEDS = [41, 42, 43]
SELECTED = [24, 1046, 1116, 1120, 1471, 1486]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ah(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode() + a.tobytes()).hexdigest()


def dump(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)


def save(p, **arrays):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    assert all(np.asarray(v).dtype.kind != 'O' for v in arrays.values())
    tmp = p.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **arrays); os.replace(tmp, p)


def json_scalar(v):
    if isinstance(v, np.generic):
        v = v.item()
    assert isinstance(v, (str, int, float, bool)) or v is None, type(v)
    return v


def export_encoder(encoder, dest):
    names = ['scaler_mean', 'scaler_scale', 'first_lower', 'first_upper',
             'norm_mean', 'norm_scale', 'last_lower', 'last_upper']
    arrays = {n: getattr(encoder, n) for n in names}
    f = encoder.frame_transformer
    state = {'max_features': encoder.max_features, 'clip_sigma': 8.0,
             'frame': {'columns': list(f.columns_), 'raw_feature_count': f.raw_feature_count,
                       'feature_count': f.feature_count, 'max_features': f.max_features,
                       'random_state': f.random_state, 'version': f.version,
                       'category_maps': {str(c): [[json_scalar(v), int(k)] for v, k in m.items()]
                                         for c, m in f.category_maps_.items()},
                       'medians': f.medians_, 'has_pca': f.pca_ is not None}}
    if f.pca_ is not None:
        arrays.update(pca_components=f.pca_.components_, pca_mean=f.pca_.mean_,
                      pca_explained_variance=f.pca_.explained_variance_,
                      pca_explained_variance_ratio=f.pca_.explained_variance_ratio_,
                      pca_singular_values=f.pca_.singular_values_)
        state['frame']['pca_n_components'] = int(f.pca_.n_components_)
    save(dest.with_suffix('.npz'), **arrays)
    dump(dest.with_suffix('.json'), state)


def download(row):
    path = OUT / 'raw' / f"openml_{row['openml_id']}.parquet"
    side = path.with_suffix('.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert side.exists() and json.loads(side.read_text())['sha256'] == sha(path)
        return path
    url = row['parquet_url']
    assert url.startswith('https://data.openml.org/datasets/')
    start = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    tmp = path.with_suffix('.part'); tmp.write_bytes(response.content)
    assert tmp.read_bytes()[:4] == b'PAR1' and tmp.read_bytes()[-4:] == b'PAR1'
    os.replace(tmp, path)
    dump(side, {'openml_id': row['openml_id'], 'url': url, 'download_started_utc': start,
                'bytes': path.stat().st_size, 'sha256': sha(path),
                'selection_sha256': SELECTION_SHA})
    return path


def source_split(row):
    did = row['openml_id']; path = download(row)
    frame = pd.read_parquet(path)
    metadata = json.loads((OUT / 'metadata' / f'{did}_features.json').read_text())
    fields = metadata['data_features']['feature']
    target = row['target']
    ignored = [f['name'] for f in fields if f.get('is_ignore') == 'true'
               or f.get('is_row_identifier') == 'true']
    assert target in frame.columns
    positions = np.flatnonzero(frame[target].notna().to_numpy()).astype(np.int64)
    raw_labels = frame[target].iloc[positions].astype(str).to_numpy()
    assert len(np.unique(raw_labels)) == 2
    train, test = train_test_split(np.arange(len(positions)), test_size=.2,
                                  stratify=raw_labels, random_state=2027)
    if len(train) > 16000:
        train, _ = train_test_split(train, train_size=16000, stratify=raw_labels[train],
                                    random_state=2027)
    if len(test) > 2000:
        test, _ = train_test_split(test, train_size=2000, stratify=raw_labels[test],
                                   random_state=2027)
    classes, counts = np.unique(raw_labels[train], return_counts=True)
    label_order = sorted(zip(classes.tolist(), counts.tolist()), key=lambda z: (-z[1], z[0]))
    mapping = {label: i for i, (label, _) in enumerate(label_order)}
    labels = np.array([mapping[label] for label in raw_labels], dtype=np.int64)
    frame = frame.drop(columns=[target, *ignored]).iloc[positions].reset_index(drop=True)
    info = {'openml_id': did, 'name': row['name'], 'source_parquet_sha256': sha(path),
            'source_parquet': str(path.relative_to(ROOT)), 'official_ignored_features': ignored,
            'feature_names': list(frame.columns), 'raw_rows': int(len(positions)),
            'missing_target_rows_removed': int(len(pd.read_parquet(path)) - len(positions)),
            'train_rows': int(len(train)), 'test_rows': int(len(test)),
            'label_mapping': mapping, 'training_class_counts': np.bincount(labels[train], minlength=2).tolist(),
            'split_seed': 2027, 'train_cap': 16000, 'test_cap': 2000,
            'training_positions_sha256': ah(positions[train]), 'test_positions_sha256': ah(positions[test]),
            'mapping_rule': 'Majority class in fixed capped training pool maps to0; lexical tie break.'}
    assert not np.intersect1d(positions[train], positions[test]).size
    save(OUT / 'splits' / f"{row['name']}.npz", train_positions=positions[train],
         test_positions=positions[test], train_labels=labels[train], test_labels=labels[test])
    dump(OUT / 'splits' / f"{row['name']}.json", info)
    return frame.iloc[train].reset_index(drop=True), frame.iloc[test].reset_index(drop=True), \
        labels[train], labels[test], positions[train], positions[test], info


def condition(row, seed, split):
    train, test, y, test_y, pos, test_pos, info = split
    name = row['name']; key = f'{name}--s{seed}--classsorted'
    dest = OUT / 'prepared' / key
    if dest.with_suffix('.json').exists():
        old = json.loads(dest.with_suffix('.json').read_text())
        assert sha(dest.with_suffix('.npz')) == old['npz_sha256']
        return old
    cal = ordered_stratified_indices(y, 512, seed)
    remaining = np.setdiff1d(np.arange(len(y)), cal)
    # Original global row position breaks class ties, never features or outcomes.
    order = remaining[np.lexsort((pos[remaining], y[remaining]))]
    parts = np.array_split(order, 4)
    counts = [np.bincount(y[p], minlength=2).tolist() for p in parts]
    complete = [sum(c > 0 for c in v) == 2 for v in counts]
    eligibility = len(cal) == 512 and min(map(len, parts)) >= 512 and counts[0][1] == 0 and sum(complete) == 1
    if not eligibility:
        failure = {'condition_key': key, 'eligible': False, 'shard_counts': counts,
                   'reason': 'Fixed structural criterion failed; no reseeding or replacement.'}
        dump(OUT / 'structural_failures' / f'{key}.json', failure)
        return failure
    # Public immutable runtime uses default clip_sigma8 and max_features128.
    stub = SimpleNamespace(max_features=128, model=SimpleNamespace(clip_sigma=8.0))
    encoder = CalibrationEncoder.fit(train.iloc[cal], stub)
    norm_train = encoder.normalized(train)
    norm_test = encoder.normalized(test)
    export_encoder(encoder, OUT / 'calibration_state' / key)
    initial = [ordered_stratified_indices(y[p], 512, seed * 10000 + i)
               for i, p in enumerate(parts)]
    arrays = {'normalized_test_features': norm_test, 'test_labels': test_y,
              'test_positions': test_pos, 'calibration_positions': pos[cal],
              'calibration_labels': y[cal], 'normalized_calibration_features': norm_train[cal]}
    shard_x = []; shard_y = []; shard_pos = []
    for i, p in enumerate(parts):
        shard_x.append(norm_train[p].copy()); shard_y.append(y[p].copy()); shard_pos.append(pos[p].copy())
        arrays.update({f'shard_{i}_features': shard_x[i], f'shard_{i}_labels': shard_y[i],
                       f'shard_{i}_positions': shard_pos[i], f'initial_{i}_indices': initial[i]})
    eligible = np.setdiff1d(np.arange(len(parts[0])), initial[0])
    donors = np.asarray([(i, j) for i in range(1, 4) for j in np.flatnonzero(shard_y[i] == 1)], dtype=np.int64)
    q = min(max(1, int(round(.05 * len(parts[0])))), len(eligible), len(donors))
    rng = np.random.default_rng(seed * 10000 + 23001)
    replaced = rng.permutation(eligible)[:q]
    selected_donors = donors[rng.permutation(len(donors))[:q]]
    cf_x = [v.copy() for v in shard_x]; cf_y = [v.copy() for v in shard_y]; cf_pos = [v.copy() for v in shard_pos]
    for j, (i, k) in zip(replaced, selected_donors):
        cf_x[0][j], cf_x[i][k] = shard_x[i][k], shard_x[0][j]
        cf_y[0][j], cf_y[i][k] = shard_y[i][k], shard_y[0][j]
        cf_pos[0][j], cf_pos[i][k] = shard_pos[i][k], shard_pos[0][j]
    assert np.array_equal(cf_x[0][initial[0]], shard_x[0][initial[0]])
    assert np.array_equal(cf_y[0][initial[0]], shard_y[0][initial[0]])
    assert np.array_equal(cf_pos[0][initial[0]], shard_pos[0][initial[0]])
    assert np.array_equal(np.sort(np.concatenate(cf_pos)), np.sort(np.concatenate(shard_pos)))
    original_records = {int(p): (x, int(v)) for xs, ys, ps in zip(shard_x, shard_y, shard_pos) for x, v, p in zip(xs, ys, ps)}
    for xs, ys, ps in zip(cf_x, cf_y, cf_pos):
        for x, v, p in zip(xs, ys, ps):
            original_x, original_y = original_records[int(p)]
            assert np.array_equal(x, original_x) and int(v) == original_y
    arrays.update(enriched_features=cf_x[0], enriched_labels=cf_y[0], enriched_positions=cf_pos[0],
                  enriched_initial_indices=ordered_stratified_indices(cf_y[0], 512, seed * 10000),
                  replaced_first_positions=replaced, donor_shard_and_local_positions=selected_donors)
    for i in range(1, 4):
        arrays.update({f'counterfactual_shard_{i}_features': cf_x[i],
                       f'counterfactual_shard_{i}_labels': cf_y[i],
                       f'counterfactual_shard_{i}_positions': cf_pos[i]})
    assert not np.intersect1d(np.concatenate(shard_pos), test_pos).size
    assert not np.intersect1d(np.concatenate(shard_pos), pos[cal]).size
    save(dest.with_suffix('.npz'), **arrays)
    with np.load(dest.with_suffix('.npz'), allow_pickle=False) as loaded:
        assert set(loaded.files) == set(arrays)
        assert all(np.array_equal(loaded[k], v) for k, v in arrays.items())
    record = {'condition_key': key, 'dataset': name, 'openml_id': row['openml_id'],
              'seed': seed, 'order': 'classsorted', 'eligible': True,
              'source_split': info, 'calibration_positions_sha256': ah(pos[cal]),
              'calibration_fit_rows': 512, 'calibration_clip_sigma': 8.0,
              'calibration_state_sha256': {s: sha((OUT / 'calibration_state' / key).with_suffix(s)) for s in ['.json', '.npz']},
              'shard_class_counts': counts, 'class_complete': complete,
              'enrichment_count': q, 'enrichment_fraction': q / len(parts[0]),
              'enrichment_class_counts': np.bincount(cf_y[0], minlength=2).tolist(),
              'enriched_initializer_class_counts': np.bincount(cf_y[0][arrays['enriched_initial_indices']], minlength=2).tolist(),
              'replaced_first_positions_semantics': 'local indices into first original shard',
              'donor_shard_and_local_positions_semantics': '[shard index1..3, local row index] pairs',
              'npz_sha256': sha(dest.with_suffix('.npz')),
              'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype), 'sha256': ah(v)} for k, v in arrays.items()},
              'checks': {'preserved_initial_features_labels_and_positions': True,
                         'preserved_full_four_shard_records': True,
                         'calibration_and_test_disjoint': True, 'numeric_readback_exact': True},
              'scope': 'Offline counterfactual swaps use later training shards; not an online deployment policy.'}
    dump(dest.with_suffix('.json'), record)
    print(json.dumps({'condition': key, 'counts': counts, 'enriched': q, 'arrays': len(arrays)}), flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--download-only', action='store_true')
    args = parser.parse_args()
    assert sha(OUT / 'selection_manifest.json') == SELECTION_SHA
    selection = json.loads((OUT / 'selection_manifest.json').read_text())
    assert selection['selected_openml_ids'] == SELECTED
    for p, digest in selection['metadata_sha256'].items():
        assert sha(OUT / p) == digest
    selected = [r for r in selection['candidate_rows'] if r['selected']]
    if args.download_only:
        for row in selected:
            print(download(row), flush=True)
        return
    source_files = [Path(__file__), ROOT / 'deployment_memory_revision.py', ROOT / 'frame_preprocessing.py',
                    ROOT / '.venv/lib/python3.12/site-packages/tabdpt/estimator.py',
                    ROOT / '.venv/lib/python3.12/site-packages/tabdpt/utils.py']
    protocol = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'selection_sha256': SELECTION_SHA, 'selected_ids': SELECTED, 'seeds': SEEDS,
                'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in source_files},
                'runtime_stub': {'max_features': 128, 'clip_sigma': 8.0},
                'structural_eligibility': 'At least512calibrationrows, eachshard>=512, firstshardpure0, exactly1mixedshard; retain failures without replacement.',
                'source_format': 'official OpenML Parquet and JSON only; no pickle reading',
                'sample_sizes_selected_without_outcomes': True}
    protocol_path = OUT / 'preparation_protocol.json'
    if protocol_path.exists():
        prior = json.loads(protocol_path.read_text())
        assert {k: v for k, v in prior.items() if k != 'created_utc'} == {k: v for k, v in protocol.items() if k != 'created_utc'}
    else:
        dump(protocol_path, protocol)
        for source in source_files:
            snap = OUT / 'preparation_sources' / source.relative_to(ROOT)
            snap.parent.mkdir(parents=True, exist_ok=True); snap.write_bytes(source.read_bytes())
    records = []
    for row in selected:
        split = source_split(row)
        for seed in SEEDS:
            records.append(condition(row, seed, split))
    assert all(sha(ROOT / p) == h for p, h in protocol['source_sha256'].items())
    dump(OUT / 'prepared' / 'completion.json', {
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'selection_sha256': SELECTION_SHA, 'preparation_protocol_sha256': sha(protocol_path),
        'conditions': len(records), 'eligible_conditions': sum(r['eligible'] for r in records),
        'records': records,
        'fixtures': {r['condition_key']: {
            'npz_sha256': sha(OUT / 'prepared' / (r['condition_key'] + '.npz')),
            'json_sha256': sha(OUT / 'prepared' / (r['condition_key'] + '.json'))}
            for r in records if r['eligible']},
        'selection_manifest': str((OUT / 'selection_manifest.json').relative_to(ROOT)),
        'complete': all(r['eligible'] for r in records), 'model_predictions_computed': False})


if __name__ == '__main__':
    main()
