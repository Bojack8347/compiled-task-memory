#!/usr/bin/env python3
"""Separate CPU reconstruction and scoring; never imports preparation or runner."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import csv
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = ROOT / 'results/review_revision/regression_support'
HERE = Path(__file__).resolve().parent
ARMS = ['original', 'enrich01_sameinit', 'enrich05_sameinit', 'enrich05_quantileinit']


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):
    with np.load(p, allow_pickle=False) as z: return dict(z)
def write(p, x): Path(p).write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')


class Checks:
    def __init__(self): self.hashes = 0; self.exact = 0; self.numeric = 0
    def hash(self, p, expected):
        assert sha(p) == expected, str(p); self.hashes += 1
    def equal(self, a, b, name):
        assert np.array_equal(a, b), name; self.exact += 1
    def close(self, a, b, name, tol=2e-10):
        if a is None or b is None: assert a is None and b is None, name
        else: assert abs(a - b) <= tol * max(1., abs(a), abs(b)), (name, a, b)
        self.numeric += 1


def select(strata, seed):
    rng = np.random.default_rng(seed)
    groups = sorted(set(strata.tolist())); candidates = {g: list(rng.permutation(np.where(strata == g)[0])) for g in groups}
    sizes = {g: len(candidates[g]) for g in groups}; used = dict.fromkeys(groups, 0); out = []
    for j in range(512):
        eligible = [g for g in groups if used[g] < sizes[g]]
        g = groups[j] if j < len(groups) else max(eligible, key=lambda g: (j + 1) * sizes[g] / len(strata) - used[g])
        out.append(candidates[g][used[g]]); used[g] += 1
    return np.asarray(out, np.int64)


def prep_audit():
    from deployment_memory_revision import CalibrationEncoder
    c = Checks(); complete = read(BASE / 'prepared/completion.json'); protocol = read(BASE / 'preparation_protocol.json')
    c.hash(BASE / 'preparation_protocol.json', complete['preparation_protocol_sha256'])
    for p, h in protocol['source_sha256'].items(): c.hash(ROOT / p, h)
    inventory = read(HERE / 'dataset_feasibility_metadata.json'); records = [r for r in inventory['records'] if r['eligible']]
    assert len(records) == 8 and len(complete['conditions']) == 24
    downloads = read(BASE / 'raw_metadata/downloads.json')
    for d in downloads['records']: c.hash(ROOT / d['path'], d['sha256'])
    ns = {'o': 'http://openml.org/openml'}
    for r in records:
        ds = complete['datasets'][r['dataset']]
        for p, h in r['source_sha256'].items(): c.hash(ROOT / p, h)
        table = pd.read_parquet(ROOT / r['source_paths']['parquet'])
        y = pd.to_numeric(table[r['target']], errors='coerce').to_numpy(dtype=np.float64, na_value=np.nan)
        train, test = [], []
        with (ROOT / r['source_paths']['splits_arff']).open() as f:
            for line in f:
                if line.strip().upper() == '@DATA': break
            for row in csv.reader(f):
                if len(row) == 4 and int(row[2]) == 0 and int(row[3]) == 0:
                    (train if row[0] == 'TRAIN' else test).append(int(row[1]))
        original_train = np.asarray(train, np.int64); original_test = np.asarray(test, np.int64)
        train = original_train[np.isfinite(y[original_train])]; test = original_test[np.isfinite(y[original_test])]
        assert not np.intersect1d(train, test).size
        y32 = y.astype(np.float32)
        def bins(v):
            q = min(10, max(2, len(np.unique(v)) // 4))
            return np.asarray(pd.qcut(v, q=q, labels=False, duplicates='drop'), np.int64)
        cap = np.arange(len(train), dtype=np.int64)
        if len(cap) > 16000: cap, _ = train_test_split(cap, train_size=16000, stratify=bins(y32[train]), random_state=2027)
        train = train[cap]; train_y = y[train]
        cal, pool = train_test_split(np.arange(len(train)), train_size=512, stratify=bins(y32[train]), random_state=2027)
        cal.sort(); panel = np.arange(len(test), dtype=np.int64)
        if len(panel) > 2000: panel = np.sort(np.random.default_rng(4040).choice(len(test), 2000, replace=False))
        source_split = BASE / 'splits' / (r['dataset'] + '.npz'); c.hash(source_split, ds['split_sha256']); split = load(source_split)
        expected = {'train_rows': train, 'test_rows': test, 'official_train_rows': original_train, 'official_test_rows': original_test,
                    'cap_indices': cap, 'calibration': cal, 'pool': pool, 'test_panel': panel,
                    'train_raw_y': train_y, 'test_raw_y': y[test], 'train_selection_y32': y32[train]}
        for k, v in expected.items(): c.equal(split[k], v, 'source split ' + k)
        c.hash(ROOT / ds['features_metadata_path'], ds['features_metadata_sha256'])
        ignored = []
        for node in ET.parse(ROOT / ds['features_metadata_path']).getroot().findall('o:feature', ns):
            flags = [node.find('o:' + k, ns) for k in ('is_ignore', 'is_row_identifier')]
            if any(v is not None and v.text == 'true' for v in flags): ignored.append(node.find('o:name', ns).text)
        assert ignored == ds['ignored_features']
        frame = table.drop(columns=list(dict.fromkeys([r['target'], *ignored])))
        assert list(frame.columns) == ds['feature_names']
        encoder = CalibrationEncoder.fit(frame.iloc[train[cal]], SimpleNamespace(max_features=128, model=SimpleNamespace(clip_sigma=8.)))
        enc_path = BASE / 'calibration_state' / r['dataset']
        c.hash(enc_path.with_suffix('.json'), ds['encoder_json_sha256']); c.hash(enc_path.with_suffix('.npz'), ds['encoder_npz_sha256'])
        state = load(enc_path.with_suffix('.npz')); meta = read(enc_path.with_suffix('.json'))
        for k in ['scaler_mean','scaler_scale','first_lower','first_upper','norm_mean','norm_scale','last_lower','last_upper']:
            c.equal(state[k], getattr(encoder, k), 'refitted calibration ' + k)
        assert meta['frame']['columns'] == list(encoder.frame_transformer.columns_)
        assert meta['frame']['medians'] == encoder.frame_transformer.medians_
        category_maps = {str(k): [[v.item() if isinstance(v, np.generic) else v, int(i)] for v, i in mapping.items()]
                         for k, mapping in encoder.frame_transformer.category_maps_.items()}
        assert category_maps == meta['frame']['category_maps']
        assert meta['frame']['has_pca'] == (encoder.frame_transformer.pca_ is not None)
        if encoder.frame_transformer.pca_ is not None:
            for k in ['components','mean','explained_variance','explained_variance_ratio','singular_values']:
                c.equal(state['pca_' + k], getattr(encoder.frame_transformer.pca_, k + '_'), 'PCA ' + k)
        train_x = encoder.normalized(frame.iloc[train]); test_x = encoder.normalized(frame.iloc[test[panel]])
        mu = float(train_y[cal].mean(dtype=np.float64)); scale = float(train_y[cal].std(ddof=1, dtype=np.float64)) + 1e-6
        scaled = ((train_y - mu) / scale).astype(np.float32)
        for seed in [41, 42, 43]:
            key = f"{r['dataset']}--s{seed}--targetsorted"; dest = BASE / 'prepared' / key
            c.hash(dest / 'preparation.json', complete['condition_json_sha256'][key]); detail = read(dest / 'preparation.json')
            c.hash(dest / 'source.npz', detail['source_sha256']); src = load(dest / 'source.npz')
            for k, v in {'normalized_train': train_x, 'normalized_test': test_x, 'train_raw_y': train_y,
                         'test_raw_y': y[test[panel]], 'train_scaled_y': scaled, 'train_raw_rows': train,
                         'test_raw_rows': test[panel], 'calibration': cal, 'test_panel': panel,
                         'target_mean': np.asarray(mu), 'target_scale': np.asarray(scale)}.items(): c.equal(src[k], v, key + k)
            order = pool[np.lexsort((np.random.default_rng(seed).uniform(size=len(pool)), train_y[pool]))]
            parts = list(np.array_split(order, 4)); n = len(parts[0])
            assert min(map(len, parts)) >= 512 and not np.intersect1d(order, cal).size
            for i in range(4): c.equal(src[f'shard_{i}_positions'], parts[i], 'sorted shard')
            strata = np.concatenate([np.full(len(p), i, np.int64) for i, p in enumerate(np.array_split(np.arange(n), 10))])
            initial = select(strata, seed * 10000); c.equal(src['original_initial_indices'], initial, 'independent initializer')
            c.equal(src['original_strata'], strata, 'rank deciles')
            rng = np.random.default_rng(seed * 10000 + 23001)
            outgoing = rng.permutation(np.setdiff1d(np.arange(n), initial))
            streams = [rng.permutation(np.where(train_y[parts[i]] > train_y[parts[0]].max())[0]) for i in (1, 2, 3)]
            q1, q5 = round(.01 * n), round(.05 * n)
            donors = np.asarray([(j % 3 + 1, streams[j % 3][j // 3]) for j in range(q5)], np.int64)
            c.equal(src['outgoing_stream'], outgoing, 'outgoing stream'); c.equal(src['donor_stream'], donors, 'donor stream')
            for arm, q in zip(ARMS, (0, q1, q5, q5)):
                path = dest / (arm + '.npz'); c.hash(path, detail['arms'][arm]['sha256']); a = load(path)
                changed = [part.copy() for part in parts]; group = strata.copy()
                for j, (i, k) in zip(outgoing[:q], donors[:q]):
                    old = int(changed[0][j]); changed[0][j] = changed[i][k]; changed[i][k] = old; group[j] = 9 + i
                ids = changed[0]; idx = initial if arm != ARMS[-1] else select(group, seed * 10000)
                expected = {'positions': ids, 'features': train_x[ids], 'raw_y': train_y[ids], 'scaled_y': scaled[ids],
                            'strata': group, 'initial_indices': idx, 'replaced_positions': outgoing[:q], 'donor_positions': donors[:q]}
                expected.update({f'counterfactual_shard_{i}_positions': changed[i] for i in (1, 2, 3)})
                for k, v in expected.items(): c.equal(a[k], v, key + arm + k)
                c.equal(np.sort(np.concatenate(changed)), np.sort(order), 'global record multiset')
                c.equal(ids[initial], parts[0][initial], 'protected identities')
                assert len(set(idx.tolist())) == 512 and a['scaled_y'].dtype == np.float32
                if arm == ARMS[-1]:
                    for k in (128, 256, 512): assert set(group[idx[:k]].tolist()) == set(range(13))
        print('AUDITED RAW PREPARATION', r['dataset'], flush=True)
    result = {'passed': True, 'datasets': 8, 'conditions': 24, 'arm_fixtures': 96,
              'source_and_fixture_hash_checks': c.hashes, 'exact_array_checks': c.exact,
              'preparation_completion_sha256': sha(BASE / 'prepared/completion.json'), 'auditor_sha256': sha(__file__)}
    write(BASE / 'preparation_audit.json', result); print(result, flush=True)


def metrics(lp, target, mean, scale):
    lp = lp.astype(np.float64); target = target.astype(np.float64)
    assert np.isfinite(lp).all() and np.max(np.abs(logsumexp(lp, axis=1))) < 2e-5
    probabilities = np.exp(lp)
    centers = (np.arange(2048, dtype=np.float64) + .5) / 2048 * 20 - 10
    estimates = np.sum(probabilities * centers[None, :], axis=1) * scale + mean
    residual = estimates - target; squared = residual ** 2; absolute = np.abs(residual)
    denominator = np.sum((target - np.mean(target)) ** 2)
    normalized = (target - mean) / scale
    assignments = np.minimum(2047, np.maximum(0, np.floor((np.clip(normalized, -10, 10) + 10) * 102.4).astype(np.int64)))
    return {'r2': float(1 - squared.sum() / denominator) if denominator > 0 else None,
            'mae': float(absolute.mean()), 'rmse': float(np.sqrt(squared.mean())),
            'calibration_normalized_mae': float(absolute.mean() / scale),
            'calibration_normalized_rmse': float(np.sqrt(squared.mean()) / scale),
            'bin_nll': float(np.mean(-lp[np.arange(len(target)), assignments])),
            'boundary_bin_mass': float(np.mean(probabilities[:, 0] + probabilities[:, -1])),
            'target_below_bins': int(np.count_nonzero(normalized < -10)), 'target_above_bins': int(np.count_nonzero(normalized > 10)),
            'prediction_min': float(estimates.min()), 'prediction_max': float(estimates.max())}


def smoke_audit():
    import torch
    c = Checks(); run = BASE / 'smoke'; protocol = read(run / 'protocol.json'); complete = read(run / 'completion.json')
    assert complete['complete'] and complete['fits'] == 4
    c.hash(run / 'protocol.json', complete['protocol_sha256'])
    for p, h in protocol['source_sha256'].items(): c.hash(ROOT / p, h)
    for name, h in complete['files'].items(): c.hash(run / name, h)
    key = protocol['condition_key']; source = load(BASE / 'prepared' / key / 'source.npz')
    mu = float(source['target_mean']); scale = float(source['target_scale']); fits = {}
    for arm in ARMS:
        z = load(run / (arm + '.npz')); meta = read(run / (arm + '.json')); fits[arm] = z
        fixture = load(BASE / 'prepared' / key / (arm + '.npz'))
        c.hash(run / (arm + '.npz'), meta['array_sha256'])
        c.equal(z['pool_raw_y'], fixture['raw_y'], 'pool raw targets'); c.equal(z['pool_scaled_y'], fixture['scaled_y'], 'pool scalar targets')
        c.equal(z['pool_positions'], fixture['positions'], 'pool positions'); c.equal(z['initial_indices'], fixture['initial_indices'], 'initializer indices')
        c.equal(z['initial_labels'], fixture['scaled_y'][fixture['initial_indices']], 'slot scalar targets')
        c.equal(z['final_labels'], z['initial_labels'], 'fixed scalar labels')
        c.equal(z['test_y'], source['test_raw_y'], 'held-out targets')
        c.equal(z['local_y'], fixture['raw_y'][z['local_positions']], 'local target identity')
        assert z['initial_labels'].dtype == np.float32 and np.any(z['initial_labels'] != z['initial_labels'].astype(np.int64))
        assert meta['roundtrip_prediction_max_error'] == 0 and meta['frozen_parameters_unchanged']
        assert np.isfinite(z['initial_tokens']).all() and np.isfinite(z['final_tokens']).all()
        assert np.any(z['final_tokens'] != z['initial_tokens'])
        halves = np.array_split(np.random.default_rng(protocol['compile_seed'] + 1234).permutation(len(z['pool_raw_y'])), 2)
        for i in (0, 1): c.equal(z[f'teacher_half{i}'], halves[i], 'OOF disjoint membership')
        assert not np.intersect1d(halves[0], halves[1]).size
        c.equal(np.sort(np.r_[halves[0], halves[1]]), np.arange(len(z['pool_raw_y'])), 'OOF coverage')
        gen = torch.Generator(device='cpu').manual_seed(protocol['compile_seed']); draws = []; prefixes = []
        for _ in range(3):
            draws.append(torch.randint(len(z['pool_raw_y']), (512,), generator=gen).numpy())
            prefixes.append([128, 256, 512][int(torch.randint(3, (1,), generator=gen))])
        c.equal(z['sample_indices'], np.stack(draws), 'paired draws'); c.equal(z['sampled_prefix'], np.asarray(prefixes), 'paired prefixes')
        c.equal(z['local_positions'], np.random.default_rng(protocol['compile_seed'] + 9191).choice(len(z['pool_raw_y']), min(512, len(z['pool_raw_y'])), replace=False), 'local probe')
        assert np.max(np.abs(logsumexp(z['teacher_lp'].astype(np.float64), axis=1))) < 2e-5
        for j, checkpoint in enumerate([0, 1, 3]):
            assert meta['history'][j]['step'] == checkpoint
            for panel in ['test', 'local']:
                scores = metrics(z[panel + '_lp'][j], z[panel + '_y'], mu, scale)
                for metric, value in scores.items(): c.close(value, meta['history'][j][panel][metric], arm + panel + metric)
        for j, row in enumerate(meta['loss_history']):
            lp = z['step_lp'][j].astype(np.float64); t = z['teacher_lp'][draws[j]].astype(np.float64)
            assert np.isfinite(lp).all() and np.max(np.abs(logsumexp(lp, axis=1))) < 2e-5
            target = z['pool_scaled_y'][draws[j]].astype(np.float64)
            indexes = np.clip(np.floor((np.clip(target, -10, 10) + 10) * 102.4).astype(np.int64), 0, 2047)
            ce = float(-lp[np.arange(len(target)), indexes].mean()); kl = float(np.mean(np.sum(np.exp(t) * (t - lp), axis=1)))
            c.close(ce, row['ce'], 'training CE', 2e-5); c.close(kl, row['kl'], 'training KL', 2e-5)
            c.close(ce + kl, row['loss'], 'training loss', 2e-5)
            assert np.isfinite(row['gradient_norm_before_clip']) and row['gradient_norm_before_clip'] > 0
            assert row['prefix'] == prefixes[j] and row['step'] == j + 1
            c.close(row['learning_rate'], .0015 + (.03 - .0015) * (1 + np.cos(np.pi * j / 3)) / 2, 'learning rate')
    for arm in ARMS[1:3]:
        for k in ['initial_tokens', 'initial_labels', 'sample_indices', 'sampled_prefix']:
            c.equal(fits[arm][k], fits['original'][k], 'shared ' + k)
        c.equal(fits[arm]['test_lp'][0], fits['original']['test_lp'][0], 'shared step-0 prediction')
    for k in ['teacher_lp', 'teacher_half0', 'teacher_half1', 'pool_raw_y', 'pool_scaled_y', 'pool_positions', 'sample_indices', 'sampled_prefix']:
        c.equal(fits[ARMS[2]][k], fits[ARMS[3]][k], 'paired 5% ' + k)
    result = {'passed': True, 'fits': 4, 'prediction_panels': 24, 'training_steps': 12,
              'hash_checks': c.hashes, 'exact_array_checks': c.exact, 'numeric_fields_checked': c.numeric,
              'completion_sha256': sha(run / 'completion.json'), 'auditor_sha256': sha(__file__),
              'scope': 'Technical smoke validation only; no dataset-level efficacy inference.'}
    write(run / 'cpu_audit.json', result); print(result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['preparation', 'smoke']); args = parser.parse_args()
    prep_audit() if args.stage == 'preparation' else smoke_audit()
