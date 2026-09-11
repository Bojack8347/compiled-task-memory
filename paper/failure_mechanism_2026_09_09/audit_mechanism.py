#!/usr/bin/env python3
"""Independent CPU audit of frozen mechanism experiment outputs.

Does not import the runner or its metric/analysis helpers. Metric definitions
are explicit below; rank-sum AUC is implemented independently of sklearn.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def require(ok, message):
    if not bool(ok):
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(data)
    return h.hexdigest()


def rank_auc(y, score):
    """Binary Mann–Whitney AUC with exact equality ties, no sklearn."""
    y = np.asarray(y, dtype=np.int64)
    score = np.asarray(score)
    require(y.ndim == score.ndim == 1 and len(y) == len(score), 'Invalid AUC shape')
    require(np.isfinite(score).all() and set(np.unique(y)).issubset({0, 1}), 'Invalid AUC inputs')
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    if not n_pos or not n_neg:
        return None
    order = np.argsort(score, kind='stable')
    sorted_score = score[order]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_score[1:] != sorted_score[:-1])]
    stops = np.r_[starts[1:], len(y)]
    ranks = np.empty(len(y), dtype=np.float64)
    for begin, end in zip(starts, stops):
        ranks[order[begin:end]] = (begin + end + 1) / 2
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def binary_metrics(lp, y):
    lp = np.asarray(lp)
    y = np.asarray(y, dtype=np.int64)
    require(lp.ndim == 2 and lp.shape == (len(y), 2), 'Expected binary log probabilities')
    require(np.isfinite(lp).all() and set(np.unique(y)).issubset({0, 1}), 'Invalid prediction arrays')
    p32 = np.exp(lp.astype(np.float32))
    p64 = np.exp(lp.astype(np.float64))
    require(np.max(np.abs(p64.sum(1) - 1)) < 1e-5, 'Log probabilities are not normalized')
    margin = lp[:, 1].astype(np.float64) - lp[:, 0].astype(np.float64)
    row = np.arange(len(y))
    result = {
        'auc_probability32': rank_auc(y, p32[:, 1]),
        'auc_probability64': rank_auc(y, p64[:, 1]),
        'auc_logodds': rank_auc(y, margin),
        'accuracy': float(np.mean(lp.argmax(axis=1) == y)),
        'nll': float(-np.mean(lp[row, y].astype(np.float64))),
        'binary_brier': float(np.mean((p64[:, 1] - y) ** 2)),
        'entropy': float(-np.mean(np.sum(p64 * lp.astype(np.float64), axis=1))),
        'mean_p1': float(np.mean(p64[:, 1])),
        'mean_confidence': float(np.mean(p64.max(axis=1))),
        'mean_logodds': float(np.mean(margin)),
        'logodds_std': float(np.std(margin)),
        'probability32_tie_fraction': float(1 - len(np.unique(p32[:, 1])) / len(y)),
        'logodds_tie_fraction': float(1 - len(np.unique(margin)) / len(y)),
    }
    for c in range(2):
        present = y == c
        result[f'nll_class{c}'] = float(-lp[present, c].astype(np.float64).mean()) if present.any() else None
        result[f'n_class{c}'] = int(present.sum())
    return result


def paired_summary(values):
    """Task-level 10k bootstrap; inputs are already seed-averaged differences."""
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 1 and len(values) > 1 and np.isfinite(values).all(), 'Invalid task contrast')
    draws = np.random.default_rng(2027).integers(len(values), size=(10000, len(values)))
    sampled = values[draws].mean(1)
    low, high = np.percentile(sampled, [2.5, 97.5], method='linear')
    return {'mean': float(values.mean()), 'ci_low': float(low), 'ci_high': float(high),
            'n_datasets': len(values), 'wins': int(np.sum(values > 0)),
            'ties': int(np.sum(values == 0)), 'losses': int(np.sum(values < 0))}


def array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(str((value.dtype.str, value.shape)).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def independent_order(y, k, seed):
    y = np.asarray(y, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    rng = np.random.default_rng(seed)
    bins = [rng.permutation(np.nonzero(y == value)[0]) for value in classes]
    used = np.zeros(len(classes), dtype=int)
    chosen = []
    for i in range(min(k, len(y))):
        if i < len(classes):
            group = i
        else:
            priority = (i + 1) * counts / len(y) - used
            priority[used == counts] = -np.inf
            group = int(priority.argmax())
        chosen.append(bins[group][used[group]])
        used[group] += 1
    return np.asarray(chosen, dtype=np.int64)


def paper_metrics(lp, y):
    # Torch's CPU exp reproduces the declared FP32 probability conversion.
    # AUC uses our independent rank-sum implementation; NLL uses explicit log.
    import torch
    lp = np.asarray(lp, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    require(lp.shape == (len(y), 2) and np.isfinite(lp).all(), 'Invalid log-probability array')
    p = torch.from_numpy(lp.copy()).exp().numpy()
    p = p / p.sum(1, keepdims=True)
    margin = lp[:, 1].astype(np.float64) - lp[:, 0].astype(np.float64)
    both = set(np.unique(y)) == {0, 1}
    epsilon = np.finfo(np.float32).eps
    clipped = np.clip(p, epsilon, 1 - epsilon).astype(np.float64)
    return {
        'auc': float(np.mean([rank_auc(y == c, p[:, c]) for c in (0, 1)])) if both else None,
        'margin_auc': rank_auc(y, margin),
        'accuracy': float(np.mean(p.argmax(1) == y)),
        'log_loss': float(-np.log(clipped[np.arange(len(y)), y]).mean()),
        'nll_lp': float(-lp[np.arange(len(y)), y].astype(np.float64).mean()),
        'class0_nll_lp': float(-lp[y == 0, 0].astype(np.float64).mean()) if np.any(y == 0) else None,
        'class1_nll_lp': float(-lp[y == 1, 1].astype(np.float64).mean()) if np.any(y == 1) else None,
        'positive_probability': float(p[:, 1].mean()),
        'confidence': float(p.max(1).mean()),
        'margin_mean': float(margin.mean()),
        'margin_std': float(margin.std()),
        'margin_unique_fraction': float(len(np.unique(margin)) / len(margin)),
        'p0_one_fraction': float(np.mean(p[:, 0] == 1)),
        'p1_zero_fraction': float(np.mean(p[:, 1] == 0)),
    }


def independent_geometry(tokens, initial):
    x = np.asarray(tokens, dtype=np.float64)
    z = np.asarray(initial, dtype=np.float64)
    return {'rms_displacement': float(np.sqrt(np.mean((x - z) ** 2))),
            'mean_token_norm': float(np.linalg.norm(x, axis=1).mean()),
            'initial_mean_token_norm': float(np.linalg.norm(z, axis=1).mean()),
            'mean_cosine_initial': float(np.mean(np.sum(x * z, axis=1) /
                (np.linalg.norm(x, axis=1) * np.linalg.norm(z, axis=1) + 1e-30))),
            'prefix_group_rms': [float(np.sqrt(np.mean((x[a:b] - z[a:b]) ** 2)))
                                 for a, b in ((0, 128), (128, 256), (256, 512))]}


class Audit:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.root = Path(__file__).resolve().parents[2]
        self.prep = self.run.parent / 'prepared'
        self.old = self.root / 'results/review_revision/encoded_selection/primary'
        self.protocol = json.loads((self.run / 'protocol.json').read_text())
        self.checked_numbers = 0
        self.maximum_metric_error = 0.
        self.fit_rows, self.coalition_rows = [], []
        self.condition_hashes = {}

    def compare_metrics(self, actual, expected, label):
        require(set(actual) == set(expected), 'Metric field set differs: ' + label)
        for key, value in actual.items():
            other = expected[key]
            if value is None or other is None:
                require(value is other, 'Undefined metric mismatch: ' + label + ' ' + key)
            else:
                error = abs(value - other)
                require(np.isfinite(error) and error < 1e-9, 'Metric mismatch: ' + label + ' ' + key + ' ' + str(error))
                self.maximum_metric_error = max(self.maximum_metric_error, error)
                self.checked_numbers += 1

    def check_files(self, dest):
        done = json.loads((dest / 'completion.json').read_text())
        for file, digest in done['files'].items():
            require(sha(dest / file) == digest, 'Condition file SHA mismatch: ' + str(dest / file))
        return done

    def fixture(self, record):
        key = record['condition_key']
        expected = self.protocol['fixtures'][key]
        require(sha(self.prep / (key + '.npz')) == expected['npz'], 'Fixture NPZ SHA differs')
        require(sha(self.prep / (key + '.json')) == expected['json'], 'Fixture metadata SHA differs')
        meta = json.loads((self.prep / (key + '.json')).read_text())
        with np.load(self.prep / (key + '.npz'), allow_pickle=False) as archive:
            f = {k: archive[k] for k in archive.files}
        require(len(f) == 40 and set(f) == set(meta['arrays']), 'Prepared schema differs')
        for k, a in f.items():
            require(a.dtype.kind in 'iufb' and np.isfinite(a).all(), 'Invalid fixture data')
            require(array_sha(a) == meta['arrays'][k]['sha256'], 'Fixture array SHA differs')
        require(meta['condition_key'] == key and meta['n_classes'] == 2, 'Fixture identity differs')
        all_positions = [f['calibration_positions']]
        for i in range(4):
            y = f[f'shard_{i}_labels']; idx = f[f'initial_{i}_indices']
            require(np.array_equal(idx, independent_order(y, 512, int(record['seed']) * 10000 + i)), 'Initialization selection differs')
            require(np.array_equal(y[idx].astype(np.float32), f[f'initial_{i}_labels']), 'Initialization labels differ')
            require(np.array_equal(f[f'compiled_{i}_labels'], f[f'initial_{i}_labels']), 'Compiled labels changed')
            require(np.array_equal(f[f'initial_{i}_global_positions'], f[f'shard_{i}_positions'][idx]), 'Selected global lineage differs')
            require(f[f'initial_{i}_tokens'].shape == f[f'compiled_{i}_tokens'].shape == (512, 512), 'Token shapes differ')
            all_positions.append(f[f'shard_{i}_positions'])
        all_positions = np.concatenate(all_positions)
        require(np.array_equal(np.sort(all_positions), np.arange(len(all_positions))), 'Training partition overlaps or omits rows')
        return f, meta

    def fit_condition(self, record, f):
        import torch
        key = record['condition_key']; dest = self.run / 'fits' / key
        done = self.check_files(dest)
        require(done['condition_key'] == key, 'Fit identity differs')
        self.condition_hashes['fits/' + key] = sha(dest / 'completion.json')
        with np.load(dest / 'inputs.npz', allow_pickle=False) as a:
            inp = {k: a[k] for k in a.files}
        require(np.array_equal(inp['initial_tokens'], f['initial_0_tokens']), 'Fresh initialization changed')
        require(np.array_equal(inp['labels'], f['initial_0_labels']), 'Fresh labels changed')
        require(np.array_equal(inp['test_y'], f['test_labels']), 'Fresh test labels changed')
        require(np.array_equal(inp['shard_y'], f['shard_0_labels']), 'Fresh shard labels changed')
        seed = int(record['seed']) * 10000; n = len(inp['shard_y'])
        require((len(np.unique(inp['shard_y'])) == 1) == (record['order'] == 'classsorted'), 'First-leaf coverage premise differs')
        halves = np.array_split(np.random.default_rng(seed + 1234).permutation(n), 2)
        for i in (0, 1):
            require(np.array_equal(halves[i], inp[f'teacher_half{i}']), 'Teacher OOF split differs')
        require(inp['teacher_lp'].shape == (n, 2) and np.isfinite(inp['teacher_lp']).all(), 'Invalid teacher predictions')
        require(np.max(np.abs(np.exp(inp['teacher_lp'].astype(float)).sum(1) - 1)) < 1e-5, 'Teacher LP not normalized')
        local = np.random.default_rng(seed + 9191).choice(n, size=min(512, n), replace=False)
        require(np.array_equal(local, inp['local_positions']), 'Local diagnostic panel differs')
        require(np.array_equal(inp['local_y'], inp['shard_y'][local]), 'Local panel labels differ')
        require(done['teacher']['local_initialization_overlap'] == int(np.isin(local, f['initial_0_indices']).sum()), 'Initialization overlap differs')
        gen = torch.Generator(device='cpu').manual_seed(seed)
        expected_samples, expected_prefix = [], []
        for i in range(self.protocol['steps']):
            expected_samples.append(torch.randint(n, (min(512, n),), generator=gen).numpy())
            expected_prefix.append((128, 256, 512)[int(torch.randint(3, (1,), generator=gen))])
        require(np.array_equal(inp['sample_indices'], np.stack(expected_samples)), 'Minibatch schedule differs')
        require(np.array_equal(inp['sampled_prefix'], expected_prefix), 'Prefix RNG schedule differs')
        require(done['teacher']['sample_sha256'] == array_sha(inp['sample_indices']), 'Batch schedule digest differs')
        require(done['teacher']['sampled_prefix_sha256'] == array_sha(inp['sampled_prefix']), 'Prefix schedule digest differs')
        with np.load(self.old / 'predictions' / key / 'arrival_0.npz', allow_pickle=False) as old:
            require(np.array_equal(inp['initial_test_lp'], old['encoded_selected_root512_test_log_probs']), 'Step zero differs from parent experiment')
        checkpoints = self.protocol['checkpoints']
        for arm, (objective, nested, lr) in self.protocol['arms'].items():
            meta = json.loads((dest / (arm + '.json')).read_text())
            require(meta['array_sha256'] == sha(dest / (arm + '.npz')), 'Fit arm array SHA differs')
            with np.load(dest / (arm + '.npz'), allow_pickle=False) as a:
                out = {k: a[k] for k in a.files}
            require(meta['arm'] == arm and meta['objective'] == objective and meta['nested'] == nested and meta['learning_rate'] == lr, 'Arm specification differs')
            require(meta['steps'] == self.protocol['steps'], 'Optimization budget differs')
            require(meta['roundtrip_prediction_max_error'] == 0., 'Saved-slot roundtrip prediction check failed')
            require(meta['sample_sha256'] == array_sha(inp['sample_indices']), 'Arm batch schedule differs')
            require(meta['sampled_prefix_sha256'] == array_sha(inp['sampled_prefix']), 'Arm prefix draw schedule differs')
            require(meta['frozen_parameters_unchanged'] and meta['fixed_labels_unchanged'], 'Frozen/label integrity flag failed')
            require(np.array_equal(out['checkpoints'], checkpoints), 'Checkpoint grid differs')
            require(np.array_equal(out['labels'], inp['labels']), 'Output labels changed')
            require(out['final_tokens'].shape == inp['initial_tokens'].shape and np.isfinite(out['final_tokens']).all(), 'Invalid final tokens')
            require(out['test_lp'].shape == (len(checkpoints), len(inp['test_y']), 2), 'Test prediction grid differs')
            require(out['local_lp'].shape == (len(checkpoints), len(inp['local_y']), 2), 'Local prediction grid differs')
            require(np.array_equal(out['test_lp'][0], inp['initial_test_lp']) and np.array_equal(out['local_lp'][0], inp['initial_local_lp']), 'Arm initialization predictions differ')
            active = inp['sampled_prefix'] if nested else np.full(self.protocol['steps'], 512)
            require(np.array_equal(out['active_prefix'], active), 'Active prefix schedule differs')
            require(len(meta['loss_history']) == self.protocol['steps'], 'Loss history incomplete')
            for i, loss in enumerate(meta['loss_history']):
                require(loss['step'] == i + 1 and loss['active_prefix'] == active[i], 'Loss update identity differs')
                expected_lr = lr * .05 + (lr - lr * .05) * (1 + np.cos(np.pi * i / self.protocol['steps'])) / 2
                require(abs(loss['used_learning_rate'] - expected_lr) < 1e-12, 'Cosine learning-rate schedule differs')
                require(np.isfinite(loss['preclip_gradient_norm']) and loss['preclip_gradient_norm'] >= 0., 'Invalid gradient norm')
                require(loss['gradient_clipped'] == (loss['preclip_gradient_norm'] > 1.), 'Gradient clipping diagnostic differs')
                scalar = loss['ce_before_update'] + loss['kl_before_update'] if objective == 'kl' else 2 * loss['ce_before_update']
                require(abs(scalar - loss['loss_before_update']) < 1e-6 * max(1, abs(scalar)), 'Loss scaling differs')
            require([h['step'] for h in meta['history']] == checkpoints, 'Metric history steps differ')
            for j, step in enumerate(checkpoints):
                for panel in ('test', 'local'):
                    calculated = paper_metrics(out[panel + '_lp'][j], inp[panel + '_y'])
                    self.compare_metrics(calculated, meta['history'][j][panel], key + '/' + arm + '/' + str(step) + '/' + panel)
                    row = {k: record[k] for k in ('condition_key', 'dataset', 'seed', 'order')}
                    row.update(arm=arm, step=step, panel=panel, **calculated)
                    self.fit_rows.append(row)
            final_geometry = independent_geometry(out['final_tokens'], inp['initial_tokens'])
            for metric, value in final_geometry.items():
                require(np.allclose(value, meta['history'][-1]['geometry'][metric], atol=1e-12, rtol=1e-12), 'Final token geometry differs')

    def coalition_condition(self, record, f):
        key = record['condition_key']; dest = self.run / 'coalitions' / key
        done = self.check_files(dest)
        self.condition_hashes['coalitions/' + key] = sha(dest / 'completion.json')
        with np.load(dest / 'predictions.npz', allow_pickle=False) as a:
            out = {k: a[k] for k in a.files}
        rows = json.loads((dest / 'results.json').read_text())
        complete = [len(np.unique(f[f'shard_{i}_labels'])) == 2 for i in range(4)]
        masks = {'encoded': [False] * 4, 'compiled': [True] * 4,
                 'coverage_gate': complete, 'incomplete_only': [not x for x in complete]}
        require(done['class_complete'] == complete and done['compile_masks'] == masks, 'Coalition coverage mask differs')
        require(np.array_equal(out['class_complete'], complete) and np.array_equal(out['test_y'], f['test_labels']), 'Coalition fixture labels differ')
        expected = {(c, s, m) for c in masks for s in ('arrival_3', 'delete_batch0') for m in ('root512', 'full_union')}
        indexed = {(r['coalition'], r['state'], r['mode']): r for r in rows}
        require(len(rows) == len(indexed) == 16 and set(indexed) == expected, 'Coalition metric grid differs')
        require(set(out) == {'test_y', 'class_complete'} | {'__'.join(k) for k in expected}, 'Coalition prediction schema differs')
        require(len(done['removal_checks']) == 4 and all(r['survivors_unchanged'] and r['root_lineage_shared'] for r in done['removal_checks']), 'Removal flags failed')
        for state in ('arrival_3', 'delete_batch0'):
            live = list(range(4)) if state == 'arrival_3' else [1, 2, 3]
            y = np.concatenate([f[f'initial_{i}_labels'] for i in live])
            source_lineage = [[f'batch-{i}', j] for i in live for j in range(512)]
            selection = independent_order(y, 512, int(record['seed']))
            require(done['root_lineage'][state] == [source_lineage[j] for j in selection], 'Rebuilt root lineage differs')
            with np.load(self.old / 'predictions' / key / (state + '.npz'), allow_pickle=False) as archive:
                old = {k: archive[k] for k in archive.files}
            for coalition in masks:
                for mode in ('root512', 'full_union'):
                    row = indexed[(coalition, state, mode)]; lp = out['__'.join((coalition, state, mode))]
                    require(row['compile_mask'] == masks[coalition], 'Coalition row mask differs')
                    require(row['n_compiled_live'] == sum(masks[coalition][i] for i in live), 'Live compiled count differs')
                    require(row['context_rows'] == (512 if mode == 'root512' else 512 * len(live)), 'Coalition context budget differs')
                    if coalition in ('encoded', 'compiled'):
                        stem = 'encoded_selected' if coalition == 'encoded' else 'compiled_kl'
                        require(np.array_equal(lp, old[stem + '_' + mode + '_test_log_probs']), 'Coalition parent predictions differ')
                    calculated = paper_metrics(lp, out['test_y'])
                    self.compare_metrics(calculated, row['metrics'], key + '/' + coalition + '/' + state + '/' + mode)
                    result = {k: record[k] for k in ('condition_key', 'dataset', 'seed', 'order')}
                    result.update(coalition=coalition, state=state, mode=mode, **calculated)
                    self.coalition_rows.append(result)

    def run_audit(self, mode='all'):
        import torch
        torch.set_num_threads(4)
        for file, digest in self.protocol['source_sha256'].items():
            require(sha(self.root / file) == digest, 'Locked source changed: ' + file)
        require(sha(self.old / 'protocol.json') == self.protocol['old_protocol_sha256'], 'Parent protocol changed')
        require(sha(self.old / 'results.csv') == self.protocol['old_results_sha256'], 'Parent results changed')
        records = self.protocol['records']
        expected_n = 2 if self.protocol['smoke'] else 48
        require(len(records) == expected_n and len({r['condition_key'] for r in records}) == expected_n, 'Condition grid differs')
        if not self.protocol['smoke']:
            names = {r['dataset'] for r in records}
            require(len(names) == 8 and {(r['dataset'], r['seed'], r['order']) for r in records}
                    == {(d, seed, order) for d in names for seed in (41, 42, 43) for order in ('iid', 'classsorted')},
                    'Dataset/seed/order factorial differs')
        runtime = json.loads((self.run / 'runtime.json').read_text())
        checkpoint_path = Path(runtime['actual_checkpoint']['path'])
        require(runtime['actual_checkpoint']['sha256'] == self.protocol['checkpoint']['sha256']
                == sha(checkpoint_path), 'Actually loaded checkpoint binding differs')
        require(runtime['threads'] == 10, 'CPU thread setting differs')
        selected_modes = ('fits', 'coalitions') if mode == 'all' else ('coalitions',)
        for selected_mode in selected_modes:
            completion = json.loads((self.run / (selected_mode + '_completion.json')).read_text())
            require(completion['passed'] and completion['conditions'] == expected_n, 'Mode incomplete: ' + selected_mode)
            require(completion['protocol_sha256'] == sha(self.run / 'protocol.json'), 'Mode protocol binding differs')
            for key, digest in completion['condition_completion_sha256'].items():
                require(sha(self.run / selected_mode / key / 'completion.json') == digest, 'Condition completion SHA differs')
        for record in records:
            fixture, metadata = self.fixture(record)
            if mode == 'all':
                self.fit_condition(record, fixture)
            self.coalition_condition(record, fixture)
            print('AUDITED ' + record['condition_key'], flush=True)
        expected_fit_rows = expected_n * len(self.protocol['arms']) * len(self.protocol['checkpoints']) * 2 if mode == 'all' else 0
        require(len(self.fit_rows) == expected_fit_rows, 'Fit metric row count differs')
        require(len(self.coalition_rows) == expected_n * 16, 'Coalition metric row count differs')
        analysis = self.run / ('independent_analysis' if mode == 'all' else 'independent_coalition_analysis'); analysis.mkdir(exist_ok=True)
        pd.DataFrame(self.fit_rows).to_csv(analysis / 'fit_metrics.csv', index=False)
        pd.DataFrame(self.coalition_rows).to_csv(analysis / 'coalition_metrics.csv', index=False)
        summary = self.aggregate() if not self.protocol['smoke'] else {'scope': 'smoke only; no task-level inference'}
        (analysis / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        result = {'passed': True, 'smoke': self.protocol['smoke'], 'protocol_sha256': sha(self.run / 'protocol.json'),
                  'conditions_checked': expected_n, 'fits_checked': expected_n * len(self.protocol['arms']) if mode == 'all' else 0,
                  'fit_prediction_cells_checked': len(self.fit_rows), 'coalition_prediction_cells_checked': len(self.coalition_rows),
                  'scalar_metric_fields_checked': self.checked_numbers, 'maximum_metric_error': self.maximum_metric_error,
                  'condition_completion_sha256': self.condition_hashes,
                  'analysis_sha256': {p.name: sha(p) for p in analysis.iterdir() if p.is_file()},
                  'auditor_sha256': sha(Path(__file__)),
                  'scope': 'Independent CPU saved-array metrics, schedule/lineage/labels checks and task-level bootstrap. No independent GPU rerun of intermediate optimization.'}
        (self.run / ('independent_cpu_audit.json' if mode == 'all' else 'independent_coalition_audit.json')).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print(json.dumps({k: v for k, v in result.items() if k not in ('condition_completion_sha256', 'analysis_sha256')}), flush=True)
        return result

    def aggregate(self):
        f = pd.DataFrame(self.fit_rows, columns=['condition_key', 'dataset', 'seed', 'order', 'arm', 'step', 'panel', 'auc', 'margin_auc', 'nll_lp', 'class0_nll_lp', 'class1_nll_lp', 'positive_probability'])
        c = pd.DataFrame(self.coalition_rows)
        metrics = ['auc', 'margin_auc', 'nll_lp', 'class0_nll_lp', 'class1_nll_lp', 'positive_probability']
        contrasts = []
        def summarize(frame, group, contrast, metric, delta, **extra):
            by_task = delta.groupby(level='dataset').mean()
            require(len(by_task) == 8 and np.isfinite(by_task).all(), 'Contrast task unit differs')
            scale = 100 if metric in ('auc', 'margin_auc') else 1
            values = by_task.to_numpy() * scale
            contrasts.append({**group, 'comparison': contrast, 'metric': metric,
                              'scale': 'percentage_points' if scale == 100 else 'native',
                              'dataset_differences': dict(zip(by_task.index, values.tolist())),
                              **extra, **paired_summary(values)})
        for order in ('iid', 'classsorted'):
            for panel in ('test', 'local'):
                current = f[(f.order == order) & (f.panel == panel)]
                if current.empty:
                    continue
                for metric in metrics:
                    if current[metric].isna().any():
                        continue
                    wide = current.pivot(index=['dataset', 'seed'], columns=['arm', 'step'], values=metric).sort_index()
                    for arm in self.protocol['arms']:
                        for step in self.protocol['checkpoints'][1:]:
                            summarize(current, {'kind': 'fit', 'order': order, 'panel': panel, 'step': step},
                                      arm + '_minus_encoded', metric, wide[(arm, step)] - wide[(arm, 0)])
                    final = self.protocol['steps']
                    for left, right in [('ce2_nested', 'kl_nested'), ('ce2_fixed512', 'kl_fixed512'),
                                        ('kl_fixed512', 'kl_nested'), ('ce2_fixed512', 'ce2_nested'),
                                        ('kl_nested_lr003', 'kl_nested'),
                                        ('kl_nested_replay', 'kl_nested')]:
                        summarize(current, {'kind': 'fit', 'order': order, 'panel': panel, 'step': final},
                                  left + '_minus_' + right, metric, wide[(left, final)] - wide[(right, final)])
                    interaction = (wide[('ce2_fixed512', final)] - wide[('kl_fixed512', final)]
                                   - wide[('ce2_nested', final)] + wide[('kl_nested', final)])
                    summarize(current, {'kind': 'fit', 'order': order, 'panel': panel, 'step': final},
                              'CE2_effect_fixed_minus_nested_interaction', metric, interaction)
            for state in ('arrival_3', 'delete_batch0'):
                for mode in ('root512', 'full_union'):
                    current = c[(c.order == order) & (c.state == state) & (c['mode'] == mode)]
                    for metric in metrics:
                        wide = current.pivot(index=['dataset', 'seed'], columns='coalition', values=metric).sort_index()
                        for left, right in [('compiled', 'encoded'), ('coverage_gate', 'encoded'),
                                            ('incomplete_only', 'encoded'), ('coverage_gate', 'compiled')]:
                            summarize(current, {'kind': 'coalition', 'order': order, 'state': state, 'mode': mode},
                                      left + '_minus_' + right, metric, wide[left] - wide[right])
                        interaction = wide['compiled'] - wide['coverage_gate'] - wide['incomplete_only'] + wide['encoded']
                        summarize(current, {'kind': 'coalition', 'order': order, 'state': state, 'mode': mode},
                                  'complete_by_incomplete_optimization_interaction', metric, interaction)
        replay = []
        if not f.empty:
            for order in ('iid', 'classsorted'):
                current = f[(f.order == order) & (f.panel == 'test') & (f.step == self.protocol['steps'])]
                wide = current.pivot(index=['dataset', 'seed'], columns='arm', values='auc').sort_index()
                delta = 100 * (wide['kl_nested_replay'] - wide['kl_nested'])
                worst = delta.abs().idxmax()
                replay.append({'order': order, 'metric': 'AUC percentage points',
                    'max_absolute_per_condition_difference': float(delta.abs().max()),
                    'median_absolute_per_condition_difference': float(delta.abs().median()),
                    'worst_condition_dataset': worst[0], 'worst_condition_seed': int(worst[1]),
                    'per_condition_differences_pp': [{'dataset': d, 'seed': int(seed), 'difference_pp': float(value)} for (d, seed), value in delta.items()],
                    **paired_summary(delta.groupby(level='dataset').mean().to_numpy())})
        return {'scope': 'Exploratory, unadjusted intervals; three seeds averaged inside each of eight datasets.',
                'bootstrap_replicates': 10000, 'bootstrap_seed': 2027, 'contrasts': contrasts, 'replay': replay}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--mode', choices=['all', 'coalitions'], default='all')
    args = parser.parse_args()
    Audit(args.run).run_audit(args.mode)


if __name__ == '__main__':
    main()
