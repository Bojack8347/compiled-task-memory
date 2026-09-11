#!/usr/bin/env python3
"""Independent CPU audit of every primary prediction and every CE/KL update."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from scipy.special import logsumexp
from audit_regression import BASE, HERE, ROOT, ARMS, Checks, read, sha, load, write, metrics


def audit_condition(record, protocol, run, output):
    c = Checks(); key = record['condition_key']; dest = run / 'conditions' / key
    complete = read(dest / 'completion.json'); source = load(BASE / 'prepared' / key / 'source.npz')
    assert complete['complete'] and complete['fits'] == 4
    assert complete['frozen_state_before_sha256'] == complete['frozen_state_after_sha256']
    c.hash(run / 'protocol.json', complete['protocol_sha256'])
    for name, digest in complete['files'].items(): c.hash(dest / name, digest)
    mu = float(source['target_mean']); scale = float(source['target_scale']); seed = record['seed'] * 10000
    steps = protocol['steps']; checkpoints = protocol['checkpoints']; fits = {}; rows = []; max_loss_error = 0.
    assert steps == 100 and checkpoints == [0, 25, 100]
    for arm in ARMS:
        z = load(dest / (arm + '.npz')); meta = read(dest / (arm + '.json')); fits[arm] = z
        fixture = load(BASE / 'prepared' / key / (arm + '.npz'))
        c.hash(dest / (arm + '.npz'), meta['array_sha256'])
        c.hash(dest / (arm + '_training_lp.npy'), meta['training_trace_sha256'])
        trace = np.load(dest / (arm + '_training_lp.npy'), mmap_mode='r', allow_pickle=False)
        assert trace.shape == (100, 512, 2048) and trace.dtype == np.float32
        for name, value in {'pool_raw_y': fixture['raw_y'], 'pool_scaled_y': fixture['scaled_y'],
                            'pool_positions': fixture['positions'], 'initial_indices': fixture['initial_indices'],
                            'initial_labels': fixture['scaled_y'][fixture['initial_indices']],
                            'test_y': source['test_raw_y'], 'local_y': fixture['raw_y'][z['local_positions']],
                            'target_mean': source['target_mean'], 'target_scale': source['target_scale'],
                            'checkpoints': np.asarray(checkpoints)}.items(): c.equal(z[name], value, name)
        c.equal(z['final_labels'], z['initial_labels'], 'fixed slot targets')
        assert z['initial_labels'].dtype == np.float32 and np.any(z['initial_labels'] != z['initial_labels'].astype(np.int64))
        assert meta['roundtrip_prediction_max_error'] == 0 and meta['frozen_parameters_unchanged'] and meta['fixed_labels_unchanged']
        assert np.isfinite(z['initial_tokens']).all() and np.isfinite(z['final_tokens']).all()
        assert np.any(z['final_tokens'] != z['initial_tokens'])
        halves = np.array_split(np.random.default_rng(seed + 1234).permutation(len(z['pool_raw_y'])), 2)
        for i in (0, 1): c.equal(z[f'teacher_half{i}'], halves[i], 'OOF halves')
        assert not np.intersect1d(halves[0], halves[1]).size
        c.equal(np.sort(np.r_[halves[0], halves[1]]), np.arange(len(z['pool_raw_y'])), 'OOF coverage')
        gen = torch.Generator(device='cpu').manual_seed(seed); draws = []; prefixes = []
        for _ in range(steps):
            draws.append(torch.randint(len(z['pool_raw_y']), (512,), generator=gen).numpy())
            prefixes.append([128, 256, 512][int(torch.randint(3, (1,), generator=gen))])
        c.equal(z['sample_indices'], np.stack(draws), 'positional samples'); c.equal(z['sampled_prefix'], np.asarray(prefixes), 'prefix samples')
        c.equal(z['local_positions'], np.random.default_rng(seed + 9191).choice(len(z['pool_raw_y']), 512, replace=False), 'local probe')
        teacher = z['teacher_lp'].astype(np.float64); teacher_prob = np.exp(teacher)
        assert np.isfinite(teacher).all() and np.max(np.abs(logsumexp(teacher, axis=1))) < 2e-5
        assert len(meta['history']) == 3 and len(meta['loss_history']) == 100
        for j, step in enumerate(checkpoints):
            assert meta['history'][j]['step'] == step
            for panel in ['test', 'local']:
                scores = metrics(z[panel + '_lp'][j], z[panel + '_y'], mu, scale)
                for metric, value in scores.items(): c.close(value, meta['history'][j][panel][metric], key + arm + panel + metric)
                rows.append({'dataset': record['dataset'], 'seed': record['seed'], 'arm': arm, 'step': step, 'panel': panel, **scores})
        for j, row in enumerate(meta['loss_history']):
            lp = trace[j].astype(np.float64); t = teacher[draws[j]]; p = teacher_prob[draws[j]]
            assert np.isfinite(lp).all() and np.max(np.abs(logsumexp(lp, axis=1))) < 2e-5
            target = z['pool_scaled_y'][draws[j]].astype(np.float64)
            indexes = np.clip(np.floor((np.clip(target, -10, 10) + 10) * 102.4).astype(np.int64), 0, 2047)
            ce = float(-lp[np.arange(len(target)), indexes].mean()); kl = float(np.sum(p * (t - lp), axis=1).mean())
            for name, value in [('ce', ce), ('kl', kl), ('loss', ce + kl)]:
                c.close(value, row[name], 'training ' + name, 2e-5); max_loss_error = max(max_loss_error, abs(value - row[name]))
            assert np.isfinite(row['gradient_norm_before_clip']) and row['gradient_norm_before_clip'] > 0
            assert row['prefix'] == prefixes[j] and row['step'] == j + 1
            expected_lr = .0015 + (.03 - .0015) * (1 + np.cos(np.pi * j / 100)) / 2
            c.close(row['learning_rate'], expected_lr, 'learning rate')
    for arm in ARMS[1:3]:
        for name in ['initial_tokens', 'initial_labels', 'sample_indices', 'sampled_prefix']:
            c.equal(fits[arm][name], fits['original'][name], 'shared ' + name)
        c.equal(fits[arm]['test_lp'][0], fits['original']['test_lp'][0], 'shared encoded predictions')
    for name in ['teacher_lp', 'teacher_half0', 'teacher_half1', 'pool_raw_y', 'pool_scaled_y', 'pool_positions', 'sample_indices', 'sampled_prefix']:
        c.equal(fits[ARMS[2]][name], fits[ARMS[3]][name], 'paired 5% ' + name)
    result = {'passed': True, 'condition_key': key, 'fits': 4, 'prediction_panels': 24, 'training_steps': 400,
              'hash_checks': c.hashes, 'exact_array_checks': c.exact, 'numeric_fields_checked': c.numeric,
              'maximum_absolute_loss_discrepancy': max_loss_error, 'completion_sha256': sha(dest / 'completion.json'),
              'auditor_sha256': sha(__file__), 'metric_rows': rows}
    write(output / (key + '.json'), result)
    print('AUDITED', key, '400 updates; 24 prediction panels', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--follow', action='store_true'); args = parser.parse_args()
    run = BASE / 'primary'; output = BASE / 'primary_audit'; output.mkdir(exist_ok=True)
    protocol = read(run / 'protocol.json'); c = Checks()
    for path, digest in protocol['source_sha256'].items(): c.hash(ROOT / path, digest)
    assert protocol['precision'] == 'fp32' and not protocol['tf32']
    assert len(protocol['records']) == 24 and len({r['dataset'] for r in protocol['records']}) == 8
    audit_protocol = {'primary_protocol_sha256': sha(run / 'protocol.json'), 'auditor_sha256': sha(__file__),
                      'independent_metric_helper_sha256': sha(HERE / 'audit_regression.py')}
    if (output / 'protocol.json').exists(): assert read(output / 'protocol.json') == audit_protocol
    else: write(output / 'protocol.json', audit_protocol)
    done = {}
    while len(done) < 24:
        for record in protocol['records']:
            key = record['condition_key']
            if key in done: continue
            path = output / (key + '.json'); producer = run / 'conditions' / key / 'completion.json'
            if path.exists():
                saved = read(path); assert saved['passed'] and saved['auditor_sha256'] == sha(__file__)
                assert saved['completion_sha256'] == sha(producer); done[key] = saved
            elif producer.exists(): done[key] = audit_condition(record, protocol, run, output)
        if len(done) == 24: break
        if not args.follow: raise RuntimeError(f'Only {len(done)}/24 conditions available')
        if (run / 'error.json').exists(): raise RuntimeError('Primary producer failed; preserve all completed results')
        time.sleep(2)
    while not (run / 'completion.json').exists():
        assert args.follow and not (run / 'error.json').exists(); time.sleep(1)
    complete = read(run / 'completion.json'); assert complete['complete'] and complete['fits'] == 96
    assert complete['protocol_sha256'] == sha(run / 'protocol.json')
    for key, digest in complete['condition_completion_sha256'].items():
        assert done[key]['completion_sha256'] == digest
    for path, digest in protocol['source_sha256'].items(): c.hash(ROOT / path, digest)
    results = list(done.values())
    summary = {'passed': True, 'datasets': 8, 'conditions': 24, 'fits': 96, 'prediction_panels': 576, 'training_steps': 9600,
               'hash_checks': c.hashes + sum(r['hash_checks'] for r in results),
               'exact_array_checks': sum(r['exact_array_checks'] for r in results),
               'numeric_fields_checked': sum(r['numeric_fields_checked'] for r in results),
               'maximum_absolute_loss_discrepancy': max(r['maximum_absolute_loss_discrepancy'] for r in results),
               'primary_completion_sha256': sha(run / 'completion.json'), 'audit_protocol': audit_protocol,
               'condition_audit_sha256': {key: sha(output / (key + '.json')) for key in done}}
    write(output / 'completion.json', summary)
    print('COMPLETE INDEPENDENT CPU AUDIT', json.dumps({k:v for k,v in summary.items() if k != 'condition_audit_sha256'}), flush=True)


if __name__ == '__main__': main()
