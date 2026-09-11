#!/usr/bin/env python3
"""Source-locked four-arm compatibility replay and complete 96-fit campaign."""
import argparse
import json
import shutil
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from regression_runtime import ROOT, HERE, BASE, ARMS, RegressionRuntime, arrays, checkpoint, dump, sha
from regression_fit import fit
from run_preflight import model_digest


def read(p): return json.loads(Path(p).read_text())


def lock(compatibility):
    prep = read(BASE / 'prepared/completion.json'); audit = read(BASE / 'preparation_audit.json')
    smoke_audit = read(BASE / 'smoke/cpu_audit.json'); parity = read(BASE / 'smoke/native_parity_cpu_audit.json')
    assert prep['complete'] and audit['passed'] and smoke_audit['passed'] and parity['passed']
    assert sha(BASE / 'prepared/completion.json') == audit['preparation_completion_sha256']
    assert sha(BASE / 'smoke/completion.json') == smoke_audit['completion_sha256']
    assert sha(BASE / 'smoke/native_parity.npz') == parity['parity_array_sha256']
    for p, h in read(BASE / 'preparation_protocol.json')['source_sha256'].items(): assert sha(ROOT / p) == h
    records = sorted(prep['conditions'], key=lambda r: (r['task_id'], r['seed']))
    assert len(records) == 24 and len({r['dataset'] for r in records}) == 8
    if compatibility: records = records[:1]
    else:
        check = read(BASE / 'smoke_compatibility/completion.json'); assert check['complete'] and check['compatibility_passed']
        assert sha(HERE / 'regression_fit.py') == read(BASE / 'smoke_compatibility/protocol.json')['source_sha256'][str((HERE / 'regression_fit.py').relative_to(ROOT))]
        assert shutil.disk_usage(BASE).free > 50 * 1024 ** 3
    source_paths = list(read(BASE / 'smoke/protocol.json')['source_sha256'])
    source_paths += [str((HERE / name).relative_to(ROOT)) for name in ['regression_fit.py','run_primary.py','PRIMARY_PROTOCOL.md','verify_native_parity_v2.py']]
    source_paths = sorted(set(source_paths))
    protocol = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'compatibility': compatibility,
                'records': records, 'arms': ARMS, 'steps': 3 if compatibility else 100,
                'checkpoints': [0, 1, 3] if compatibility else [0, 25, 100],
                'checkpoint': checkpoint(), 'precision': 'fp32', 'tf32': False, 'torch_threads': 10,
                'attention_backend': 'math', 'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8',
                'source_sha256': {p: sha(ROOT / p) for p in source_paths},
                'preparation_completion_sha256': sha(BASE / 'prepared/completion.json'),
                'preparation_audit_sha256': sha(BASE / 'preparation_audit.json'),
                'native_parity_audit_sha256': sha(BASE / 'smoke/native_parity_cpu_audit.json'),
                'scope': 'Compatibility replay only' if compatibility else 'Fixed eight-task regression study; 96 fits; benchmark-seen tasks.'}
    if not compatibility: protocol['compatibility_completion_sha256'] = sha(BASE / 'smoke_compatibility/completion.json')
    run = BASE / ('smoke_compatibility' if compatibility else 'primary'); path = run / 'protocol.json'
    if path.exists():
        old = read(path)
        assert {k: v for k, v in old.items() if k != 'created_utc'} == {k: v for k, v in protocol.items() if k != 'created_utc'}
        return run, old
    for p in source_paths:
        dest = run / 'source_snapshot' / p; dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / p, dest)
    dump(path, protocol); return run, protocol


def condition(runtime, record, run, protocol):
    key = record['condition_key']; dest = run / 'conditions' / key
    if (dest / 'completion.json').exists():
        complete = read(dest / 'completion.json'); assert complete['protocol_sha256'] == sha(run / 'protocol.json')
        for name, h in complete['files'].items(): assert sha(dest / name) == h
        print('RESUME', key, flush=True); return complete
    assert not dest.exists() or not any(dest.iterdir()), 'Preserve incomplete condition before retry'
    dest.mkdir(parents=True, exist_ok=True); prepared = BASE / 'prepared' / key
    assert sha(prepared / 'source.npz') == record['source_sha256']
    for arm in ARMS: assert sha(prepared / (arm + '.npz')) == record['arms'][arm]['sha256']
    source = arrays(prepared / 'source.npz'); test = runtime.encode(source['normalized_test'])
    subprotocol = {**protocol, 'compile_seed': record['seed'] * 10000}
    before = model_digest(runtime.model); fitted = {}; details = {}; shared = None; teacher_times = {}; start = time.perf_counter()
    for arm in ARMS:
        fixture = arrays(prepared / (arm + '.npz'))
        if arm == ARMS[-1]: pool, labels, teacher, halves = shared
        else:
            pool = runtime.encode(fixture['features']); labels = torch.from_numpy(fixture['scaled_y']).to(runtime.device)
            torch.cuda.synchronize(); begin = time.perf_counter()
            teacher, halves = runtime.teacher(pool, labels, subprotocol['compile_seed'])
            torch.cuda.synchronize(); teacher_times[arm] = time.perf_counter() - begin
            if arm == ARMS[2]: shared = (pool, labels, teacher, halves)
        if arm != ARMS[0]:
            idx = torch.as_tensor(source['original_initial_indices'], device=runtime.device)
            assert np.array_equal(pool[idx].cpu().numpy(), fitted[ARMS[0]]['initial_tokens'])
            assert np.array_equal(labels[idx].cpu().numpy(), fitted[ARMS[0]]['initial_labels'])
        fitted[arm], details[arm] = fit(runtime, dest, arm, fixture, source, test, pool, labels, teacher, halves, subprotocol)
    for arm in ARMS[1:3]:
        for k in ['initial_tokens','initial_labels','sample_indices','sampled_prefix']:
            assert np.array_equal(fitted[arm][k], fitted['original'][k])
        assert np.array_equal(fitted[arm]['test_lp'][0], fitted['original']['test_lp'][0])
    for k in ['teacher_lp','teacher_half0','teacher_half1','pool_raw_y','pool_scaled_y','pool_positions','sample_indices','sampled_prefix']:
        assert np.array_equal(fitted[ARMS[2]][k], fitted[ARMS[3]][k])
    exact_fields = 0
    if protocol['compatibility']:
        for arm in ARMS:
            original = arrays(BASE / 'smoke' / (arm + '.npz'))
            assert set(original) == set(fitted[arm]) | {'step_lp'}
            for name, value in fitted[arm].items():
                assert np.array_equal(value, original[name]), (arm, name); exact_fields += 1
            trace = np.load(dest / (arm + '_training_lp.npy'), mmap_mode='r')
            assert np.array_equal(trace, original['step_lp']); exact_fields += 1
            old_meta = read(BASE / 'smoke' / (arm + '.json'))
            assert details[arm]['history'] == old_meta['history']
            for a, b in zip(details[arm]['loss_history'], old_meta['loss_history']):
                for name in ['step','prefix','ce','kl','loss','gradient_norm_before_clip','learning_rate']: assert a[name] == b[name], (arm, name)
    after = model_digest(runtime.model); assert before == after
    result = {'complete': True, 'condition_key': key, 'dataset': record['dataset'], 'seed': record['seed'], 'fits': 4,
              'protocol_sha256': sha(run / 'protocol.json'), 'elapsed_seconds': time.perf_counter() - start,
              'teacher_seconds': teacher_times, 'frozen_state_before_sha256': before, 'frozen_state_after_sha256': after,
              'shared_initial_predictions_exact': True, 'paired_5pct_teacher_exact': True,
              'compatibility_exact_array_fields': exact_fields, 'compatibility_passed': protocol['compatibility'] and exact_fields > 0,
              'replay_errors': {arm: details[arm]['roundtrip_prediction_max_error'] for arm in ARMS},
              'files': {p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name != 'completion.json'}}
    dump(dest / 'completion.json', result); print('COMPLETE CONDITION', key, flush=True); return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--compatibility', action='store_true'); args = parser.parse_args()
    run, protocol = lock(args.compatibility)
    try:
        torch.set_num_threads(10); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        runtime = RegressionRuntime(); dump(run / 'runtime.json', {'torch': str(torch.__version__), 'device': torch.cuda.get_device_name(),
             'checkpoint': runtime.latent._encoded_selection_checkpoint, 'precision': 'fp32', 'tf32': False})
        done = [condition(runtime, record, run, protocol) for record in protocol['records']]
        for p, h in protocol['source_sha256'].items(): assert sha(ROOT / p) == h
        dump(run / 'completion.json', {'complete': True, 'conditions': len(done), 'fits': 4 * len(done),
             'protocol_sha256': sha(run / 'protocol.json'), 'compatibility_passed': args.compatibility and all(d['compatibility_passed'] for d in done),
             'condition_completion_sha256': {d['condition_key']: sha(run / 'conditions' / d['condition_key'] / 'completion.json') for d in done}})
        print('COMPLETE CAMPAIGN', len(done) * 4, 'fits', flush=True)
    except Exception:
        dump(run / 'error.json', {'traceback': traceback.format_exc(), 'protocol_sha256': sha(run / 'protocol.json')}); raise


if __name__ == '__main__': main()
