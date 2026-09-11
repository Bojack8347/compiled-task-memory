#!/usr/bin/env python3
"""Pinned native parity plus one four-arm regression smoke, never primary fits."""
from __future__ import annotations
import json
import os
import shutil
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from regression_runtime import ROOT, HERE, BASE, ARMS, RegressionRuntime, ah, arrays, checkpoint, dump, point_metrics, save, sha, bin_indices
from benchmark_failure_mechanism import schedule


def model_digest(model):
    import hashlib
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def lock():
    prep = json.loads((BASE / 'prepared/completion.json').read_text())
    audit = json.loads((BASE / 'preparation_audit.json').read_text())
    assert prep['complete'] and audit['passed']
    assert sha(BASE / 'prepared/completion.json') == audit['preparation_completion_sha256']
    record = min(prep['conditions'], key=lambda r: (r['task_id'], r['seed']))
    assert record['dataset'] == 'diamonds' and record['seed'] == 41
    for p, h in json.loads((BASE / 'preparation_protocol.json').read_text())['source_sha256'].items(): assert sha(ROOT / p) == h
    assert sha(HERE / 'audit_regression.py') == audit['auditor_sha256']
    paths = [Path(__file__), HERE / 'regression_runtime.py', HERE / 'prepare_regression.py', HERE / 'audit_regression.py',
             HERE / 'PREFLIGHT_PROTOCOL.md', HERE / 'verify_native_parity.py', ROOT / 'benchmark_failure_mechanism.py', ROOT / 'encoded_selection_revision.py',
             ROOT / 'latent_context_runtime.py', ROOT / 'deployment_memory_revision.py', ROOT / 'frame_preprocessing.py']
    paths += [ROOT / '.venv/lib/python3.12/site-packages/tabdpt' / name for name in ('regressor.py','estimator.py','model.py','utils.py')]
    protocol = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'scope': 'Technical preflight only; not the primary regression study.',
                'condition_key': record['condition_key'], 'dataset': record['dataset'], 'task_id': record['task_id'],
                'seed': record['seed'], 'compile_seed': record['seed'] * 10000, 'steps': 3, 'checkpoints': [0, 1, 3], 'arms': ARMS,
                'checkpoint': checkpoint(), 'preparation_audit_sha256': sha(BASE / 'preparation_audit.json'),
                'preparation_completion_sha256': sha(BASE / 'prepared/completion.json'),
                'fixture_hashes': {'source.npz': record['source_sha256'], **{a + '.npz': record['arms'][a]['sha256'] for a in ARMS}},
                'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
                'native_tolerances': {'fp32_logits': 1e-4, 'fp32_log_probabilities': 1e-4, 'fp32_standardized_prediction': 1e-5,
                                      'fp32_total_variation': 1e-5, 'wrapper_prediction_divided_by_context_scale': 1e-5,
                                      'bf16_standardized_prediction': .05, 'bf16_total_variation': .02},
                'execution': {'torch_threads': 10, 'tf32': False, 'precision': 'fp32', 'query_chunk': 1024, 'attention_backend': 'math', 'deterministic_algorithms': True, 'cublas_workspace_config': ':4096:8',
                              'target_coordinate_arithmetic': 'float64 calibration moments, float32 standardized context labels'}}
    run = BASE / 'smoke'; assert not (run / 'protocol.json').exists(), 'Preserve sealed attempts; do not overwrite.'
    for p in paths:
        dest = run / 'source_snapshot' / p.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    dump(run / 'protocol.json', protocol)
    for name, digest in protocol['fixture_hashes'].items(): assert sha(BASE / 'prepared' / record['condition_key'] / name) == digest
    return run, protocol


def native_parity(runtime, run, protocol):
    from tabdpt.utils import normalize_data, generate_random_permutation, pad_x
    from tabdpt import TabDPTRegressor
    limits = protocol['native_tolerances']; evidence = {}; rows = []
    for k in [128, 512]:
        rng = np.random.default_rng(20270910 + k)
        raw = rng.normal(size=(k + 32, 20)).astype(np.float32)
        # Constant and missing columns exercise model preprocessing without changing targets.
        raw[:, 18] = 1.; raw[::17, 19] = np.nan
        target = (100000. + 50. * (2 * raw[:k, 0] - raw[:k, 1] + .1 * rng.normal(size=k))).astype(np.float32)
        x = pad_x(torch.from_numpy(raw).to(runtime.device), runtime.latent.max_features)
        y, mu, scale = normalize_data(torch.from_numpy(target).to(runtime.device), return_mean_std=True)
        with torch.no_grad():
            native = runtime.model(x[None], y[None], torch.tensor([20], device=runtime.device)).squeeze(1)[:, runtime.model.n_out:].float()
            tokens = runtime.encode(runtime.latent.model_preprocess(x, k))
            adapted = runtime.forward(tokens[:k], y, tokens[k:], precision='fp32', logits=True)
            native_lp = torch.log_softmax(native, -1); adapted_lp = torch.log_softmax(adapted, -1)
            native_pred = runtime.expectation(native_lp); adapted_pred = runtime.expectation(adapted_lp)
            low_precision = runtime.forward(tokens[:k], y, tokens[k:], precision='bf16_flash')
            stats = {'context_rows': k, 'queries': 32,
                     'fp32_logits': float((native - adapted).abs().max()),
                     'fp32_log_probabilities': float((native_lp - adapted_lp).abs().max()),
                     'fp32_standardized_prediction': float((native_pred - adapted_pred).abs().max()),
                     'fp32_total_variation': float(.5 * (native_lp.exp() - adapted_lp.exp()).abs().sum(1).max()),
                     'bf16_standardized_prediction': float((native_pred - runtime.expectation(low_precision)).abs().max()),
                     'bf16_total_variation': float(.5 * (native_lp.exp() - low_precision.exp()).abs().sum(1).max())}
        for metric, limit in limits.items():
            if metric in stats and not metric.startswith('bf16_'): assert stats[metric] <= limit, (k, metric, stats[metric], limit)
        stats['bf16_eligible'] = all(stats[name] <= limits[name] for name in ['bf16_standardized_prediction', 'bf16_total_variation'])
        rows.append(stats)
        for key, value in {'raw_features': raw, 'raw_targets': target, 'native_logits': native.cpu().numpy(),
                           'adapter_logits': adapted.cpu().numpy(), 'native_lp': native_lp.cpu().numpy(),
                           'adapter_lp': adapted_lp.cpu().numpy(), 'bf16_lp': low_precision.cpu().numpy(),
                           'context_scaled_y': y.cpu().numpy()}.items(): evidence[f'k{k}_{key}'] = value
        print('NATIVE PARITY', json.dumps(stats), flush=True)
    # Public wrapper parity, including its own imputation, feature permutation and target scaling.
    reg = TabDPTRegressor(normalizer=None, use_flash=False, compile=False, context_reduction='subsample',
                         device='cuda', model_weight_path=str(ROOT / checkpoint()['path']), verbose=False)
    assert Path(reg.path).resolve() == Path(runtime.latent._encoded_selection_checkpoint['path'])
    rng = np.random.default_rng(20270911); raw = rng.normal(size=(288, 20)).astype(np.float32)
    raw[::11, 3] = np.nan
    target = (100000. + 50. * (raw[:256, 0] - 2 * raw[:256, 1])).astype(np.float32)
    reg.fit(raw[:256], target)
    native_prediction = reg.predict(raw[256:], n_ensembles=1, context_size=None, seed=42)
    tx, ty, qx = reg._prepare_prediction(raw[256:], seed=42)
    perm = generate_random_permutation(tx.shape[1], 42)
    stacked = pad_x(torch.cat([tx[:, perm], qx[:, perm]]), runtime.latent.max_features)
    ys, mean, scale = normalize_data(ty, return_mean_std=True)
    tokens = runtime.encode(runtime.latent.model_preprocess(stacked, 256))
    lp = runtime.forward(tokens[:256], ys, tokens[256:], precision='fp32')
    adapted_prediction = (runtime.expectation(lp) * scale + mean).cpu().numpy()
    error = float(np.max(np.abs(native_prediction.astype(np.float64) - adapted_prediction.astype(np.float64))) / float(scale))
    assert error <= limits['wrapper_prediction_divided_by_context_scale'], error
    evidence.update(wrapper_native_prediction=native_prediction, wrapper_adapter_prediction=adapted_prediction,
                    wrapper_target_scale=scale.cpu().numpy(), wrapper_raw_features=raw, wrapper_raw_targets=target)
    save(run / 'native_parity.npz', **evidence)
    result = {'passed': True, 'contexts': rows, 'wrapper_prediction_divided_by_context_scale': error,
              'array_sha256': sha(run / 'native_parity.npz'), 'protocol_sha256': sha(run / 'protocol.json'),
              'production_precision': 'fp32', 'bf16_eligible': all(r['bf16_eligible'] for r in rows),
              'scope': 'Native preprocessing is matched only in this parity check; the intervention freezes calibration coordinates. BF16 diagnostics do not gate FP32 execution.'}
    dump(run / 'native_parity.json', result); print('NATIVE WRAPPER PASSED', error, flush=True)
    del reg
    return result


def fit(runtime, run, tag, fixture, source, test, pool, labels, teacher, halves, protocol):
    seed = protocol['compile_seed']; initial_idx = fixture['initial_indices']; idx = torch.as_tensor(initial_idx, device=runtime.device)
    initial = pool[idx].detach().clone(); slot_y = labels[idx].detach().clone()
    slots = torch.nn.Parameter(initial.clone()); versions = [p._version for p in runtime.model.parameters()]
    assert all(not p.requires_grad for p in runtime.model.parameters())
    draws, prefixes = schedule(seed, len(labels), 3)
    local_positions = np.random.default_rng(seed + 9191).choice(len(labels), min(512, len(labels)), replace=False)
    local = pool[torch.as_tensor(local_positions, device=runtime.device)]
    targets = torch.from_numpy(bin_indices(fixture['scaled_y'])).to(runtime.device)
    mu = float(source['target_mean']); scale = float(source['target_scale'])
    optimizer = torch.optim.Adam([slots], lr=.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3, eta_min=.0015)
    test_lp = []; local_lp = []; history = []; step_lp = []; losses = []; observations = []
    start = time.perf_counter()
    def observe(step):
        torch.cuda.synchronize(); begin = time.perf_counter()
        t = runtime.forward(slots.detach(), slot_y, test).cpu().numpy()
        l = runtime.forward(slots.detach(), slot_y, local).cpu().numpy()
        assert np.isfinite(t).all() and np.isfinite(l).all()
        test_lp.append(t); local_lp.append(l)
        history.append({'step': step, 'test': point_metrics(t, source['test_raw_y'], mu, scale),
                        'local': point_metrics(l, fixture['raw_y'][local_positions], mu, scale)})
        observations.append(time.perf_counter() - begin)
    observe(0)
    for step in range(3):
        torch.cuda.synchronize(); begin = time.perf_counter()
        query = torch.from_numpy(draws[step]).to(runtime.device); k = int(prefixes[step])
        lp = runtime.forward(slots[:k], slot_y[:k], pool[query], enable_grad=True)
        t = teacher[query]; ce = torch.nn.functional.nll_loss(lp, targets[query])
        kl = (t.exp() * (t - lp)).sum(-1).mean(); loss = ce + kl
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True); loss.backward()
        assert torch.isfinite(slots.grad).all()
        norm = float(torch.nn.utils.clip_grad_norm_([slots], 1.)); assert np.isfinite(norm) and norm > 0
        lr = float(optimizer.param_groups[0]['lr']); optimizer.step(); scheduler.step()
        torch.cuda.synchronize(); elapsed = time.perf_counter() - begin
        step_lp.append(lp.detach().cpu().numpy())
        losses.append({'step': step + 1, 'prefix': k, 'ce': float(ce.detach()), 'kl': float(kl.detach()),
                       'loss': float(loss.detach()), 'gradient_norm_before_clip': norm, 'learning_rate': lr, 'gradient_step_seconds': elapsed})
        if step + 1 in [1, 3]: observe(step + 1)
    assert versions == [p._version for p in runtime.model.parameters()]
    assert torch.equal(slot_y, labels[idx])
    path = run / (tag + '.npz')
    save(path, checkpoints=np.asarray([0, 1, 3]), test_lp=np.stack(test_lp), local_lp=np.stack(local_lp),
         step_lp=np.stack(step_lp), test_y=source['test_raw_y'], local_y=fixture['raw_y'][local_positions],
         local_positions=local_positions, initial_tokens=initial.cpu().numpy(), initial_labels=slot_y.cpu().numpy(),
         initial_indices=initial_idx, final_tokens=slots.detach().cpu().numpy(), final_labels=slot_y.cpu().numpy(),
         pool_raw_y=fixture['raw_y'], pool_scaled_y=fixture['scaled_y'], pool_positions=fixture['positions'],
         teacher_lp=teacher.cpu().numpy(), teacher_half0=halves[0], teacher_half1=halves[1],
         sample_indices=draws, sampled_prefix=prefixes, target_mean=source['target_mean'], target_scale=source['target_scale'])
    z = arrays(path)
    replay = runtime.forward(torch.from_numpy(z['final_tokens']).to(runtime.device), torch.from_numpy(z['final_labels']).to(runtime.device), test).cpu().numpy()
    error = float(np.max(np.abs(replay - z['test_lp'][-1]))); assert error == 0, (tag, error)
    meta = {'tag': tag, 'history': history, 'loss_history': losses, 'observation_seconds': observations,
            'roundtrip_prediction_max_error': error, 'frozen_parameters_unchanged': True, 'fixed_labels_unchanged': True,
            'array_sha256': sha(path), 'elapsed_seconds': time.perf_counter() - start, 'artifact_bytes': path.stat().st_size}
    dump(run / (tag + '.json'), meta)
    print('SMOKE FIT', tag, 'replay_error=0', 'seconds=', round(meta['elapsed_seconds'], 2), flush=True)
    return z, meta


def main():
    run, protocol = lock()
    try:
        torch.set_num_threads(10); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        begin = time.perf_counter(); runtime = RegressionRuntime(); state_before = model_digest(runtime.model)
        dump(run / 'runtime.json', {'torch': str(torch.__version__), 'numpy': str(np.__version__), 'device': torch.cuda.get_device_name(),
             'checkpoint': runtime.latent._encoded_selection_checkpoint, 'frozen_state_sha256': state_before,
             'hf_hub_cache': os.environ.get('HF_HUB_CACHE'), 'hf_hub_offline': os.environ.get('HF_HUB_OFFLINE'),
             'attention_backend': 'math', 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(), 'cublas_workspace_config': os.environ['CUBLAS_WORKSPACE_CONFIG'],
             'regression_bins': [runtime.count, runtime.low, runtime.high], 'model_load_seconds': time.perf_counter() - begin})
        native_parity(runtime, run, protocol)
        source_path = BASE / 'prepared' / protocol['condition_key']; source = arrays(source_path / 'source.npz')
        test = runtime.encode(source['normalized_test']); fitted = {}; details = {}; shared = None; teacher_seconds = {}
        start = time.perf_counter()
        for arm in ARMS:
            fixture = arrays(source_path / (arm + '.npz'))
            if arm == ARMS[-1]: pool, labels, teacher, halves = shared
            else:
                pool = runtime.encode(fixture['features']); labels = torch.from_numpy(fixture['scaled_y']).to(runtime.device)
                torch.cuda.synchronize(); clock = time.perf_counter()
                teacher, halves = runtime.teacher(pool, labels, protocol['compile_seed'])
                torch.cuda.synchronize(); teacher_seconds[arm] = time.perf_counter() - clock
                if arm == ARMS[2]: shared = (pool, labels, teacher, halves)
            if arm != ARMS[0]:
                idx = torch.as_tensor(source['original_initial_indices'], device=runtime.device)
                assert np.array_equal(pool[idx].cpu().numpy(), fitted[ARMS[0]]['initial_tokens'])
                assert np.array_equal(labels[idx].cpu().numpy(), fitted[ARMS[0]]['initial_labels'])
            fitted[arm], details[arm] = fit(runtime, run, arm, fixture, source, test, pool, labels, teacher, halves, protocol)
        for arm in ARMS[1:3]:
            for k in ['initial_tokens', 'initial_labels', 'sample_indices', 'sampled_prefix']:
                assert np.array_equal(fitted[arm][k], fitted['original'][k]), (arm, k)
            assert np.array_equal(fitted[arm]['test_lp'][0], fitted['original']['test_lp'][0])
        for k in ['teacher_lp','teacher_half0','teacher_half1','pool_raw_y','pool_scaled_y','pool_positions','sample_indices','sampled_prefix']:
            assert np.array_equal(fitted[ARMS[2]][k], fitted[ARMS[3]][k]), k
        state_after = model_digest(runtime.model); assert state_before == state_after
        done = {'complete': True, 'fits': 4, 'condition_key': protocol['condition_key'], 'protocol_sha256': sha(run / 'protocol.json'),
                'elapsed_smoke_seconds': time.perf_counter() - start, 'teacher_seconds': teacher_seconds,
                'frozen_state_before_sha256': state_before, 'frozen_state_after_sha256': state_after,
                'shared_step0_predictions_exact': True, 'paired_5pct_teacher_exact': True,
                'artifact_replay_max_errors': {arm: details[arm]['roundtrip_prediction_max_error'] for arm in ARMS},
                'files': {p.name: sha(p) for p in run.iterdir() if p.is_file() and p.name not in ['completion.json','error.json']}}
        dump(run / 'completion.json', done); print('COMPLETE FOUR-ARM REGRESSION SMOKE', flush=True)
    except Exception:
        dump(run / 'error.json', {'traceback': traceback.format_exc(), 'protocol_sha256': sha(run / 'protocol.json')})
        raise


if __name__ == '__main__': main()
