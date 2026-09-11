"""Fixed-budget FP32 fit, generalized from the verified three-step smoke."""
import time
import numpy as np
import torch
from regression_runtime import arrays, bin_indices, dump, point_metrics, save, sha
from benchmark_failure_mechanism import schedule


def fit(runtime, run, tag, fixture, source, test, pool, labels, teacher, halves, protocol):
    seed = protocol['compile_seed']; steps = protocol['steps']; checkpoints = protocol['checkpoints']
    initial_idx = fixture['initial_indices']; idx = torch.as_tensor(initial_idx, device=runtime.device)
    initial = pool[idx].detach().clone(); slot_y = labels[idx].detach().clone()
    slots = torch.nn.Parameter(initial.clone()); versions = [p._version for p in runtime.model.parameters()]
    assert all(not p.requires_grad for p in runtime.model.parameters())
    draws, prefixes = schedule(seed, len(labels), steps)
    local_positions = np.random.default_rng(seed + 9191).choice(len(labels), min(512, len(labels)), replace=False)
    local = pool[torch.as_tensor(local_positions, device=runtime.device)]
    targets = torch.from_numpy(bin_indices(fixture['scaled_y'])).to(runtime.device)
    mu = float(source['target_mean']); scale = float(source['target_scale'])
    optimizer = torch.optim.Adam([slots], lr=.03)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=.0015)
    test_lp = []; local_lp = []; history = []; losses = []; observations = []
    trace_path = run / (tag + '_training_lp.npy')
    trace_tmp = run / (tag + '_training_lp.tmp.npy')
    trace = np.lib.format.open_memmap(trace_tmp, mode='w+', dtype=np.float32, shape=(steps, min(512, len(labels)), 2048))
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
    for step in range(steps):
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
        trace[step] = lp.detach().cpu().numpy()
        losses.append({'step': step + 1, 'prefix': k, 'ce': float(ce.detach()), 'kl': float(kl.detach()),
                       'loss': float(loss.detach()), 'gradient_norm_before_clip': norm, 'learning_rate': lr, 'gradient_step_seconds': elapsed})
        if step + 1 in checkpoints: observe(step + 1)
    assert versions == [p._version for p in runtime.model.parameters()]
    assert torch.equal(slot_y, labels[idx])
    trace.flush(); del trace; trace_tmp.replace(trace_path)
    path = run / (tag + '.npz')
    save(path, checkpoints=np.asarray(checkpoints), test_lp=np.stack(test_lp), local_lp=np.stack(local_lp),
         test_y=source['test_raw_y'], local_y=fixture['raw_y'][local_positions],
         local_positions=local_positions, initial_tokens=initial.cpu().numpy(), initial_labels=slot_y.cpu().numpy(),
         initial_indices=initial_idx, final_tokens=slots.detach().cpu().numpy(), final_labels=slot_y.cpu().numpy(),
         pool_raw_y=fixture['raw_y'], pool_scaled_y=fixture['scaled_y'], pool_positions=fixture['positions'],
         teacher_lp=teacher.cpu().numpy(), teacher_half0=halves[0], teacher_half1=halves[1],
         sample_indices=draws, sampled_prefix=prefixes, target_mean=source['target_mean'], target_scale=source['target_scale'])
    z = arrays(path)
    replay = runtime.forward(torch.from_numpy(z['final_tokens']).to(runtime.device), torch.from_numpy(z['final_labels']).to(runtime.device), test).cpu().numpy()
    error = float(np.max(np.abs(replay - z['test_lp'][-1]))); assert error == 0, (tag, error)
    meta = {'tag': tag, 'steps': steps, 'history': history, 'loss_history': losses, 'observation_seconds': observations,
            'roundtrip_prediction_max_error': error, 'frozen_parameters_unchanged': True, 'fixed_labels_unchanged': True,
            'array_sha256': sha(path), 'training_trace_sha256': sha(trace_path),
            'elapsed_seconds': time.perf_counter() - start, 'artifact_bytes': path.stat().st_size + trace_path.stat().st_size}
    dump(run / (tag + '.json'), meta)
    print('FIT', run.name, tag, 'steps=', steps, 'replay_error=0', 'seconds=', round(meta['elapsed_seconds'], 2), flush=True)
    return z, meta
