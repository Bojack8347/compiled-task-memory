#!/usr/bin/env python3
"""Independent CPU audit of class-support swaps and matched-initializer fits."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_mechanism import require, sha, array_sha, independent_order, paper_metrics, independent_geometry, paired_summary
from audit_interactions import arrays, compare

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / 'results/review_revision/failure_mechanism'
ARMS = ('original', 'enrich01_sameinit', 'enrich05_sameinit', 'enrich05_newinit')


def preparation(directory, protocol):
    done = json.loads((directory / 'preparation_completion.json').read_text())
    require(done['passed'] and done['conditions'] == 24 and done['arms_per_condition'] == 4, 'Preparation grid incomplete')
    require(done['protocol_sha256'] == sha(directory / 'protocol.json'), 'Preparation protocol binding differs')
    conditions = protocol['conditions']
    names = {r['dataset'] for r in conditions}
    require(len(names) == 8 and {(r['dataset'], r['seed']) for r in conditions} == {(d, s) for d in names for s in (41, 42, 43)}, 'Coverage task/seed grid differs')
    require(all(r['order'] == 'classsorted' for r in conditions), 'Unexpected arrival order')
    for name, digest in protocol['source_sha256'].items():
        require(sha(ROOT / name) == sha(directory / 'source_snapshot' / name) == digest, 'Locked source differs: ' + name)
    swap_counts = []
    for record in conditions:
        key = record['condition_key']; dest = directory / 'prepared' / key
        require(sha(dest / 'preparation.json') == protocol['prepared'][key]['preparation_sha256'], 'Condition preparation metadata changed')
        meta = json.loads((dest / 'preparation.json').read_text())
        source = BASE / 'prepared' / (key + '.npz')
        require(sha(source) == meta['source_fixture_sha256'], 'Source fixture changed')
        require(sha(BASE / 'prepared' / (key + '.json')) == meta['source_metadata_sha256'], 'Source metadata changed')
        f = arrays(source); seed = int(record['seed']) * 10000
        n = len(f['shard_0_labels']); original_idx = f['initial_0_indices']
        require(np.all(f['shard_0_labels'] == 0), 'Original first shard not pure class0')
        rng = np.random.default_rng(seed + 23001)
        eligible = np.array([i for i in range(n) if i not in set(original_idx)], dtype=np.int64)
        eligible = rng.permutation(eligible)
        donors = np.asarray([(i, j) for i in range(1, 4) for j in np.flatnonzero(f[f'shard_{i}_labels'] == 1)], dtype=np.int64)
        donors = donors[rng.permutation(len(donors))]
        original_positions = np.concatenate([f[f'shard_{i}_positions'] for i in range(4)])
        q01, q05 = None, None
        for arm in ARMS:
            path = dest / (arm + '.npz')
            require(sha(path) == protocol['prepared'][key]['arms'][arm] == meta['arms'][arm]['array_sha256'], 'Arm preparation SHA differs')
            a = arrays(path); fraction = protocol['arms'][arm][0]
            q = 0 if fraction == 0 else min(max(1, int(round(fraction * n))), len(eligible), len(donors))
            replace, donor = eligible[:q], donors[:q]
            require(np.array_equal(a['replaced_first_positions'], replace) and np.array_equal(a['donor_shard_and_local_positions'], donor), 'Training-only swap selection differs')
            require(not np.intersect1d(replace, original_idx).size, 'Initialization member was swapped')
            expected_f = [f[f'shard_{i}_features'].copy() for i in range(4)]
            expected_y = [f[f'shard_{i}_labels'].copy() for i in range(4)]
            expected_pos = [f[f'shard_{i}_positions'].copy() for i in range(4)]
            for local, (di, dj) in zip(replace, donor):
                for target in (expected_f, expected_y, expected_pos):
                    old0, old_donor = target[0][local].copy(), target[di][dj].copy()
                    target[0][local] = old_donor; target[di][dj] = old0
            require(np.array_equal(a['features'], expected_f[0]) and np.array_equal(a['labels'], expected_y[0]) and np.array_equal(a['positions'], expected_pos[0]), 'Counterfactual first pool differs')
            for i in range(1, 4):
                require(np.array_equal(a[f'counterfactual_shard_{i}_positions'], expected_pos[i]), 'Donor-shard replacement lineage differs')
            all_positions = np.concatenate(expected_pos)
            require(np.array_equal(np.sort(all_positions), np.sort(original_positions)), 'Global training pool positions changed')
            require(not np.intersect1d(all_positions, f['calibration_positions']).size, 'Calibration row entered intervention')
            for original, modified in (([f[f'shard_{i}_features'] for i in range(4)], expected_f), ([f[f'shard_{i}_labels'] for i in range(4)], expected_y)):
                require(np.array_equal(np.concatenate(original)[np.argsort(original_positions)], np.concatenate(modified)[np.argsort(all_positions)]), 'Global feature/label multiset changed')
            idx = original_idx if arm != 'enrich05_newinit' else independent_order(expected_y[0], 512, seed)
            require(np.array_equal(a['initial_indices'], idx) and np.array_equal(a['initial_labels'], expected_y[0][idx].astype(np.float32)), 'Intervention initializer differs')
            require(np.array_equal(a['original_initial_tokens'], f['initial_0_tokens']) and np.array_equal(a['original_initial_labels'], f['initial_0_labels']), 'Saved original initializer differs')
            require(np.array_equal(expected_f[0][original_idx], f['shard_0_features'][original_idx]) and np.array_equal(expected_y[0][original_idx], f['initial_0_labels']), 'Original initializer source row changed')
            require(np.array_equal(a['outgoing_global_positions'], f['shard_0_positions'][replace]) and np.array_equal(a['incoming_global_positions'], expected_pos[0][replace]), 'Recorded swap source identities differ')
            require(meta['arms'][arm]['swapped_rows'] == q and meta['arms'][arm]['fraction_actual'] == q / n, 'Reported swap count differs')
            require(meta['arms'][arm]['pool_features_sha256'] == array_sha(a['features']) and meta['arms'][arm]['pool_labels_sha256'] == array_sha(a['labels']), 'Reported pool hashes differ')
            if arm == 'enrich01_sameinit': q01 = q
            if arm == 'enrich05_sameinit': q05 = q
            swap_counts.append({'condition_key': key, 'dataset': record['dataset'], 'seed': record['seed'], 'arm': arm, 'swaps': q, 'fraction': q / n})
        require(0 < q01 < q05, 'Nested enrichment amounts invalid')
        a, b = arrays(dest / 'enrich05_sameinit.npz'), arrays(dest / 'enrich05_newinit.npz')
        require(np.array_equal(a['features'], b['features']) and np.array_equal(a['labels'], b['labels']) and np.array_equal(a['positions'], b['positions']), 'Five-percent pool pair differs')
    result = {'passed': True, 'conditions': 24, 'arm_fixtures': 96, 'protocol_sha256': sha(directory / 'protocol.json'),
              'swap_counts': swap_counts, 'auditor_sha256': sha(Path(__file__)),
              'scope': 'Independently regenerated swaps, source positions, full-pool feature/label conservation, unchanged initializer rows and class-aware selection.'}
    (directory / 'independent_preparation_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def fit_audit(directory, protocol, smoke):
    import torch
    torch.set_num_threads(4)
    run = directory / ('smoke' if smoke else 'primary')
    complete = json.loads((run / 'completion.json').read_text())
    runtime = json.loads((run / 'runtime.json').read_text())
    require(runtime['checkpoint']['sha256'] == protocol['checkpoint']['sha256'] == sha(Path(runtime['checkpoint']['path'])), 'Loaded checkpoint differs')
    require(complete['passed'] and complete['protocol_sha256'] == sha(directory / 'protocol.json'), 'Fit completion protocol differs')
    records = [r for r in protocol['conditions'] if not smoke or r['condition_key'] == 'APSFailure--s41--classsorted']
    require(complete['conditions'] == len(records) == (1 if smoke else 24), 'Fit condition count differs')
    require(complete['fits'] == 4 * len(records), 'Fit count differs')
    checkpoints = [0, 1, 3] if smoke else [0, 25, 100]; steps = checkpoints[-1]
    metrics_rows = []; teacher_rows = []; max_error = 0.; checked = 0; checked_fields = 0; replay = []
    for record in records:
        key = record['condition_key']; dest = run / 'fits' / key
        require(sha(dest / 'completion.json') == complete['condition_completion_sha256'][key], 'Condition completion changed')
        done = json.loads((dest / 'completion.json').read_text())
        for name, digest in done['files'].items(): require(sha(dest / name) == digest, 'Fit artifact changed')
        require(done['all_shared_initial_predictions_match_original_exactly'] and done['five_percent_pool_and_teacher_match_exactly'], 'Paired-initializer integrity flag failed')
        source = arrays(BASE / 'prepared' / (key + '.npz')); n = len(source['shard_0_labels']); seed = int(record['seed']) * 10000
        old_path = ROOT / 'results/review_revision/encoded_selection/primary/predictions' / key / 'arrival_0.npz'
        require(sha(old_path) == protocol['parent_first_prediction_sha256'][key], 'Parent first-leaf predictions changed')
        old = arrays(old_path); gen = torch.Generator(device='cpu').manual_seed(seed)
        samples, prefix = [], []
        for step in range(steps):
            samples.append(torch.randint(n, (min(512, n),), generator=gen).numpy())
            prefix.append((128, 256, 512)[int(torch.randint(3, (1,), generator=gen))])
        samples, prefix = np.stack(samples), np.asarray(prefix)
        halves = np.array_split(np.random.default_rng(seed + 1234).permutation(n), 2)
        teachers = {}
        for arm in ARMS:
            prep = arrays(directory / 'prepared' / key / (arm + '.npz'))
            out = arrays(dest / (arm + '.npz')); meta = json.loads((dest / (arm + '.json')).read_text())
            require(meta['array_sha256'] == sha(dest / (arm + '.npz')) and meta['preparation_sha256'] == sha(directory / 'prepared' / key / (arm + '.npz')), 'Arm input/output hash differs')
            require(np.array_equal(out['checkpoints'], checkpoints) and out['test_lp'].shape == (3, len(source['test_labels']), 2) and out['local_train_lp'].shape == (3, n, 2), 'Checkpoint prediction grid differs')
            require(np.array_equal(out['test_y'], source['test_labels']) and np.array_equal(out['local_y'], prep['labels']), 'Evaluation labels differ')
            require(np.array_equal(out['initial_indices'], prep['initial_indices']) and np.array_equal(out['initial_labels'], prep['initial_labels']), 'Initial slot selection/labels differ')
            require(np.array_equal(out['final_labels'], out['initial_labels']), 'Optimization changed labels')
            require(out['initial_tokens'].shape == out['final_tokens'].shape == (512, 512), 'Slot shape differs')
            require(np.array_equal(out['pool_positions'], prep['positions']), 'Optimized pool identities differ')
            require(np.array_equal(out['sample_indices'], samples) and np.array_equal(out['sampled_prefix'], prefix), 'Paired positional schedule differs')
            require(meta['sample_sha256'] == array_sha(samples) and meta['prefix_sha256'] == array_sha(prefix), 'Schedule digest differs')
            for i in (0, 1): require(np.array_equal(out[f'teacher_half{i}'], halves[i]), 'OOF half changed')
            require(np.max(np.abs(np.exp(out['teacher_lp'].astype(float)).sum(1) - 1)) < 1e-5, 'Teacher LP normalization differs')
            teachers[arm] = out['teacher_lp']
            teacher_p = torch.from_numpy(out['teacher_lp'].copy()).exp().numpy()
            target_y = out['local_y']; onehot = np.eye(2, dtype=np.float32)[target_y]
            mixed = .5 * (onehot + teacher_p)
            tm = meta['teacher']
            teacher_expected = {
                'mean_correct_probability': float(teacher_p[np.arange(n), target_y].mean()),
                'mean_positive_probability': float(teacher_p[:, 1].mean()),
                'mean_entropy': float(-(teacher_p * out['teacher_lp']).sum(1).mean()),
                'mean_mixed_target_correct_probability': float(mixed[np.arange(n), target_y].mean()),
                'mean_mixed_target_positive_probability': float(mixed[:, 1].mean())}
            require(tm['fixed_across_optimization_steps'] and tm['class_counts'] == np.bincount(target_y, minlength=2).tolist(), 'Teacher target counts differ')
            for name, value in teacher_expected.items():
                require(abs(value - tm[name]) < 2e-6, 'Teacher summary mismatch: ' + name)
            for c in (0, 1):
                present = target_y == c; observed = tm[f'class{c}']
                require(observed['n'] == int(present.sum()), 'Teacher class count differs')
                fields = {'mean_positive_probability': teacher_p[present, 1],
                          'mean_correct_probability': teacher_p[present, c],
                          'mean_mixed_target_positive_probability': mixed[present, 1]}
                for name, values in fields.items():
                    if len(values): require(abs(float(values.mean()) - observed[name]) < 2e-6, 'Teacher class summary differs')
                    else: require(observed[name] is None, 'Absent-class teacher mean must be undefined')
            require(all(h['teacher'] == tm for h in meta['history']), 'Teacher changed between checkpoints')
            teacher_row = {'condition_key': key, 'dataset': record['dataset'], 'seed': record['seed'], 'arm': arm, **teacher_expected}
            for c in (0, 1):
                teacher_row[f'class{c}_count'] = tm[f'class{c}']['n']
                for name, value in tm[f'class{c}'].items():
                    if name != 'n': teacher_row[f'class{c}_' + name] = value
            teacher_rows.append(teacher_row)
            if arm != 'enrich05_newinit':
                require(np.array_equal(out['initial_tokens'], source['initial_0_tokens']) and np.array_equal(out['initial_labels'], source['initial_0_labels']), 'Shared initializer differs')
                require(np.array_equal(out['test_lp'][0], old['encoded_selected_root512_test_log_probs']), 'Shared encoded prediction differs')
                require(meta['encoded_original_prediction_max_error'] == 0., 'Shared baseline parity failed')
            require(meta['roundtrip_prediction_max_error'] == 0. and meta['frozen_parameters_unchanged'] and meta['fixed_labels_unchanged'], 'Final/frozen integrity failed')
            require(len(meta['loss_history']) == steps and [r['step'] for r in meta['history']] == checkpoints, 'Training history grid differs')
            for i, row in enumerate(meta['loss_history']):
                require(row['step'] == i + 1 and row['prefix'] == prefix[i], 'Loss/prefix step differs')
                require(abs(row['total_loss_before_update'] - row['ce_before_update'] - row['kl_before_update']) < 1e-6, 'CE+KL loss differs')
                expected_lr = .0015 + (.03 - .0015) * (1 + np.cos(np.pi * i / steps)) / 2
                require(abs(row['learning_rate'] - expected_lr) < 1e-12, 'Cosine schedule differs')
            for j, step in enumerate(checkpoints):
                for panel, stem, target in [('test', 'test_lp', 'test_y'), ('local_train', 'local_train_lp', 'local_y')]:
                    actual = paper_metrics(out[stem][j], out[target]); reported = meta['history'][j][panel]
                    require(set(actual) == set(reported), 'Metric fields differ')
                    for name, value in actual.items():
                        max_error = max(max_error, compare(value, reported[name], key + arm + panel + name))
                        checked_fields += 1
                        checked += int(value is not None)
                    metrics_rows.append({'condition_key': key, 'dataset': record['dataset'], 'seed': record['seed'], 'arm': arm, 'step': step, 'panel': panel, **actual})
            for name, value in independent_geometry(out['final_tokens'], out['initial_tokens']).items():
                max_error = max(max_error, compare(value, meta['history'][-1]['geometry'][name], key + arm + 'geometry'))
            if arm == 'original':
                prior = paper_metrics(old['compiled_kl_root512_test_log_probs'], out['test_y'])['auc']
                fresh = paper_metrics(out['test_lp'][-1], out['test_y'])['auc']
                max_error = max(max_error, compare(fresh - prior, meta['fresh_minus_historical_compiled_auc'], key + 'replay'))
                replay.append({'condition_key': key, 'dataset': record['dataset'], 'seed': record['seed'], 'difference_pp': 100 * (fresh - prior)})
        require(np.array_equal(teachers['enrich05_sameinit'], teachers['enrich05_newinit']), 'Five-percent teacher pair differs')
        print('AUDITED COVERAGE ' + key, flush=True)
    frame = pd.DataFrame(metrics_rows); outdir = run / 'independent_analysis'; outdir.mkdir(exist_ok=True)
    frame.to_csv(outdir / 'metrics.csv', index=False); pd.DataFrame(replay).to_csv(outdir / 'replay.csv', index=False)
    pd.DataFrame(teacher_rows).to_csv(outdir / 'teacher_metrics.csv', index=False)
    contrasts = []
    if not smoke:
        for panel in ('test', 'local_train'):
            current = frame[frame.panel == panel]
            for metric in ('auc', 'margin_auc', 'nll_lp', 'class0_nll_lp', 'class1_nll_lp', 'positive_probability'):
                if current[metric].isna().any(): continue
                wide = current.pivot(index=['dataset', 'seed'], columns=['arm', 'step'], values=metric).sort_index()
                def put(name, difference, step):
                    unit = difference.groupby(level='dataset').mean().sort_index(); require(len(unit) == 8, 'Task unit differs')
                    scale = 100 if metric in ('auc', 'margin_auc') else 1
                    contrasts.append({'panel': panel, 'metric': metric, 'comparison': name, 'step': step,
                                      'scale': 'percentage_points' if scale == 100 else 'native', 'dataset_differences': (unit * scale).to_dict(),
                                      'positive_conditions': int((difference > 0).sum()), 'negative_conditions': int((difference < 0).sum()),
                                      'tied_conditions': int((difference == 0).sum()), 'max_absolute_condition_difference': float(difference.abs().max() * scale),
                                      **paired_summary(unit.to_numpy() * scale)})
                for arm in ARMS:
                    for step in checkpoints[1:]:
                        put(arm + '_optimization_gain', wide[(arm, step)] - wide[(arm, 0)], step)
                        if arm != 'original':
                            put(arm + '_minus_original_final', wide[(arm, step)] - wide[('original', step)], step)
                            put(arm + '_minus_original_optimization_gain', wide[(arm, step)] - wide[(arm, 0)] - wide[('original', step)] + wide[('original', 0)], step)
                put('enrich05_newinit_minus_sameinit_baseline', wide[('enrich05_newinit', 0)] - wide[('enrich05_sameinit', 0)], 0)
                put('enrich05_newinit_minus_sameinit_final', wide[('enrich05_newinit', 100)] - wide[('enrich05_sameinit', 100)], 100)
                put('enrich05_newinit_minus_sameinit_optimization_gain', wide[('enrich05_newinit', 100)] - wide[('enrich05_newinit', 0)] - wide[('enrich05_sameinit', 100)] + wide[('enrich05_sameinit', 0)], 100)
    summary = {'scope': 'Exploratory offline support intervention on inspected tasks; dataset means after three seeds; unadjusted intervals.', 'contrasts': contrasts}
    if not smoke:
        replay_frame = pd.DataFrame(replay); unit = replay_frame.groupby('dataset').difference_pp.mean().sort_index()
        summary['fresh_original_minus_historical_compiled_replay'] = {**paired_summary(unit.to_numpy()),
            'max_absolute_per_condition_pp': float(replay_frame.difference_pp.abs().max()), 'median_absolute_per_condition_pp': float(replay_frame.difference_pp.abs().median())}
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    result = {'passed': True, 'smoke': smoke, 'conditions': len(records), 'fits': 4 * len(records), 'prediction_cells': len(metrics_rows),
              'metric_scalars_checked': checked, 'metric_fields_checked': checked_fields, 'maximum_numeric_error': max_error, 'protocol_sha256': sha(directory / 'protocol.json'),
              'completion_sha256': sha(run / 'completion.json'), 'auditor_sha256': sha(Path(__file__)),
              'analysis_sha256': {p.name: sha(p) for p in outdir.iterdir() if p.is_file()},
              'scope': 'Independent rank-sum metrics, deterministic swap/source identities, schedules, labels, teacher pairing and task bootstrap; no independent GPU optimization rerun.'}
    (run / 'independent_cpu_audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'analysis_sha256'}), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--prepared-only', action='store_true'); parser.add_argument('--smoke', action='store_true'); args = parser.parse_args()
    directory = BASE / 'coverage_intervention'; protocol = json.loads((directory / 'protocol.json').read_text())
    result = preparation(directory, protocol)
    print(json.dumps({k: v for k, v in result.items() if k != 'swap_counts'}), flush=True)
    if not args.prepared_only: fit_audit(directory, protocol, args.smoke)


if __name__ == '__main__': main()
