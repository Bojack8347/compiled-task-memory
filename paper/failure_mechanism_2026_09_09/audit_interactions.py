#!/usr/bin/env python3
"""Independent CPU metric, lattice-identity and prediction-interaction audit."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_mechanism import require, sha, paper_metrics, independent_order, paired_summary

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODES = ('root512', 'full_union')
DERIVED = ('auc', 'margin_auc', 'nll_lp')


def arrays(path):
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k] for k in a.files}


def compare(actual, expected, label):
    if actual is None or expected is None:
        require(actual is expected, 'Undefined value differs: ' + label)
        return 0.
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), 'Invalid comparison: ' + label)
    error = float(np.max(np.abs(a - b))) if a.size else 0.
    require(error < 1e-9, 'Numeric mismatch: ' + label + ' ' + str(error))
    return error


def direct_dividends(values):
    return np.array([sum((-1) ** (mask.bit_count() - sub.bit_count()) * values[sub]
                         for sub in range(16) if sub & mask == sub) for mask in range(16)])


def permutation_shapley(values, leaf):
    total = 0.
    for order in itertools.permutations(range(4)):
        background = 0
        for j in order:
            if j == leaf:
                total += values[background | (1 << leaf)] - values[background]
                break
            background |= 1 << j
    return total / 24


def prediction_geometry(lp, complete_mask):
    margin = lp[..., 1].astype(float) - lp[..., 0].astype(float)
    delta = margin[15] - margin[0]
    singles = sum(margin[1 << i] - margin[0] for i in range(4))
    residuals = {'after_singletons': delta - singles,
                 'complete_by_incomplete': margin[15] - margin[complete_mask] - margin[15 ^ complete_mask] + margin[0]}
    result = {'all_compiled_delta_rms': float(np.sqrt(np.mean(delta ** 2))),
              'all_compiled_delta_std': float(delta.std())}
    for name, value in residuals.items():
        result.update({name + '_rms': float(np.sqrt(np.mean(value ** 2))),
                       name + '_std': float(value.std()), name + '_mean': float(value.mean()),
                       name + '_max_abs': float(np.max(np.abs(value)))})
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('run', type=Path); args = parser.parse_args()
    run = args.run.resolve(); protocol = json.loads((run / 'protocol.json').read_text())
    done = json.loads((run / 'completion.json').read_text())
    require(done['complete'] and done['protocol_sha256'] == sha(run / 'protocol.json'), 'Incomplete interaction experiment')
    require(done['fitted_leaves'] == protocol['fitted_leaves'] == 0, 'Interaction pass fitted new leaves')
    require(protocol['masks'] == list(range(16)) and protocol['modes'] == list(MODES), 'Interaction grid changed')
    expected_n = 2 if protocol['smoke'] else 48
    require(len(protocol['records']) == done['conditions'] == expected_n, 'Condition count differs')
    for file, digest in protocol['source_sha256'].items():
        require(sha(ROOT / file) == sha(run / 'source_snapshot' / file) == digest, 'Locked source changed: ' + file)
    runtime = json.loads((run / 'runtime.json').read_text())
    require(runtime['actual_checkpoint']['sha256'] == protocol['checkpoint']['sha256'] == sha(Path(runtime['actual_checkpoint']['path'])), 'Checkpoint identity differs')
    records, effects, geometry = [], [], []
    max_error = 0.; checked_metrics = 0; checked_derived = 0
    for record in protocol['records']:
        key = record['condition_key']; dest = run / 'conditions' / key
        require(sha(dest / 'completion.json') == done['condition_completion_sha256'][key], 'Condition completion changed')
        complete = json.loads((dest / 'completion.json').read_text())
        require(complete['protocol_sha256'] == sha(run / 'protocol.json'), 'Condition protocol differs')
        for name, digest in complete['files'].items():
            require(sha(dest / name) == digest, 'Condition artifact changed')
        require(sha(ROOT / record['fixture_file']) == record['fixture_sha256'], 'Fixture changed')
        with np.load(ROOT / record['fixture_file'], allow_pickle=False) as fixture:
            y = fixture['test_labels']; leaf_labels = np.stack([fixture[f'initial_{i}_labels'] for i in range(4)])
            class_complete = [len(np.unique(fixture[f'shard_{i}_labels'])) == 2 for i in range(4)]
            for i in range(4):
                require(np.array_equal(leaf_labels[i], fixture[f'compiled_{i}_labels']), 'Slot label mutation')
        out = arrays(dest / 'predictions.npz')
        require(np.array_equal(y, out['test_y']) and np.array_equal(leaf_labels, out['leaf_labels']), 'Saved labels differ')
        require(np.array_equal(class_complete, out['class_complete']), 'Coverage classification differs')
        require(np.array_equal(out['masks'], np.arange(16)) and np.array_equal(out['compile_masks'], [[(m >> i) & 1 for i in range(4)] for m in range(16)]), 'Compile masks differ')
        require(out['coalition_lp'].shape == (16, 2, len(y), 2), 'Coalition LP shape differs')
        require(out['standalone_lp'].shape == (4, 2, len(y), 2), 'Standalone LP shape differs')
        lineages = np.asarray([[i, j] for i in range(4) for j in range(512)])
        selection = independent_order(leaf_labels.ravel(), 512, int(record['seed']))
        require(np.array_equal(out['root_lineage'], lineages[selection]), 'Root lineage differs')
        require(np.array_equal(out['root_labels'], leaf_labels.ravel()[selection]) and np.array_equal(out['union_labels'], leaf_labels.ravel()), 'Context labels differ')
        require(complete['shared_root_lineage_and_labels'] and complete['frozen_parameters_unchanged'], 'Integrity flag failed')
        require(complete['source_prediction_max_error'] == 0., 'Prior parity failed')
        prior = arrays(ROOT / record['prior_prediction_file'])
        require(sha(ROOT / record['prior_prediction_file']) == record['prior_prediction_sha256'], 'Prior coalition data changed')
        old = {}
        for state, ref in record['old_predictions'].items():
            require(sha(ROOT / ref['file']) == ref['sha256'], 'Parent prediction data changed')
            old[state] = arrays(ROOT / ref['file'])
        complete_mask = sum(1 << i for i in range(4) if class_complete[i])
        known = {'encoded': 0, 'compiled': 15, 'coverage_gate': complete_mask, 'incomplete_only': 15 ^ complete_mask}
        require(complete['known_coalition_masks'] == known, 'Known coalition masks differ')
        for coalition, mask in known.items():
            for mode_index, mode in enumerate(MODES):
                require(np.array_equal(out['coalition_lp'][mask, mode_index], prior[f'{coalition}__arrival_3__{mode}']), 'Previous four-coalition LP mismatch')
        for objective, mask, state in [('encoded_selected', 0, 0), ('compiled_kl', 15, 1)]:
            require(np.array_equal(out['standalone_lp'][0, state], old['arrival_0'][objective + '_root512_test_log_probs']), 'Parent first-leaf prediction mismatch')
            for mode_index, mode in enumerate(MODES):
                require(np.array_equal(out['coalition_lp'][mask, mode_index], old['arrival_3'][objective + '_' + mode + '_test_log_probs']), 'Parent fourth-arrival prediction mismatch')
        reported = json.loads((dest / 'results.json').read_text())
        indexed = {}
        for row in reported['rows']:
            identity = ('coalition', row['mask'], row['mode']) if row['cell'] == 'coalition' else ('standalone', row['leaf_index'], int(row['compiled']))
            require(identity not in indexed, 'Duplicate primitive metric row')
            indexed[identity] = row
        require(len(indexed) == 40, 'Primitive metric grid differs')
        calculated = {}
        for mask in range(16):
            for mode_index, mode in enumerate(MODES):
                identity = ('coalition', mask, mode)
                calculated[identity] = paper_metrics(out['coalition_lp'][mask, mode_index], y)
        for leaf, state in itertools.product(range(4), range(2)):
            identity = ('standalone', leaf, state)
            calculated[identity] = paper_metrics(out['standalone_lp'][leaf, state], y)
        base = {k: record[k] for k in ('condition_key', 'dataset', 'seed', 'order')}
        for identity, metric in calculated.items():
            require(set(metric) == set(indexed[identity]['metrics']), 'Primitive metric set differs')
            for name, value in metric.items():
                max_error = max(max_error, compare(value, indexed[identity]['metrics'][name], key + str(identity) + name)); checked_metrics += 1
            records.append({**base, 'cell': identity[0], 'index': identity[1], 'mode_or_state': identity[2], **metric})
        derived = json.loads((dest / 'interactions.json').read_text())
        for mode_index, mode in enumerate(MODES):
            geometry.append({**base, 'mode': mode, **prediction_geometry(out['coalition_lp'][:, mode_index], complete_mask)})
            for metric in DERIVED:
                values = np.asarray([calculated[('coalition', m, mode)][metric] for m in range(16)])
                div = direct_dividends(values); report = derived['coalition_interactions'][mode][metric]
                by_order = {str(k): float(sum(div[m] for m in range(1, 16) if m.bit_count() == k)) for k in range(1, 5)}
                fields = {'all_compiled_minus_encoded': values[15] - values[0],
                          'sum_singleton_effects': by_order['1'],
                          'nonadditive_residual': values[15] - values[0] - by_order['1']}
                for name, value in fields.items():
                    max_error = max(max_error, compare(value, report[name], key + mode + metric + name)); checked_derived += 1
                    effects.append({**base, 'mode': mode, 'metric': metric, 'effect': name, 'value': value})
                two_block = values[15] - values[complete_mask] - values[15 ^ complete_mask] + values[0]
                effects.append({**base, 'mode': mode, 'metric': metric, 'effect': 'complete_by_incomplete_interaction', 'value': two_block})
                max_error = max(max_error, compare(div, report['dividends_by_mask'], key + 'dividends')); checked_derived += 16
                for k, value in by_order.items():
                    max_error = max(max_error, compare(value, report['sum_dividends_by_order'][k], key + 'order' + k)); checked_derived += 1
                for leaf in range(4):
                    actual = report['leaf_marginals'][leaf]
                    expected = {'encoded_background_delta': values[1 << leaf] - values[0],
                                'compiled_background_delta': values[15] - values[15 ^ (1 << leaf)],
                                'shapley_delta': permutation_shapley(values, leaf)}
                    for name, value in expected.items():
                        max_error = max(max_error, compare(value, actual[name], key + name)); checked_derived += 1
                        effects.append({**base, 'mode': mode, 'metric': metric, 'effect': name + '_leaf' + str(leaf), 'value': value})
                    require(len(actual['all_background_marginals']) == 8, 'Leaf background grid differs')
                    for marginal in actual['all_background_marginals']:
                        background = marginal['background_mask']
                        require(background & (1 << leaf) == 0, 'Leaf present in own background')
                        max_error = max(max_error, compare(values[background | (1 << leaf)] - values[background], marginal['delta'], key + 'marginal')); checked_derived += 1
                pairs = {(r['leaf_i'], r['leaf_j'], r['background_mask']): r for r in report['pair_second_differences']}
                require(len(pairs) == 24, 'Pair background grid differs')
                for (i, j, background), pair in pairs.items():
                    require(i < j and background & ((1 << i) | (1 << j)) == 0, 'Invalid pair background')
                    value = values[background | (1 << i) | (1 << j)] - values[background | (1 << i)] - values[background | (1 << j)] + values[background]
                    max_error = max(max_error, compare(value, pair['second_difference'], key + 'pair')); checked_derived += 1
        for leaf in range(4):
            for metric in DERIVED:
                delta = calculated[('standalone', leaf, 1)][metric] - calculated[('standalone', leaf, 0)][metric]
                max_error = max(max_error, compare(delta, derived['standalone_differences'][leaf]['compiled_minus_encoded'][metric], key + 'standalone')); checked_derived += 1
                effects.append({**base, 'mode': 'standalone', 'metric': metric, 'effect': 'compiled_minus_encoded_leaf' + str(leaf), 'value': delta,
                                'class_complete': class_complete[leaf], 'leaf_index': leaf})
        for group_name, complete_value in [('complete', True), ('incomplete', False)]:
            leaves = [i for i in range(4) if class_complete[i] == complete_value]
            if not leaves:
                continue
            for metric in DERIVED:
                standalone_mean = np.mean([calculated[('standalone', i, 1)][metric] - calculated[('standalone', i, 0)][metric] for i in leaves])
                effects.append({**base, 'mode': 'standalone', 'metric': metric,
                                'effect': 'compiled_minus_encoded_' + group_name + '_leaves_mean', 'value': standalone_mean})
                for mode in MODES:
                    values = np.asarray([calculated[('coalition', m, mode)][metric] for m in range(16)])
                    for background_name, deltas in [
                        ('encoded_background', [values[1 << i] - values[0] for i in leaves]),
                        ('compiled_background', [values[15] - values[15 ^ (1 << i)] for i in leaves])]:
                        effects.append({**base, 'mode': mode, 'metric': metric,
                                        'effect': background_name + '_' + group_name + '_leaves_mean', 'value': float(np.mean(deltas))})
                        effects.append({**base, 'mode': mode, 'metric': metric,
                                        'effect': background_name + '_minus_standalone_' + group_name + '_leaves_mean', 'value': float(np.mean(deltas) - standalone_mean)})
                    conditional_difference = np.mean([values[15] - values[15 ^ (1 << i)] - values[1 << i] + values[0] for i in leaves])
                    effects.append({**base, 'mode': mode, 'metric': metric,
                                    'effect': 'compiled_minus_encoded_background_' + group_name + '_leaves_mean', 'value': float(conditional_difference)})
        print('AUDITED INTERACTIONS ' + key, flush=True)
    require(len(records) == expected_n * 40 == done['prediction_cells'], 'Total primitive count differs')
    outdir = run / 'independent_analysis'; outdir.mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(outdir / 'metrics.csv', index=False)
    effects_frame = pd.DataFrame(effects); geometry_frame = pd.DataFrame(geometry)
    effects_frame.to_csv(outdir / 'effects.csv', index=False); geometry_frame.to_csv(outdir / 'prediction_geometry.csv', index=False)
    summaries, geometry_summary = [], []
    if not protocol['smoke']:
        for key, group in effects_frame.groupby(['order', 'mode', 'metric', 'effect'], sort=True):
            order, mode, metric, effect = key
            require(len(group) == 24 and set(group.seed) == {41, 42, 43}, 'Effect seed grid differs')
            unit = group.groupby('dataset').value.mean().sort_index(); require(len(unit) == 8, 'Effect task unit differs')
            scale = 100 if metric in ('auc', 'margin_auc') else 1
            summaries.append({'order': order, 'mode': mode, 'metric': metric, 'effect': effect,
                              'scale': 'percentage_points' if scale == 100 else 'native',
                              'dataset_differences': (unit * scale).to_dict(), **paired_summary(unit.to_numpy() * scale)})
        for (order, mode), group in geometry_frame.groupby(['order', 'mode'], sort=True):
            for metric in [c for c in geometry_frame.columns if c not in ('condition_key', 'dataset', 'seed', 'order', 'mode')]:
                unit = group.groupby('dataset')[metric].mean().sort_index()
                geometry_summary.append({'order': order, 'mode': mode, 'metric': metric, 'kind': 'absolute_magnitude', **paired_summary(unit.to_numpy())})
    summary = {'scope': 'Exploratory dataset units after seed means; all intervals unadjusted. Interaction metrics do not identify an attention mechanism.',
               'contrasts': summaries, 'prediction_geometry': geometry_summary}
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    certificate = {'passed': True, 'smoke': protocol['smoke'], 'conditions': expected_n, 'prediction_cells': len(records),
                   'metric_scalars_checked': checked_metrics, 'derived_scalars_checked': checked_derived, 'maximum_numeric_error': max_error,
                   'protocol_sha256': sha(run / 'protocol.json'), 'completion_sha256': sha(run / 'completion.json'),
                   'auditor_sha256': sha(Path(__file__)), 'metric_auditor_sha256': sha(HERE / 'audit_mechanism.py'),
                   'analysis_sha256': {p.name: sha(p) for p in outdir.iterdir() if p.is_file()},
                   'independence': 'Rank-sum AUC and explicit NLL from saved arrays; subset-sum inclusion-exclusion and 24-permutation Shapley, no evaluator imports.'}
    (run / 'independent_cpu_audit.json').write_text(json.dumps(certificate, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in certificate.items() if k != 'analysis_sha256'}), flush=True)


if __name__ == '__main__':
    main()
