#!/usr/bin/env python3
"""Summarize the locked paired experiment with datasets as statistical units."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OBJECTIVES = ('encoded_selected', 'compiled_kl')
STATES = ('arrival_0', 'arrival_1', 'arrival_2', 'arrival_3', 'delete_batch0')
MODES = ('root128', 'root256', 'root512', 'full_union')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def contrast(series):
    series = series.sort_index()
    values = series.to_numpy(dtype=float) * 100
    n = len(values)
    if n == 4:
        indices = np.asarray(list(itertools.product(range(n), repeat=n)))
        rule = 'exact enumeration of all 4^4 equally weighted dataset bootstrap samples'
    elif n == 8:
        indices = np.random.default_rng(2027).integers(0, n, size=(10000, n))
        rule = '10000 paired dataset bootstrap samples, default_rng(2027)'
    else:
        raise ValueError(f'Unexpected independent dataset count: {n}')
    interval = np.quantile(values[indices].mean(axis=1), [.025, .975])
    return {'mean_pp': float(values.mean()), 'ci_low_pp': float(interval[0]),
            'ci_high_pp': float(interval[1]), 'n_datasets': n,
            'wins': int((values > 0).sum()), 'ties': int((values == 0).sum()),
            'losses': int((values < 0).sum()), 'interval_rule': rule,
            'dataset_differences_pp': {str(name): float(v) for name, v in zip(series.index, values)}}


def load_quality(run):
    protocol = json.loads((run / 'protocol.json').read_text())
    completion = json.loads((run / 'completion.json').read_text())
    assert not protocol['smoke'], 'Smoke results cannot be scientific summary inputs'
    assert completion['complete'] and completion['quality_rows'] == 2880
    assert completion['results_sha256'] == sha(run / 'results.csv')
    frame = pd.read_csv(run / 'results.csv', float_precision='round_trip')
    assert len(frame) == 2880 and frame['protocol_id'].nunique() == 1
    assert frame['protocol_id'].iloc[0] == protocol['protocol_id']
    frame['mode'] = [f'root{int(k)}' if rep == 'root' else 'full_union'
                     for rep, k in zip(frame['representation'], frame['k'])]
    keys = ['cohort', 'dataset', 'seed', 'order', 'state_key', 'objective', 'mode']
    assert not frame.duplicated(keys).any()
    assert np.isfinite(frame[['auc', 'accuracy', 'log_loss']].to_numpy()).all()
    assert set(frame['state_key']) == set(STATES) and set(frame['mode']) == set(MODES)
    for cohort, group in frame.groupby('cohort'):
        assert group['dataset'].nunique() == (8 if cohort == 'original' else 4)
        assert set(group['seed']) == {41, 42, 43}
    return protocol, frame


def quality_summary(protocol, frame, out):
    keys = ['cohort', 'dataset', 'order', 'state_key', 'objective', 'mode']
    unit = frame.groupby(keys, as_index=False)[['auc', 'accuracy', 'log_loss']].mean()
    assert (frame.groupby(keys).size() == 3).all()
    unit.to_csv(out / 'dataset_means.csv', index=False)
    aggregate = unit.groupby(['cohort', 'order', 'state_key', 'objective', 'mode'], as_index=False)[['auc', 'accuracy', 'log_loss']].mean()
    aggregate.to_csv(out / 'quality_means.csv', index=False)
    effects = []
    for (cohort, order, state), group in unit.groupby(['cohort', 'order', 'state_key'], sort=True):
        for mode in MODES:
            paired = group[group['mode'] == mode].pivot(index='dataset', columns='objective', values='auc')
            assert paired.notna().all().all()
            effects.append({'cohort': cohort, 'order': order, 'state_key': state,
                            'comparison': 'compiled_minus_encoded', 'mode': mode,
                            'primary': state in ('arrival_3', 'delete_batch0') and mode in ('root512', 'full_union'),
                            **contrast(paired['compiled_kl'] - paired['encoded_selected'])})
        for objective in OBJECTIVES:
            paired = group[(group['objective'] == objective) & group['mode'].isin(['root512', 'full_union'])].pivot(index='dataset', columns='mode', values='auc')
            effects.append({'cohort': cohort, 'order': order, 'state_key': state,
                            'comparison': 'union_minus_root', 'objective': objective,
                            'primary': state in ('arrival_3', 'delete_batch0'),
                            **contrast(paired['full_union'] - paired['root512'])})
    summary = {'protocol_id': protocol['protocol_id'], 'n_conditions': 72, 'n_compiled_leaves': 288,
               'quality_cells': 2880, 'statistical_unit': 'dataset after averaging three seeds',
               'intervals': 'paired, unadjusted 95% percentile intervals; no equivalence claims',
               'means': aggregate.to_dict('records'), 'contrasts': effects,
               'source_results_sha256': sha(out.parent / 'results.csv')}
    write_json(summary, out / 'quality_summary.json')
    return summary


def cost_summary(run, frame, out):
    directory = run / 'serving'
    completion = json.loads((directory / 'completion.json').read_text())
    assert completion['passed'] and completion['completed_conditions'] == 72
    assert completion['probe_checks'] == 2880 and completion['removal_probe_checks'] == 576
    assert completion['serving_calls'] == 5760 and completion['removal_calls'] == 1440
    records = [json.loads(p.read_text()) for p in sorted((directory / 'conditions').glob('*.json'))]
    assert len(records) == 72 and all(r['passed'] for r in records)
    serving = pd.DataFrame([row for record in records for row in record['serving']])
    removal = pd.DataFrame([row for record in records for row in record['removal']])
    keys = ['cohort', 'order', 'state_key', 'objective', 'mode']
    endpoint = frame[frame['state_key'].isin(['arrival_3', 'delete_batch0']) & frame['mode'].isin(['root512', 'full_union'])]
    median_cols = ['total_task_state_bytes', 'serialized_artifact_bytes', 'retained_raw_bytes',
                   'serving_context_rows', 'leaf_construction_seconds', 'assembly_seconds', 'update_seconds']
    states = endpoint.groupby(keys, as_index=False)[median_cols].median()
    rows = []
    for row in states.to_dict('records'):
        subset = serving
        for key in keys:
            subset = subset[subset[key] == row[key]]
        for size in (1, 1000):
            selected = subset[subset['batch_size'] == size]
            assert len(selected) == (24 if row['cohort'] == 'original' else 12)
            row[f'batch{size}_seconds'] = float(selected['median_seconds'].median())
        selected = removal
        for key in ['cohort', 'order', 'objective', 'mode']:
            selected = selected[selected[key] == row[key]]
        row['repeated_removal_seconds'] = float(selected['median_seconds'].median())
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / 'cost_summary.csv', index=False)
    summary = {'rows': rows, 'aggregation': 'median across conditions of within-condition five-call medians; preparation uses single synchronized passes',
               'retained_state_unit': 'decimal bytes, including slots, labels and serialized fitted encoder; excluding shared checkpoint and inference workspace',
               'serving_completion': completion, 'source_timing_sha256': sha(directory / 'timing_raw.csv')}
    write_json(summary, out / 'cost_summary.json')
    return summary


def render_review(quality, cost, path):
    means = {(r['cohort'], r['order'], r['state_key'], r['objective'], r['mode']): r['auc'] for r in quality['means']}
    lines = ['# Paired encoded-selection results', '',
             'All 288 fresh compiled leaves and 2,880 quality cells are complete. Differences use datasets after seed averaging.', '',
             '| Cohort / order | State | Representation | Encoded AUC | Compiled AUC | Compiled − encoded (points, 95% CI) | Wins |',
             '|---|---|---|---:|---:|---|---:|']
    for effect in quality['contrasts']:
        if effect['comparison'] != 'compiled_minus_encoded' or not effect['primary']:
            continue
        prefix = (effect['cohort'], effect['order'], effect['state_key'])
        mode = effect['mode']
        encoded = means[prefix + ('encoded_selected', mode)]
        compiled = means[prefix + ('compiled_kl', mode)]
        lines.append(f"| {effect['cohort']} / {effect['order']} | {effect['state_key']} | {mode} | {encoded:.4f} | {compiled:.4f} | {effect['mean_pp']:+.2f} [{effect['ci_low_pp']:+.2f}, {effect['ci_high_pp']:+.2f}] | {effect['wins']}/{effect['n_datasets']} |")
    if cost is not None:
        lines += ['', '| Cohort / order | State | Objective / mode | MB | Update ms | Removal ms | B1 ms | B1000 ms |',
                  '|---|---|---|---:|---:|---:|---:|---:|']
        for row in cost['rows']:
            lines.append(f"| {row['cohort']} / {row['order']} | {row['state_key']} | {row['objective']} / {row['mode']} | {row['total_task_state_bytes']/1e6:.3f} | {row['update_seconds']*1000:.3f} | {row['repeated_removal_seconds']*1000:.3f} | {row['batch1_seconds']*1000:.3f} | {row['batch1000_seconds']*1000:.3f} |")
        lines += ['', f"Fresh-process checks: {cost['serving_completion']['probe_checks']} probes, maximum log-probability error {cost['serving_completion']['max_probe_error']}; {cost['serving_completion']['removal_probe_checks']} removal probes, maximum error {cost['serving_completion']['max_removal_probe_error']}."]
    else:
        lines += ['', 'Serving/removal pass is not included in this quality-only report.']
    path.write_text('\n'.join(lines) + '\n')



def plot_trajectories(quality, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('original', 'iid', 'Eight tasks: IID'),
              ('original', 'classsorted', 'Eight tasks: class-sorted'),
              ('natural', 'groupediid', 'Four tasks: matched IID'),
              ('natural', 'grouped', 'Four tasks: natural groups')]
    records = []
    with plt.rc_context({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42}):
        fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.6), sharex=True)
        for ax, (cohort, order, title) in zip(axes.flat, panels):
            for mode, label, color in [('root512', '512-slot root', '#2166ac'),
                                       ('full_union', 'Full leaf union', '#b35806')]:
                entries = [next(r for r in quality['contrasts']
                    if r['comparison'] == 'compiled_minus_encoded' and r['cohort'] == cohort
                    and r['order'] == order and r['mode'] == mode and r['state_key'] == state)
                    for state in STATES]
                x = np.arange(5)
                y = [r['mean_pp'] for r in entries]
                lo = [r['ci_low_pp'] for r in entries]
                hi = [r['ci_high_pp'] for r in entries]
                ax.plot(x, y, marker='o', markersize=3, color=color, label=label, linewidth=1.5)
                ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)
                records.extend({'cohort': cohort, 'order': order, 'mode': mode,
                                'state_key': r['state_key'], 'mean_pp': r['mean_pp'],
                                'ci_low_pp': r['ci_low_pp'], 'ci_high_pp': r['ci_high_pp']} for r in entries)
            ax.axhline(0, color='.4', linewidth=.8, linestyle='--')
            ax.set_title(title, fontsize=10)
            ax.set_xticks(np.arange(5), ['1', '2', '3', '4', 'Remove 1'])
            ax.grid(axis='y', alpha=.15)
        axes[0, 0].legend(frameon=False, fontsize=8)
        fig.supylabel('Compiled − encoded (AUC points)', fontsize=9)
        for ax in axes[1, :]:
            ax.set_xlabel('Arrival / removal state')
        fig.tight_layout()
        fig.savefig(out / 'optimization_trajectory.pdf', bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(records).to_csv(out / 'optimization_trajectory_data.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--quality-only', action='store_true')
    args = parser.parse_args()
    run = args.run_dir.resolve(); out = run / 'analysis'; out.mkdir(exist_ok=True)
    protocol, frame = load_quality(run)
    quality = quality_summary(protocol, frame, out)
    plot_trajectories(quality, out)
    cost = None if args.quality_only else cost_summary(run, frame, out)
    render_review(quality, cost, out / 'RESULTS.md')
    print(json.dumps({'quality_cells': quality['quality_cells'],
                      'primary_comparisons': sum(r['primary'] for r in quality['contrasts']),
                      'cost_complete': cost is not None, 'report': str(out / 'RESULTS.md')}))


if __name__ == '__main__':
    main()
