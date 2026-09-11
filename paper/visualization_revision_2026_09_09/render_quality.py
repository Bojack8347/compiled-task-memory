#!/usr/bin/env python3
"""Render modern quality effects from the complete, audited primary ledger.

No fits are performed. Every task is included. Statistics are recomputed from
paired fold/seed cells, then checked against the existing source-bound report.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
LEDGER = ROOT / 'results/review_revision/clean_models_raw.csv'
METADATA = LEDGER.with_suffix('.metadata.json')
REPORT = ROOT / 'results/review_revision/REVISION_EXPERIMENT_RESULTS.json'
AUDIT = ROOT / 'results/review_revision/completion_audit.json'
WIDTH, HEIGHT = 6.4, 2.25
COLORS = {'rows': '#0072B2', 'full': '#D55E00'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def analysis():
    report = json.loads(REPORT.read_text())
    audit = json.loads(AUDIT.read_text())
    original_binding = next(x for x in audit['artifacts'] if x['path'] == str(REPORT.relative_to(ROOT)))
    assert sha(REPORT) == original_binding['sha256'], 'Historical analysis no longer matches completion audit'
    static = report['clean_static']
    assert static['status'] == 'complete'
    source = next(x for x in static['inputs'] if Path(x['path']).name == LEDGER.name)
    assert sha(LEDGER) == source['sha256'], 'Primary ledger changed since original complete analysis'
    frame = pd.read_csv(LEDGER, float_precision='round_trip')
    meta = json.loads(METADATA.read_text())
    assert meta == source['metadata']
    names = sorted(static['datasets'])
    assert len(names) == 35 and len(frame) == 840
    assert frame['test_auc'].between(0, 1).all()
    keys = ['dataset', 'fold', 'seed', 'arm']
    assert not frame.duplicated(keys).any()
    arms = [f'{family}_{suffix}' for family in ['tabdpt', 'tabicl'] for suffix in ['full', 'rows', 'ce', 'ce_kl']]
    actual = set(frame[keys].itertuples(index=False, name=None))
    expected = set(itertools.product(names, [0], [41, 42, 43], arms))
    assert actual == expected
    assert set(frame['protocol']) == {'train_only_matched_pool_v1'}
    wide = frame.pivot(index=['dataset', 'fold', 'seed'], columns='arm', values='test_auc')
    comparisons = []
    for model, reference in itertools.product(['tabdpt', 'tabicl'], ['rows', 'full']):
        delta = (wide[f'{model}_ce_kl'] - wide[f'{model}_{reference}']).groupby(level=['dataset', 'fold']).mean().groupby(level='dataset').mean().sort_index() * 100
        values = delta.to_numpy()
        rng = np.random.default_rng(2027)
        boot = values[rng.integers(0, 35, size=(10000, 35))].mean(axis=1)
        mean, ci = float(values.mean()), np.quantile(boot, [.025, .975])
        previous = next(x for x in static['comparisons'] if x['comparison'] == f'{model}_ce_kl minus {model}_{reference}')
        assert np.allclose([mean, *ci], [previous['mean_delta_points'], *previous['ci95_points']], rtol=0, atol=2e-12)
        assert all(abs(value - previous['per_dataset_delta_points'][name]) < 2e-12 for name, value in delta.items())
        comparisons.append({'model': model, 'reference': reference, 'mean_delta_points': mean,
                            'ci95_points': ci.tolist(), 'n_datasets': 35,
                            'dataset_win_count': int((values > 0).sum()),
                            'per_dataset_delta_points': delta.to_dict()})
    return comparisons


def task_jitter(names):
    """Outcome-independent bounded jitter, identical for a task in all panels."""
    order = sorted(range(len(names)), key=lambda i: hashlib.sha256(names[i].encode()).hexdigest())
    offsets = np.zeros(len(names))
    for rank, i in enumerate(order):
        offsets[i] = -.18 + .36 * rank / (len(names)-1)
    return offsets


def render(comparisons):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.labelsize': 9, 'axes.titlesize': 10,
                         'xtick.labelsize': 9, 'ytick.labelsize': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, HEIGHT), sharex=True, sharey=True)
    fig.subplots_adjust(left=.145, right=.99, bottom=.225, top=.79, wspace=.10)
    xlim = (-21.0, 24.0)
    for ax, (family, name, panel) in zip(axes, [('tabdpt', 'TabDPT', 'a'), ('tabicl', 'TabICLv2', 'b')]):
        ax.axvspan(xlim[0], 0, color='#F3F4F5', zorder=0)
        ax.axvline(0, color='#60666D', linewidth=.8, linestyle=(0, (3, 2)), zorder=1)
        for reference, y in [('rows', 1.0), ('full', 0.0)]:
            result = next(x for x in comparisons if x['model'] == family and x['reference'] == reference)
            values = np.asarray(list(result['per_dataset_delta_points'].values()))
            offset = task_jitter(list(result['per_dataset_delta_points']))
            ax.scatter(values, y + offset, s=12, c=COLORS[reference], edgecolors='white', linewidths=.32, alpha=.83, zorder=3)
            mean = result['mean_delta_points']; lo, hi = result['ci95_points']
            ax.errorbar(mean, y-.35, xerr=[[mean-lo], [hi-mean]], fmt='D', markersize=4,
                        color='#202428', elinewidth=1.45, capsize=2.2, markeredgecolor='white', markeredgewidth=.35, zorder=5)
            ax.text(.985, y-.35, f'mean {mean:+.2f}', transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=9, color='#202428')
        ax.set_title(f'({panel}) {name}', loc='left', fontweight='bold', pad=5)
        ax.set_xlim(*xlim); ax.set_ylim(-.56, 1.42)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_yticks([0, 1], ['vs full\ncontext', 'vs selected\nrows'])
        ax.tick_params(axis='y', length=0, pad=7)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#A6ABB1'); ax.spines['bottom'].set_linewidth(.65)
        ax.tick_params(axis='x', color='#A6ABB1', width=.65, length=3)
    fig.supxlabel('CE+KL memory minus reference (AUC points; positive favors memory)', y=.035, fontsize=9)
    fig.legend(handles=[Line2D([], [], marker='o', linestyle='none', markersize=4, color='#526477', label='35 task means (3 seeds each)'),
                        Line2D([], [], marker='D', markersize=3.8, linewidth=1.2, color='#202428', label='Mean and 95% CI')],
               loc='upper center', bbox_to_anchor=(.54, 1.02), ncol=2, frameon=False, fontsize=9, handlelength=1.3, columnspacing=1.8)
    target = OUT / 'figures'; target.mkdir(exist_ok=True)
    pdf, png = target / 'quality_performance.pdf', target / 'quality_performance.png'
    # Preserve the declared exact physical page size; do not use bbox_inches='tight'.
    fig.savefig(pdf, metadata={'Title': 'Modern compact-context quality: all 35 tasks',
                              'Author': '', 'Subject': 'Original fixed-schedule comparison, K=512, 100 steps',
                              'CreationDate': None, 'ModDate': None})
    fig.savefig(png, dpi=220)
    plt.close(fig)
    return pdf, png


def main():
    comparisons = analysis()
    paths = render(comparisons)
    record = {'status': 'complete', 'purpose': 'Visualize existing primary modern quality results; no new fits or claims',
              'figure_inches': [WIDTH, HEIGHT], 'x_axis_limits_auc_points': [-21, 24], 'vertical_jitter': 'Fixed outcome-independent SHA-256 task ordering, bounded within each comparison; identical across panels',
              'statistical_unit': 'Dataset; paired seeds averaged within official fold 0 before equally weighting 35 datasets',
              'bootstrap': {'resamples': 10000, 'seed': 2027, 'method': 'paired dataset percentile', 'coverage': .95, 'multiplicity': 'unadjusted'},
              'source_checks': {'complete_840_cell_grid': True, 'ledger_matches_historical_report_hash': True,
                                'report_matches_completion_audit_hash': True, 'four_effects_and_140_task_differences_match_report_atol': 2e-12},
              'sources': [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for p in [LEDGER, METADATA, REPORT, AUDIT, Path(__file__)]],
              'comparisons': comparisons,
              'outputs': [{'path': str(p.relative_to(ROOT)), 'sha256': sha(p)} for p in paths]}
    (OUT / 'quality_provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'status': 'complete', 'figure_inches': [WIDTH, HEIGHT], 'comparisons': [{k: v for k, v in c.items() if k != 'per_dataset_delta_points'} for c in comparisons]}, indent=2))


if __name__ == '__main__':
    main()
