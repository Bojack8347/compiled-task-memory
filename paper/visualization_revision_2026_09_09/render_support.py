#!/usr/bin/env python3
"""Render source-bound support figures; no fitting or outcome selection.

All changes are final-minus-own-initializer AUC unless explicitly labeled P1/P2.
Both cohorts remain separate. Task means, not seeds, are bootstrap units.
"""
from __future__ import annotations
import hashlib
import itertools
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
OLD = ROOT / 'results/review_revision/failure_mechanism/coverage_intervention/primary'
NEW = ROOT / 'results/review_revision/mechanism_confirmation/primary'
COLORS = ['#6B7280', '#D55E00', '#0072B2']
INK = '#18212B'
INPUTS = {}
CHECKS = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path):
    INPUTS[str(path.relative_to(ROOT))] = sha(path)
    return path


def load_audited(run):
    audit = json.loads(record(run / 'independent_cpu_audit.json').read_text())
    assert audit['passed'] and not audit['smoke']
    for filename, expected in audit['analysis_sha256'].items():
        path = record(run / 'independent_analysis' / filename)
        assert sha(path) == expected, path
    return json.loads((run / 'independent_analysis/summary.json').read_text())


def close(got, want, label):
    assert np.allclose(got, want, atol=1e-11, rtol=0), (label, got, want)
    CHECKS.append(label)


def bootstrap(values, exhaustive):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if exhaustive:
        indices = np.asarray(list(itertools.product(range(n), repeat=n)))
    else:
        indices = np.random.default_rng(2027).integers(n, size=(10000, n))
    return [float(values.mean()), *np.quantile(values[indices].mean(1), [.025, .975]).tolist()]


def optimization_from_csv(frame, tag, tag_column):
    f = frame[(frame.panel == 'test') & (frame[tag_column] == tag)]
    p = f.pivot(index=['dataset', 'seed'], columns='step', values='margin_auc')
    assert p.index.is_unique and not p[[0, 100]].isna().any().any()
    assert all(p.groupby(level='dataset').size() == 3)
    delta = (p[100] - p[0]) * 100
    return delta.groupby(level='dataset').mean().sort_index().to_dict()


def effect_record(source, means, scale=1):
    out = {k: float(source[k]) * scale for k in ['mean', 'ci_low', 'ci_high']}
    out['task_means_pp'] = means
    out['n_datasets'] = source['n_datasets']
    return out


def checked_support(old, new):
    old_csv = pd.read_csv(OLD / 'independent_analysis/metrics.csv')
    new_csv = pd.read_csv(NEW / 'independent_analysis/fit_metrics.csv')
    cohorts = []
    for is_new, summary, frame, tags in [
        (False, old, old_csv, ['original', 'enrich05_sameinit', 'enrich05_newinit']),
        (True, new, new_csv, ['original_0', 'enrich05_sameinit', 'enrich05_newinit']),
    ]:
        rows = []
        for tag in tags:
            key = tag + '_optimization_gain'
            if is_new:
                key = 'test::' + key + '::margin_auc'
                source = summary['effects'][key]
                source_means = {k: 100 * v for k, v in source['task_means'].items()}
                scale = 100
            else:
                selected = [s for s in summary['contrasts'] if s['comparison'] == key
                            and s['panel'] == 'test' and s['metric'] == 'margin_auc' and s['step'] == 100]
                assert len(selected) == 1
                source = selected[0]
                source_means = source['dataset_differences']
                scale = 1
            means = optimization_from_csv(frame, tag, 'tag' if is_new else 'arm')
            assert set(means) == set(source_means)
            close([means[k] for k in means], [source_means[k] for k in means], key + ': independent seed aggregation')
            close(bootstrap(list(means.values()), is_new),
                  [source[k] * scale for k in ['mean', 'ci_low', 'ci_high']],
                  key + ': independent dataset bootstrap')
            row = effect_record(source, means, scale)
            row.update(arm=tag, source_key=key, metric='float64 log-odds rank AUC')
            rows.append(row)
        cohorts.append(rows)
    return cohorts


def exact_sign(values, expected_positive):
    values = np.asarray(values)
    n = int(np.count_nonzero(values))
    successes = int(np.count_nonzero(values > 0 if expected_positive else values < 0))
    return sum(math.comb(n, k) for k in range(successes, n + 1)) / 2 ** n


def checked_confirmation(new):
    fits = pd.read_csv(NEW / 'independent_analysis/fit_metrics.csv')
    contexts = pd.read_csv(NEW / 'independent_analysis/context_metrics.csv')
    source_effects = pd.read_csv(NEW / 'independent_analysis/effects.csv')
    h1 = fits[(fits.panel == 'test') & (fits.step == 100)].pivot(
        index=['dataset', 'seed'], columns='tag', values='margin_auc')
    h1 = (h1.enrich05_sameinit - h1.original_0) * 100
    h2_records = []
    for (dataset, seed), group in contexts.groupby(['dataset', 'seed']):
        artifact = record(NEW / 'conditions' / f'{dataset}--s{seed}--classsorted' / 'contexts.npz')
        with np.load(artifact, allow_pickle=False) as arr:
            complete = np.flatnonzero(arr['class_complete'])
        assert len(complete) == 1
        j = int(complete[0])
        root = group[(group.kind == 'coalition') & (group['mode'] == 'root512')].set_index('mask')
        single = group[(group.kind == 'standalone') & (group.leaf == j)].set_index('optimized')
        delta = root.loc[1 << j, 'margin_auc'] - root.loc[0, 'margin_auc']
        delta -= single.loc[1, 'margin_auc'] - single.loc[0, 'margin_auc']
        h2_records.append({'dataset': dataset, 'seed': seed, 'value': delta * 100})
    h2 = pd.DataFrame(h2_records).set_index(['dataset', 'seed']).value
    hypotheses = []
    for name, series in [('H1_support', h1), ('H2_context', h2)]:
        source = new['primary_hypotheses'][name]
        means = series.groupby(level='dataset').mean().sort_index().to_dict()
        scope, contrast, metric = source['effect_key'].split('::')
        f = source_effects[(source_effects.scope == scope) & (source_effects.contrast == contrast)
                           & (source_effects.metric == metric)].set_index(['dataset', 'seed'])
        close(series.sort_index().values, 100 * f.value.sort_index().values,
              name + ': independent contrast from fit/context metric cells')
        close(list(means.values()), [source['task_means'][k] * 100 for k in means],
              name + ': independent seed aggregation')
        close(bootstrap(list(means.values()), True),
              [source[k] * 100 for k in ['mean', 'ci_low', 'ci_high']],
              name + ': exact dataset bootstrap')
        p = exact_sign(list(means.values()), name == 'H1_support')
        close(p, source['raw_one_sided_p'], name + ': exact sign test')
        row = effect_record(source, means, 100)
        row.update(hypothesis=name, source_key=source['effect_key'],
                   raw_one_sided_p=p, holm_adjusted_p=source['holm_adjusted_p'],
                   expected_sign_datasets=source['expected_sign_datasets'],
                   passed=source['reject_at_family_alpha_0_05'])
        hypotheses.append(row)
    ps = np.array([r['raw_one_sided_p'] for r in hypotheses])
    order = np.argsort(ps)
    adjusted = np.minimum(1, np.maximum.accumulate(ps[order] * [2, 1]))
    for rank, original in enumerate(order):
        close(adjusted[rank], hypotheses[original]['holm_adjusted_p'],
              hypotheses[original]['hypothesis'] + ': Holm adjustment')
    return hypotheses


def style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.labelsize': 9,
        'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.spines.left': False, 'axes.edgecolor': '#B8BEC5',
        'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK,
        'ytick.color': INK, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })


def save(fig, stem):
    for ext in ['pdf', 'png']:
        fig.savefig(FIG / f'{stem}.{ext}', dpi=300)
    plt.close(fig)


def support_figure(cohorts):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=.300, right=.983, bottom=.23, top=.80, wspace=.15)
    labels = ['Original shard', '5%, shared init.', '5%, class-aware init.']
    for col, (ax, rows, title) in enumerate(zip(axes, cohorts,
            ['Exploratory · 8 tasks', 'Prospective · 6 tasks'])):
        ax.axvline(0, color='#606871', lw=.8, ls=(0, (3, 3)), zorder=1)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#E6E8EB', linewidth=.6)
        for i, row in enumerate(rows):
            y = 2 - i
            mean, lo, hi = row['mean'], row['ci_low'], row['ci_high']
            ax.errorbar(mean, y, xerr=[[mean - lo], [hi - mean]], fmt='o',
                        color=COLORS[i], markersize=5.2, elinewidth=1.6, capsize=3, capthick=1.1,
                        zorder=3)
            ax.text(mean, y + .22, f'{mean:+.2f}', ha='center', va='bottom',
                    fontsize=9, color=COLORS[i], bbox=dict(facecolor='white', edgecolor='none', pad=.2))
        ax.set_title(title, pad=16, weight='bold')
        ax.set_xlim(-7, 21)
        ax.set_xticks([0, 10, 20])
        ax.set_ylim(-.42, 2.62)
        ax.set_yticks([2, 1, 0], labels)
        ax.tick_params(axis='y', length=0, pad=7)
        ax.tick_params(axis='x', length=3)
    fig.text(.64, .05, 'AUC gain over each arm’s own encoded initialization (pp)',
             ha='center', fontsize=9)
    save(fig, 'support_performance')


def task_figure(hypotheses):
    names = ['mushroom', 'mozilla4', 'musk', 'MagicTelescope', 'eeg-eye-state', 'nomao']
    display = ['Mushroom', 'Mozilla4', 'Musk', 'MAGIC telescope', 'EEG eye state', 'Nomao']
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6), sharey=True)
    fig.subplots_adjust(left=.21, right=.98, bottom=.25, top=.80, wspace=.27)
    for col, (ax, row, title, subtitle, color, limits, ticks) in enumerate(zip(
            axes, hypotheses, ['P1: added support', 'P2: effect of encoded peers'],
            ['Predicted effect > 0', 'Predicted effect < 0'],
            ['#D55E00', '#0072B2'], [(-9, 36), (-5.1, 3.8)], [[0, 10, 20, 30], [-4, -2, 0, 2]])):
        ax.axvline(0, color='#606871', lw=.8, ls=(0, (3, 3)), zorder=1)
        ax.grid(axis='x', color='#E6E8EB', linewidth=.6)
        ax.set_axisbelow(True)
        for i, name in enumerate(names):
            y = 6 - i
            value = row['task_means_pp'][name]
            expected = value > 0 if col == 0 else value < 0
            ax.plot([0, value], [y, y], lw=1.2, color=color, alpha=.4)
            ax.scatter([value], [y], s=26, marker='o' if expected else 'X',
                       c=color if expected else INK, zorder=3)
            ax.annotate(f'{value:+.2f}', (value, y), xytext=(5, 0),
                        textcoords='offset points', ha='left', va='center', fontsize=9,
                        bbox=dict(facecolor='white', edgecolor='none', pad=.2))
        m, lo, hi = row['mean'], row['ci_low'], row['ci_high']
        ax.axhline(.5, color='#B8BEC5', lw=.7)
        ax.errorbar(m, 0, xerr=[[m - lo], [hi - m]], fmt='D', color=INK,
                    markersize=5.5, elinewidth=1.5, capsize=3, zorder=4)
        ax.text(m, -.42, f'{m:+.2f} [{lo:+.2f}, {hi:+.2f}]', fontsize=9,
                ha='center', va='top')
        ax.set_title(title, pad=29, weight='bold')
        ax.text(.5, 1.045, subtitle, transform=ax.transAxes, fontsize=9, ha='center')
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.set_yticks([6, 5, 4, 3, 2, 1, 0], display + ['Mean / 95% CI'])
        ax.set_ylim(-1.1, 6.65)
        ax.tick_params(axis='y', length=0, pad=7)
        ax.set_xlabel('AUC effect (pp)', labelpad=4)
    fig.text(.5, .087, 'Both tests: raw p = 0.1094; Holm p = 0.2188. Neither meets α = 0.05.',
             ha='center', fontsize=9)
    fig.text(.5, .025, 'Each point averages three seeds. × marks a task opposite to the predicted direction.',
             ha='center', fontsize=9, color='#4B5563')
    save(fig, 'confirmation_task_effects')


def main():
    FIG.mkdir(exist_ok=True)
    old, new = load_audited(OLD), load_audited(NEW)
    cohorts = checked_support(old, new)
    hypotheses = checked_confirmation(new)
    style()
    support_figure(cohorts)
    task_figure(hypotheses)
    outputs = {str(p.relative_to(ROOT)): sha(p) for stem in
               ['support_performance', 'confirmation_task_effects']
               for p in [FIG / (stem + '.pdf'), FIG / (stem + '.png')]}
    captions = {
        'support_performance':
            'Compilation gain depends on initialization. Final-minus-initial test AUC after 100 '
            'CE+KL steps, relative to each arm’s own encoded initializer. Points average three '
            'seeds within each task, then weight tasks equally; whiskers are unadjusted 95% '
            'dataset-bootstrap intervals (10,000 draws for eight exploratory tasks; all 6^6 '
            'resamples for six prospective tasks). Cohorts use different task/split protocols '
            'and are not pooled. The 5% enrichment swaps training records from later shards '
            'and is an offline diagnostic. The class-aware arm starts from a stronger '
            'encoded baseline. Its prospective interval includes zero. These optimization '
            'gains are secondary outcomes, distinct from the prespecified P1 contrast.',
        'confirmation_task_effects':
            'Every prospective task and both prespecified effects. P1 is final AUC with 5% '
            'support and shared initialization minus the original first leaf’s final AUC. '
            'P2 is the complete leaf’s marginal gain in a 512-slot root with encoded peers '
            'minus its standalone optimization gain. Panels use separate x-axis ranges, '
            'both in AUC percentage points. Each task averages three seeds; diamonds and '
            'whiskers summarize equally weighted task means and unadjusted exact 95% '
            'dataset-bootstrap intervals. Five of six tasks have the predicted direction '
            'for each hypothesis; one-sided exact sign p=0.109375 and Holm-adjusted '
            'p=0.21875 for both. Neither prespecified criterion is met. Crosses mark '
            'opposite-direction tasks; they remain in every summary.'
    }
    provenance = {
        'purpose': 'Presentation of audited completed experiments; no additional fits or selections',
        'script_sha256': sha(Path(__file__)), 'inputs_sha256': INPUTS,
        'outputs_sha256': outputs, 'numeric_checks_passed': CHECKS,
        'metric': 'float64 log-odds rank AUC; displayed in percentage points',
        'statistical_unit': 'dataset after averaging three paired optimizer seeds',
        'support_performance': {'dimensions_inches': [6.4, 2.25], 'minimum_font_pt': 9,
                                'exploratory_8': cohorts[0], 'prospective_6': cohorts[1]},
        'confirmation_task_effects': {'dimensions_inches': [6.4, 3.6], 'minimum_font_pt': 9,
                                      'hypotheses': hypotheses},
        'captions': captions,
        'limitations': ['Support enrichment uses offline future-shard donors.',
                        'The two cohorts differ in tasks and split protocol and are not pooled.',
                        'The 1% arm was only run in the exploratory cohort; it is omitted here '
                        'to keep identical rows across cohorts and remains in existing tables.',
                        'Displayed intervals are unadjusted descriptive intervals, not the '
                        'prespecified sign-test acceptance criterion.']}
    (OUT / 'support_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps({'figures': list(outputs), 'checks_passed': len(CHECKS),
                      'dimensions': {'support': [6.4, 2.25], 'tasks': [6.4, 3.6]}}, indent=2))


if __name__ == '__main__':
    main()
