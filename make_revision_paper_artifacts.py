#!/usr/bin/env python3
"""Produce a paper-ready appendix and figures only from complete revision runs.

The main manuscript is deliberately not rewritten by this generator. Its old
tables describe a different protocol; this companion makes the new evidence
reviewable without silently relabeling historical measurements.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_review_revision import DATASETS35, STATIC_MODEL_ARMS, TREE_ARMS, MATCHED_ARMS, audit_grid

ROOT = Path(__file__).resolve().parent
LABELS = {
    'tabdpt_full':'TabDPT full context', 'tabdpt_rows':'TabDPT selected rows',
    'tabdpt_ce':'TabDPT CE memory', 'tabdpt_ce_kl':'TabDPT CE+KL memory',
    'tabicl_full':'TabICLv2 full context', 'tabicl_rows':'TabICLv2 selected rows',
    'tabicl_ce':'TabICLv2 CE memory', 'tabicl_ce_kl':'TabICLv2 CE+KL memory',
    'xgb_default':'XGBoost default', 'xgb_tuned':'XGBoost tuned',
    'catboost_default':'CatBoost default', 'catboost_tuned':'CatBoost tuned',
    'full_context_cached':'Full context', 'selected_rows':'Selected rows',
    'feature_ce':'Feature context, CE', 'feature_ce_kl':'Feature context, CE+KL',
    'embedding_ce':'Embedding context, CE', 'embedding_ce_kl':'Embedding context, CE+KL',
    'tunetables_released_recipe_nc_common_preprocessing':'TuneTables released recipe (NC)',
    'compiled_tree':'Merged compiled memory', 'retained_data_recompile':'Retained-data recompile',
    'cached_full_context':'Cached full context',
}


def label(arm):
    return LABELS.get(arm.replace(' K=512',''), arm).replace('_',r'\_')


def table(caption, reference, headings, rows, columns):
    return '\n'.join([r'\begin{table}[ht]',r'\centering\small',
                      '\\caption{'+caption+'}', '\\label{'+reference+'}',
                      '\\begin{tabular}{@{}'+columns+'@{}}',r'\toprule',
                      ' & '.join(headings)+r' \\',r'\midrule',
                      *[' & '.join(map(str,row))+r' \\' for row in rows],
                      r'\bottomrule',r'\end{tabular}',r'\end{table}'])


def comparison(section, name):
    matches = [x for x in section['comparisons'] if x['comparison'] == name]
    if len(matches) != 1 or matches[0].get('status') != 'complete':
        raise ValueError(f'Expected one complete paired comparison: {name}')
    result = matches[0]
    if result.get('n_datasets') != 35 or not np.isfinite(
            [result['mean_delta_points'], *result['ci95_points']]).all():
        raise ValueError(f'Invalid paired cohort or interval: {name}')
    if result['ci95_points'][0] > result['ci95_points'][1]:
        raise ValueError(f'Reversed interval: {name}')
    return result


def deployment_comparison_rows(summary):
    """Validate and format the twelve planned K=512 deployment contrasts."""
    if not summary.get('scientific_comparisons_ready'):
        raise ValueError('Deployment paired comparisons are not ready')
    datasets = summary.get('datasets', [])
    if len(datasets) != 8 or len(set(datasets)) != 8:
        raise ValueError('Deployment paired table requires eight distinct datasets')
    expected = list(itertools.product(
        ['iid', 'classsorted'], ['arrival', 'delete_batch0'],
        ['selected_rows', 'retained_data_recompile', 'cached_full_context']))
    selected = [c for c in summary.get('paired_comparisons', []) if c.get('k') == 512]
    keys = [(c.get('order'), c.get('event'), c.get('comparator')) for c in selected]
    if len(keys) != len(expected) or set(keys) != set(expected):
        raise ValueError('Expected twelve unique K=512 deployment paired comparisons')
    indexed = dict(zip(keys, selected))
    rows = []
    for order, event, comparator in expected:
        result = indexed[(order, event, comparator)]
        interval = result.get('dataset_cluster_ci95_points', [])
        mean = result.get('paired_mean_auc_points', np.nan)
        deltas = result.get('per_dataset_delta_auc_points', {})
        if (result.get('n_datasets') != 8 or len(interval) != 2
                or set(deltas) != set(datasets)
                or not np.isfinite([mean, *interval, *deltas.values()]).all()
                or interval[0] > interval[1]):
            raise ValueError(f'Invalid deployment paired cohort or interval: {order}/{event}/{comparator}')
        rows.append([
            'IID' if order == 'iid' else 'Class-sorted',
            'Fourth arrival' if event == 'arrival' else 'Delete shard 1',
            label(comparator), f'${mean:+.2f}$',
            ('$[' + ','.join(f'{v:+.5f}' if 0 < abs(v) < .005 else f'{v:+.2f}' for v in interval) + ']$')])
    return rows


def ci_text(c):
    return f"${c['mean_delta_points']:+.2f}$ points (95\\% CI $[{c['ci95_points'][0]:+.2f},{c['ci95_points'][1]:+.2f}]$)"


def tex_scientific(value):
    if value == 0:
        return '0'
    mantissa, exponent = f'{value:.2e}'.split('e')
    return rf'{float(mantissa):g}\times10^{{{int(exponent)}}}'


def verify_snapshot(source):
    """Read precisely the CSV bytes summarized by the selected report."""
    path = Path(source['path'])
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != source.get('sha256'):
        raise ValueError(f'Report snapshot is stale; rerun analysis before export: {path}')
    return pd.read_csv(io.BytesIO(data))


def validate_report(report):
    """Reject a complete but different cohort, stale ledger, or duplicate audit.

    This appendix deliberately describes one specified 35-task/48-condition
    primary protocol. A new protocol requires updating the appendix design.
    """
    for key in ['clean_static', 'matched_context', 'deployment']:
        if report.get(key, {}).get('status') != 'complete':
            raise ValueError(f'Refusing paper artifacts: {key} is incomplete')
    modern, matched, deployment = (report[k] for k in ['clean_static', 'matched_context', 'deployment'])
    for section, expected in [(modern, 980), (matched, 735)]:
        if not section.get('complete') or section.get('expected_cells') != expected or section.get('observed_cells') != expected:
            raise ValueError(f'Expected a complete {expected}-cell primary grid')
        if not all(a.get('complete') and np.isfinite(a.get('mean_test_auc', np.nan)) for a in section['arms']):
            raise ValueError('Incomplete or nonfinite arm summary')
    if set(modern['datasets']) != set(DATASETS35) or set(matched['protocol']['datasets']) != set(DATASETS35):
        raise ValueError('Appendix requires the exact 35-task primary cohort')
    modern_protocol = modern['protocol']
    matched_protocol = matched['protocol']
    for protocol in [modern_protocol, matched_protocol]:
        if sorted(protocol.get('seeds', [])) != [41, 42, 43] or protocol.get('steps') != 100 or protocol.get('test_cap') != 2000:
            raise ValueError('Appendix requires three seeds, 100 steps and a 2,000-row test cap')
    if modern_protocol.get('folds') != [0] or modern_protocol.get('k') != 512:
        raise ValueError('Modern appendix protocol must be fold 0, K=512')
    if (matched_protocol.get('fold') != 0 or matched_protocol.get('sizes') != [512]
            or matched_protocol.get('max_train') != 16000
            or not matched_protocol.get('include_released')):
        raise ValueError('Matched appendix protocol must be fold 0, K=512, 16k cap, all seven arms')
    if len(modern['inputs']) != 2 or len(modern['arms']) != 12 or {a['arm'] for a in modern['arms']} != set(STATIC_MODEL_ARMS + TREE_ARMS):
        raise ValueError('Expected two clean logs and exactly twelve primary arms')
    expected_matched_arms = {f'{arm} K=512' for arm in MATCHED_ARMS} | {'full_context_cached'}
    if len(matched['arms']) != 7 or {a['arm'] for a in matched['arms']} != expected_matched_arms:
        raise ValueError('Expected exactly seven matched-checkpoint primary arms')
    train_sizes = None
    for source in modern['inputs']:
        raw = verify_snapshot(source)
        if not (raw.groupby('dataset').n_train.nunique() == 1).all():
            raise ValueError('Inconsistent training-pool sizes within clean datasets')
        sizes = raw.groupby('dataset').n_train.first().sort_index()
        if train_sizes is not None and not train_sizes.equals(sizes):
            raise ValueError('Tree and modern-model training-pool sizes differ')
        train_sizes = sizes
        families = source['metadata'].get('families')
        if families == ['trees']:
            arms, seeds = TREE_ARMS, [42]
        elif set(families or []) == {'tabdpt', 'tabicl'}:
            arms, seeds = STATIC_MODEL_ARMS, [41, 42, 43]
        else:
            raise ValueError('Unexpected clean-log families')
        raw_audit = audit_grid(raw, ['dataset', 'fold', 'seed', 'arm'],
                               itertools.product(DATASETS35, [0], seeds, arms))
        if not raw_audit['complete']:
            raise ValueError('Clean source grid differs from its complete summary')
        if json.loads(Path(source['path']).with_suffix('.metadata.json').read_text()) != source['metadata']:
            raise ValueError('Clean metadata changed after the analysis snapshot')
    matched_raw = verify_snapshot(matched['input'])
    matched_raw['_budget'] = np.where(matched_raw.arm == 'full_context_cached', -1, matched_raw.budget)
    expected_matched_cells = {(dataset, 0, seed, arm, budget)
        for dataset, seed in itertools.product(DATASETS35, [41, 42, 43])
        for arm, budget in [(a, 512) for a in MATCHED_ARMS] + [('full_context_cached', -1)]}
    if not audit_grid(matched_raw, ['dataset', 'fold', 'seed', 'arm', '_budget'], expected_matched_cells)['complete']:
        raise ValueError('Matched source grid differs from its complete summary')
    if json.loads((Path(matched['input']['path']).parent/'protocol.json').read_text()) != matched_protocol:
        raise ValueError('Matched metadata changed after the analysis snapshot')
    diagnostics = matched.get('released_diagnostics', {})
    if (not diagnostics.get('complete') or diagnostics.get('expected_cells') != 105
            or not diagnostics.get('all_cells_have_nonzero_gradient_steps')
            or not diagnostics.get('all_backbone_weights_unchanged')):
        raise ValueError('Released optimizer and backbone/parity diagnostics must finish before export')

    metadata = deployment['metadata']
    directory = Path(deployment['path'])
    if json.loads((directory/'deployment_metadata.json').read_text()) != metadata:
        raise ValueError('Deployment metadata changed after the analysis snapshot')
    config = metadata['arguments']
    expected_config = {'shards': 4, 'levels': [128, 256, 512], 'calibration_rows': 512,
                       'steps': 100, 'test_cap': 2000, 'max_datasets': 8, 'min_train': 4000}
    if any(config.get(k) != v for k, v in expected_config.items()) or config.get('smoke'):
        raise ValueError('Deployment protocol differs from the specified combined workload')
    eligible = sorted(train_sizes[train_sizes >= 4000].index)[:8]
    if config.get('datasets') is not None or metadata['datasets'] != eligible or len(eligible) != 8:
        raise ValueError('Appendix requires the eight alphabetically first eligible primary tasks')
    if sorted(config.get('seeds', [])) != [41, 42, 43] or set(config.get('orders', [])) != {'iid', 'classsorted'}:
        raise ValueError('Deployment seeds or arrival orders differ from the primary protocol')
    summary = deployment['summary']
    if not summary.get('scientific_comparisons_ready') or not summary.get('all_surviving_leaf_reconstructions_equal'):
        raise ValueError('Deployment completion or surviving-leaf reconstruction audit failed')
    deployment_comparison_rows(summary)
    conditions = set(itertools.product(metadata['datasets'], config['seeds'], config['orders']))
    expected_cells = set()
    for name, seed, order in conditions:
        for step in range(config['shards'] + 1):
            event = 'arrival' if step < config['shards'] else 'delete_batch0'
            for arm, k in [(a, k) for a in ['compiled_tree', 'selected_rows', 'retained_data_recompile']
                           for k in config['levels']] + [('cached_full_context', 0)]:
                expected_cells.add((name, seed, order, event, step, arm, k))
    frame = verify_snapshot(deployment['input'])
    audit = audit_grid(frame, ['dataset', 'seed', 'order', 'event', 'step', 'arm', 'k'], expected_cells, metric='auc')
    if not audit['complete'] or len(expected_cells) != 2400:
        raise ValueError('Deployment raw ledger is not the complete, unique 2,400-cell grid')
    for metric in ['batch1000_seconds', 'update_seconds', 'retained_tensor_and_preprocessing_bytes', 'retained_raw_bytes']:
        if not np.isfinite(frame[metric]).all() or (frame[metric] < 0).any():
            raise ValueError(f'Invalid deployment ledger metric: {metric}')
    if (frame.update_seconds <= 0).any():
        raise ValueError('Positive measured update times are required for the logarithmic trajectory plot')
    final_delete = frame[(frame.event == 'delete_batch0') & (frame.arm == 'compiled_tree') & (frame.k == 512)]
    if not np.isfinite(final_delete.delete_to_ready_seconds).all() or (final_delete.delete_to_ready_seconds < 0).any():
        raise ValueError('Invalid deletion-to-ready measurement')
    verification = directory/'fresh_process_verification.jsonl'
    checks = [json.loads(line) for line in verification.read_text().splitlines() if line.strip()]
    expected_artifacts = {f'{name}-{order}-{seed}.pkl' for name, seed, order in conditions}
    observed_artifacts = [Path(c['artifact']).name for c in checks]
    if (set(observed_artifacts) != expected_artifacts or len(observed_artifacts) != len(expected_artifacts)
            or not all(c.get('passed') is True for c in checks)
            or not np.isfinite([c['max_logprob_error'] for c in checks]).all()):
        raise ValueError('Expected one passing fresh-process check for each of 48 distinct condition artifacts')
    fresh_summary = summary.get('fresh_process_audit', {})
    if not fresh_summary.get('complete') or not fresh_summary.get('condition_identities_match') or not fresh_summary.get('all_passed'):
        raise ValueError('Regenerate the report after all fresh-process artifact checks complete')
    return frame, checks


def trajectory_statistics(frame):
    """One K=512/full-context trajectory; quality weights datasets equally."""
    selected = frame[((frame.arm != 'cached_full_context') & (frame.k == 512))
                     | ((frame.arm == 'cached_full_context') & (frame.k == 0))].copy()
    selected['retained_mb'] = (selected.retained_tensor_and_preprocessing_bytes
                               + selected.retained_raw_bytes) / 1e6
    selected['update_ms'] = selected.update_seconds * 1000
    keys = ['order', 'arm', 'step']
    stats = selected.groupby(keys).agg(retained_mb=('retained_mb', 'median'),
                                       update_ms=('update_ms', 'median'))
    stats['auc'] = selected.groupby(keys + ['dataset']).auc.mean().groupby(keys).mean()
    return stats.reset_index()


def plot_deployment_trajectory(frame, figure_directory, colors):
    """Three metrics over four arrivals and the deletion, with a shared legend."""
    stats = trajectory_statistics(frame)
    fig, axes = plt.subplots(3, 2, figsize=(7.2, 7.2), sharex='col', sharey='row')
    markers = {'compiled_tree': 'o', 'selected_rows': 's',
               'retained_data_recompile': '^', 'cached_full_context': 'D'}
    for column, order in enumerate(['iid', 'classsorted']):
        for arm, color in colors.items():
            data = stats[(stats.order == order) & (stats.arm == arm)].set_index('step').reindex(range(5))
            if not np.isfinite(data[['auc', 'retained_mb', 'update_ms']].to_numpy()).all():
                raise ValueError(f'Incomplete or nonfinite trajectory: {order}/{arm}')
            if (data.update_ms <= 0).any():
                raise ValueError(f'Logarithmic update plot requires positive measurements: {order}/{arm}')
            for row, metric in enumerate(['auc', 'retained_mb', 'update_ms']):
                axes[row, column].plot(range(5), data[metric], marker=markers[arm],
                                       color=color, linewidth=1.5, markersize=4,
                                       label=label(arm))
        axes[0, column].set_title('IID arrivals' if order == 'iid' else 'Class-sorted arrivals')
        axes[1, column].set_yscale('log')
        axes[2, column].set_yscale('log')
        for row in range(3):
            axes[row, column].set_xlim(-.15, 4.15)
            axes[row, column].axvline(3.5, color='.75', linestyle=':', linewidth=.8)
            axes[row, column].grid(axis='y', color='.92', linewidth=.6)
        axes[2, column].set_xticks(range(5), ['Arrival\n1', 'Arrival\n2', 'Arrival\n3', 'Arrival\n4', 'Delete\nshard 1'])
    for row, title in enumerate(['Mean test AUC', 'Retained state (MB, log)', 'Update to ready (ms, log)']):
        axes[row, 0].set_ylabel(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .995),
               ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.105, right=.985, top=.89, bottom=.08, hspace=.14, wspace=.12)
    fig.savefig(figure_directory/'revision_deployment_trajectory.pdf')
    fig.savefig(figure_directory/'revision_deployment_trajectory.png', dpi=170)
    plt.close(fig)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report',type=Path,default=ROOT/'results/review_revision/REVISION_EXPERIMENT_RESULTS.json')
    args=p.parse_args()
    report=json.loads(args.report.read_text())
    try:
        df, checks = validate_report(report)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
    modern=report['clean_static'];matched=report['matched_context']
    deployment=report['deployment']
    final=df[(df.event=='arrival') & (df.step==3)]
    deleted=df[df.event=='delete_batch0']
    figdir=ROOT/'paper/figures';figdir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'ps.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(9,3.25),constrained_layout=True)
    for ax,section,names,title in [
        (axes[0],modern,['tabdpt_ce_kl minus tabdpt_ce','tabicl_ce_kl minus tabicl_ce'],
         'Modern backbones (35 datasets)'),
        (axes[1],matched,['embedding_ce_kl minus embedding_ce, K=512',
                          'feature_ce_kl minus feature_ce, K=512'],
         'Same TabPFN v1 checkpoint (35 datasets)')]:
        labels=['TabDPT','TabICLv2'] if section is modern else ['Embedding','Feature']
        for i,name in enumerate(names):
            c=comparison(section,name);mean=c['mean_delta_points'];lo,hi=c['ci95_points']
            # A percentile-bootstrap interval need not contain the estimate.
            ax.hlines(i, lo, hi, color='#245b8e')
            ax.vlines([lo, hi], i-.05, i+.05, color='#245b8e')
            ax.plot(mean, i, 'o', color='#245b8e')
        ax.axvline(0,color='.5',lw=1,ls='--');ax.set_yticks(range(2),labels)
        ax.set_ylim(-.5,1.5);ax.set_xlabel('CE+KL minus CE (AUC percentage points)');ax.set_title(title)
    fig.savefig(figdir/'revision_objective.pdf');fig.savefig(figdir/'revision_objective.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
    colors={'compiled_tree':'#245b8e','selected_rows':'#999999',
            'retained_data_recompile':'#d6852e','cached_full_context':'#428c59'}
    for ax,order in zip(axes,['iid','classsorted']):
        for arm,color in colors.items():
            d=final[(final.order==order)&(final.arm==arm)]
            stats=d.groupby('k').agg(seconds=('batch1000_seconds','median'))
            stats['auc']=d.groupby(['dataset','k']).auc.mean().groupby('k').mean()
            ax.plot(stats.seconds*1000,stats.auc,'o-',label=label(arm),color=color)
            if arm=='compiled_tree':
                for k,row in stats.iterrows():
                    ax.annotate(str(k),(row.seconds*1000,row.auc),xytext=(4,4),textcoords='offset points',fontsize=8)
        ax.set_xscale('log');ax.set_xlabel('Raw-query serving (ms / 1,000 queries)')
        ax.set_ylabel('Mean test AUC');ax.set_title('IID arrivals' if order=='iid' else 'Class-sorted arrivals')
    axes[1].legend(fontsize=7,loc='best')
    fig.savefig(figdir/'revision_deployment.pdf');fig.savefig(figdir/'revision_deployment.png',dpi=170);plt.close(fig)
    plot_deployment_trajectory(df, figdir, colors)

    text=[r'\section{Confirmatory revision experiments}',r'\label{app:revision}',
          r'\textbf{Protocol boundary.} These experiments use corrected training-only preprocessing and are reported separately from the historical exploratory results. They use official TabArena fold~0; repeated seeds are averaged within each dataset before 10,000 paired bootstrap resamples of datasets. Intervals are unadjusted for multiple comparisons and are not equivalence tests.',
          r'\textbf{Clean modern-backbone comparison.} All 35 classification tasks use the same complete outer training pool for every arm (16,000-row training and 2,000-row test caps). Categorical vocabularies, numerical medians and PCA are fitted on training rows only. CE and CE+KL memories use $K=512$, 100 steps, identical initialization and minibatches, and seeds 41--43. Teacher cross-fitting is at the ICL stage. Tree tuning fits preprocessing on inner-training rows and applies it to validation. Each tuned tree baseline uses ten trials; XGBoost uses 300 trees and CatBoost 1,000 iterations.',
          table('Clean classification confirmation: mean test AUC over 35 datasets, fold~0. Model arms average three seeds; trees use seed~42. All arms receive the same outer training pool.',
                'tab:revision-clean',['Arm','Mean AUC'],
                [[label(a['arm']),f"{a['mean_test_auc']:.4f}"] for a in modern['arms']],'lc')]
    for family,name in [('tabdpt','TabDPT'),('tabicl','TabICLv2')]:
        text.append(f"On {name}, adding the teacher term at fixed $K$ changes mean AUC by "+
                    ci_text(comparison(modern,f'{family}_ce_kl minus {family}_ce'))+'. '+
                    'Its gap to the same-backbone full context is '+
                    ci_text(comparison(modern,f'{family}_ce_kl minus {family}_full'))+'.')
    text += [r'\textbf{Matched prior comparison.} We use the original TuneTables TabPFN~v1 checkpoint. All seven arms share the same stratified 85\% learning pool and 15\% validation partition, with preprocessing fitted only on the learning pool. Teacher folds additionally refit preprocessing on the opposite fold. The four controlled arms cross feature/embedding parameterization with CE/CE+KL at identical $K=512$, initialization, minibatches, 100 Adam steps, and learning rate 0.03. The controlled four-arm factorial is the primary method comparison. A separate arm preserves the released optimizer/stopping recipe with explicit shared-preprocessing and split adapters and prompt-only (NC) serving. All outputs use the same validated serving implementation and temperature 0.8. The released row uses its own optimization schedule; its score alone does not isolate the effect of the compilation objective or estimate the best performance attainable through the full TuneTables search. Quality runs may overlap; their runtime logs do not establish an uncontended speed comparison.',
             table('Same-checkpoint context optimization: 735 results on 35 datasets and three seeds. NC denotes prompt-only inference. The released recipe is distinguished from the controlled fixed-step factorial.',
                   'tab:revision-matched',['Arm','Mean AUC'],
                   [[label(a['arm']),f"{a['mean_test_auc']:.4f}"] for a in matched['arms']],'lc')]
    for space in ['embedding','feature']:
        text.append(f"For {space}-space contexts, the teacher-term effect is "+
                    ci_text(comparison(matched,f'{space}_ce_kl minus {space}_ce, K=512'))+'.')
    text.append('The difference in teacher-term gains between embedding and feature contexts is '+
                ci_text(comparison(matched, 'KL gain interaction: embedding minus feature, K=512'))+'.')
    diagnostics = matched['released_diagnostics']
    text.append(f"All 105 released-recipe cells record nonzero-gradient optimization and unchanged backbone weights; "
                f"their {diagnostics['total_training_batches']} training batches contain "
                f"{diagnostics['total_empty_query_batches']} empty-query batches. "
                f"The maximum native/shared probability difference is "
                f"${tex_scientific(diagnostics['max_native_common_probability_difference'])}$.")
    text += [r'\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{figures/revision_objective.pdf}\caption{Paired teacher-term effects at fixed context budget. Error bars are 95\% dataset-bootstrap intervals. The two panels use distinct, explicitly matched protocols.}\end{figure}',
             r'\textbf{Combined deployment workload.} The first eight alphabetically eligible real tasks with at least 4,000 training rows are fixed before evaluation. A stratified 512-row calibration partition fits all feature and normalization state; it is excluded from learning leaves and is nondeletable. On TabDPT, four disjoint shards, compiled independently, arrive in IID or class-sorted order, with seeds 41--43. Each leaf uses the same 100-step CE+KL nested compiler with prefixes 128/256/512; one ordered merged root serves its prefixes. We evaluate after every arrival and removal of the first shard (48 conditions, 2,400 rows). Comparators use identical calibration and include selected rows, cached full context, and retained-data recompilation with the same nested teacher-guided recipe. All reported serving times begin with raw query values. Batch-1 and batch-1,000 times are warm medians of three synchronized calls after an explicit warmup, with the shared backbone already loaded. Fixed calibration fitting is accounted separately from update-to-ready time.',
             r'Root prediction context is bounded by $K$, while retained leaves and the implemented root rebuild scale with the number of shards. Removal is structural shard-memory removal conditional on fixed calibration; no individual-row unlearning or privacy guarantee is claimed.']
    rows=[]
    for order in ['iid','classsorted']:
        for arm in colors:
            k=0 if arm=='cached_full_context' else 512
            a=final[(final.order==order)&(final.arm==arm)&(final.k==k)]
            b=deleted[(deleted.order==order)&(deleted.arm==arm)&(deleted.k==k)]
            state=a.retained_tensor_and_preprocessing_bytes+a.retained_raw_bytes
            rows.append(['IID' if order=='iid' else 'Class-sorted',label(arm),
                         f'{a.groupby("dataset").auc.mean().mean():.4f}',f'{b.groupby("dataset").auc.mean().mean():.4f}',
                         f'{1000*a.batch1000_seconds.median():.1f}',f'{state.median()/1e6:.2f}'])
    text += [table('Combined workload at $K=512$ (full-context comparator uses all retained rows). Seeds are averaged within each dataset and datasets receive equal weight; serving and retained-state measurements are medians after the fourth arrival. State includes retained raw rows for the baselines that require them, tensors and preprocessing; compiled serialized file sizes are audited separately.',
                   'tab:revision-deployment',['Order','Arm','Arrival AUC','Delete AUC','ms/1k','State MB'],rows,'llrrrr')]
    text += [table(r'Paired deployment quality effects: merged compiled memory minus each comparator, at $K=512$ (cached full context uses all retained rows). Each row contains the same eight datasets, with three seeds averaged within each dataset before 10,000 paired dataset-bootstrap resamples. Positive differences favor compiled memory. Differences and unadjusted 95\% intervals are in AUC percentage points.',
                   'tab:revision-deployment-paired',
                   ['Order', 'Event', 'Compiled minus', r'$\Delta$ AUC', r'95\% CI'],
                   deployment_comparison_rows(deployment['summary']), 'lllrr')]
    d=deleted[(deleted.arm=='compiled_tree')&(deleted.k==512)]
    text.append(f"Deletion through in-memory root readiness takes a median {1000*d.delete_to_ready_seconds.median():.2f}\\,ms "
                f"(range {1000*d.delete_to_ready_seconds.min():.2f}--{1000*d.delete_to_ready_seconds.max():.2f}\\,ms). "
                f"This timer excludes durable disk commits and shared-backbone loading.\n\n"
                f"All 48 exported memories pass fresh-process verification using only the serialized memory, shared checkpoint, and held-out test probes; "
                f"the maximum log-probability difference is ${tex_scientific(max(c['max_logprob_error'] for c in checks))}$.")
    text += [r'\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{figures/revision_deployment.pdf}\caption{The combined workload after four arrivals. Compiled points show the three budget prefixes of the same merged artifact. Timing is measured with complete query preprocessing.}\end{figure}']
    text += [r'\begin{figure}[ht]\centering\includegraphics[width=\linewidth]{figures/revision_deployment_trajectory.pdf}\caption{The complete combined workload through four arrivals and deletion of shard~1, shown separately for IID and class-sorted arrivals. Compiled, selected-row and retained-data recompile curves use $K=512$; cached full context uses all retained rows. Top: seeds are averaged within each dataset and datasets receive equal weight. Middle: median total retained state, including tensors, preprocessing and any retained raw rows, in decimal MB on a logarithmic scale. Bottom: median measured update-to-ready time on a logarithmic scale, including the implemented root rebuild for compiled-memory deletion. State and update costs describe the measured implementations; fixed calibration fitting is accounted for separately and is excluded from per-arrival update time. The dotted separator marks deletion.}\label{fig:revision-trajectory}\end{figure}']
    output=ROOT/'paper/revision_experiments.tex'
    output.write_text('% Generated from complete revision logs; see make_revision_paper_artifacts.py.\n'+'\n\n'.join(text)+'\n')
    wrapper=ROOT/'paper/revision_results.tex'
    wrapper.write_text(r'''\documentclass{article}
\usepackage[T1]{fontenc}
\usepackage{iclr2027_conference,times}
\usepackage{amsmath,amssymb,booktabs,graphicx,hyperref}
\title{Compiled Task Memory: Revision Experiments}
\author{Anonymous authors}
\begin{document}
\maketitle
\input{revision_experiments}
\end{document}
''')
    print(f'Generated {output}, {wrapper}, and three figure pairs')


if __name__=='__main__':
    main()
