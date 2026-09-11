#!/usr/bin/env python3
"""Generate a completeness-gated report from explicitly selected revision logs.

Historical campaign logs and glob-selected matched-context protocols are never
read. No paired CI is emitted until its complete prespecified grid is present.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from dataset_statistics import bootstrap_delta, dataset_means

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'results' / 'review_revision'
DATASETS35 = sorted([
    'APSFailure', 'Amazon_employee_access', 'Bank_Customer_Churn', 'Bioresponse',
    'Diabetes130US', 'E-CommereShippingData', 'Fitness_Club', 'GiveMeSomeCredit',
    'HR_Analytics_Job_Change_of_Data_Scientis', 'Is-this-a-good-customer', 'MIC',
    'Marketing_Campaign', 'NATICUSdroid', 'SDSS17', 'bank-marketing', 'churn',
    'coil2000_insurance_policies', 'credit-g', 'credit_card_clients_default',
    'customer_satisfaction_in_airline', 'hazelnut-spread-contaminant-detection',
    'heloc', 'hiva_agnostic', 'in_vehicle_coupon_recommendation', 'jm1',
    'kddcup09_appetency', 'maternal_health_risk', 'online_shoppers_intention',
    'polish_companies_bankruptcy', 'qsar-biodeg', 'seismic-bumps', 'splice',
    'students_dropout_and_academic_success', 'taiwanese_bankruptcy_prediction',
    'website_phishing'])
STATIC_MODEL_ARMS = [f'{family}_{arm}' for family in ['tabdpt', 'tabicl']
                     for arm in ['full', 'rows', 'ce', 'ce_kl']]
TREE_ARMS = ['xgb_default', 'xgb_tuned', 'catboost_default', 'catboost_tuned']
MATCHED_ARMS = ['selected_rows', 'feature_ce', 'feature_ce_kl', 'embedding_ce',
                'embedding_ce_kl', 'tunetables_released_recipe_nc_common_preprocessing']


def read_log(path):
    path = Path(path)
    record = {'path': str(path), 'status': 'pending'}
    if not path.exists():
        record['reason'] = 'file not yet available'
        return pd.DataFrame(), record
    data = path.read_bytes()
    record['sha256'] = hashlib.sha256(data).hexdigest()
    try:
        frame = pd.read_csv(io.BytesIO(data))
        record.update(status='read', observed_rows=len(frame))
        return frame, record
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        record['reason'] = f'no readable complete CSV snapshot: {exc}'
        return pd.DataFrame(), record


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def audit_grid(frame, keys, expected, metric='test_auc'):
    expected = set(expected)
    required = set(keys) | {metric}
    if not required.issubset(frame.columns):
        return {'complete': False, 'expected_cells': len(expected), 'observed_cells': 0,
                'missing_cells': len(expected), 'duplicate_rows': 0,
                'unexpected_cells': 0, 'nonfinite_cells': 0,
                'missing_columns': sorted(required - set(frame.columns))}
    observed = set(frame[keys].itertuples(index=False, name=None))
    missing, unexpected = expected-observed, observed-expected
    duplicate_rows = int(frame.duplicated(keys).sum())
    finite = np.isfinite(pd.to_numeric(frame[metric], errors='coerce'))
    invalid = int((~finite).sum())
    return {'complete': not missing and not unexpected and not duplicate_rows and not invalid,
            'expected_cells': len(expected), 'observed_cells': len(observed & expected),
            'missing_cells': len(missing), 'duplicate_rows': duplicate_rows,
            'unexpected_cells': len(unexpected), 'nonfinite_cells': invalid,
            'missing_examples': [list(x) for x in sorted(missing)[:8]],
            'unexpected_examples': [list(x) for x in sorted(unexpected)[:8]]}


def paired_summary(left, right, expected_datasets, label):
    left, right = dataset_means(left), dataset_means(right)
    expected = set(expected_datasets)
    if set(left.index) != expected or set(right.index) != expected:
        return {'comparison': label, 'status': 'pending', 'reason': 'incomplete common dataset set'}
    if len(expected) < 2:
        return {'comparison': label, 'status': 'descriptive_only', 'reason': 'fewer than two datasets'}
    return {'comparison': label, 'status': 'complete', **bootstrap_delta(left-right)}


def arm_summary(frame, arm, audit):
    row = {'arm': arm, **audit}
    if audit['complete']:
        for metric in ['test_auc', 'test_acc', 'test_logloss']:
            if metric in frame:
                row[f'mean_{metric}'] = float(dataset_means(frame, metric).mean())
        for metric in ['fit_seconds', 'teacher_seconds', 'prepare_seconds', 'optimize_seconds',
                       'total_fit_seconds', 'preprocess_seconds', 'state_bytes']:
            if metric in frame:
                row[f'median_{metric}'] = float(frame[metric].median())
    return row


def static_summary(model_path, tree_path):
    result = {'status': 'pending', 'inputs': [], 'arms': [], 'comparisons': []}
    inputs, metadata = [], []
    for path, family in [(model_path, 'models'), (tree_path, 'trees')]:
        frame, source = read_log(path)
        meta = read_json(Path(path).with_suffix('.metadata.json'))
        source['metadata'] = meta
        result['inputs'].append(source)
        if meta is None:
            continue
        if meta.get('version') != 'train_only_matched_pool_v1':
            raise ValueError(f'Unrecognized clean protocol: {path}')
        if not frame.empty and set(frame.protocol) != {meta['version']}:
            raise ValueError(f'Mixed row protocols in {path}')
        metadata.append(meta)
        inputs.append((frame, family, meta))
    if not metadata:
        result['reason'] = 'clean metadata not yet available'
        return result
    common = ['version', 'preprocessing_version', 'folds', 'datasets', 'k', 'steps',
              'test_cap', 'trials', 'pool', 'sampling', 'teacher', 'precision', 'code_sha256']
    if any(any(m.get(k) != metadata[0].get(k) for k in common) for m in metadata[1:]):
        raise ValueError('Refusing to combine clean logs with different protocols/code')
    meta = metadata[0]
    names = meta.get('datasets') or DATASETS35
    result['datasets'], result['protocol'] = names, meta
    by_arm = {}
    for frame, family, m in inputs:
        arms = TREE_ARMS if family == 'trees' else STATIC_MODEL_ARMS
        seeds = [42] if family == 'trees' else m['seeds']
        if not frame.empty and not set(frame.arm).issubset(arms):
            raise ValueError(f"Unexpected arms in clean {family} input: {set(frame.arm)-set(arms)}")
        for arm in arms:
            rows = frame[frame.arm == arm].copy() if 'arm' in frame else frame
            expected = itertools.product(names, m['folds'], seeds, [arm])
            audit = audit_grid(rows, ['dataset', 'fold', 'seed', 'arm'], expected)
            result['arms'].append(arm_summary(rows, arm, audit))
            by_arm[arm] = (rows, audit)
    # Display missing input arms even if their metadata is not written yet.
    for arm in STATIC_MODEL_ARMS + TREE_ARMS:
        if arm not in by_arm:
            seeds = [42] if arm in TREE_ARMS else meta['seeds']
            audit = audit_grid(pd.DataFrame(), ['dataset', 'fold', 'seed', 'arm'],
                               itertools.product(names, meta['folds'], seeds, [arm]))
            by_arm[arm] = (pd.DataFrame(), audit)
            result['arms'].append(arm_summary(pd.DataFrame(), arm, audit))
    comparisons = []
    for family in ['tabdpt', 'tabicl']:
        comparisons += [(f'{family}_ce_kl', f'{family}_{other}') for other in ['ce', 'rows', 'full']]
        comparisons += [(f'{family}_ce', f'{family}_rows')]
        comparisons += [(f'{family}_ce_kl', arm) for arm in TREE_ARMS]
    for a, b in comparisons:
        if by_arm[a][1]['complete'] and by_arm[b][1]['complete']:
            result['comparisons'].append(paired_summary(by_arm[a][0], by_arm[b][0], names, f'{a} minus {b}'))
        else:
            result['comparisons'].append({'comparison': f'{a} minus {b}', 'status': 'pending',
                                           'reason': 'one or both expected arm grids incomplete'})
    result['complete'] = all(a['complete'] for a in result['arms'])
    result['status'] = 'complete' if result['complete'] else 'pending'
    result['expected_cells'] = sum(a['expected_cells'] for a in result['arms'])
    result['observed_cells'] = sum(a['observed_cells'] for a in result['arms'])
    result['timing_scope'] = 'Quality campaign under CPU contention. Fit diagnostics are not serving benchmarks.'
    return result


def matched_summary(path):
    result = {'status': 'pending', 'arms': [], 'comparisons': []}
    if path is None:
        result['reason'] = 'Pass the primary results.csv with --matched; protocols are never auto-selected.'
        return result
    path = Path(path)
    if any('smoke' in p.lower() for p in path.parts):
        raise ValueError('Smoke matched-context paths cannot be used in the scientific report')
    frame, source = read_log(path)
    result['input'] = source
    meta = read_json(path.parent/'protocol.json')
    if meta is None:
        result['reason'] = 'selected protocol metadata not yet available'
        return result
    result['protocol'] = meta
    required = ['datasets', 'seeds', 'sizes', 'fold']
    if any(key not in meta for key in required):
        result['reason'] = f'Protocol must specify expected grid: {required}'
        return result
    protocol_id = hashlib.sha256(json.dumps(meta, sort_keys=True).encode()).hexdigest()[:16]
    if not frame.empty and set(frame.protocol_id) != {protocol_id}:
        raise ValueError('Matched rows do not agree with the explicitly selected protocol metadata')
    names, seeds, sizes = meta['datasets'], meta['seeds'], meta['sizes']
    if names is None:
        raise ValueError('Matched protocol must record its resolved dataset names')
    include_released = meta.get('include_released', not meta.get('no_released', False))
    arms = MATCHED_ARMS if include_released else MATCHED_ARMS[:-1]
    if not frame.empty:
        frame = frame.copy()
        frame['_budget'] = np.where(frame.arm == 'full_context_cached', -1, frame.budget).astype(int)
    allowed = {(a, b) for b in sizes for a in arms} | {('full_context_cached', -1)}
    if not frame.empty and set(frame[['arm', '_budget']].itertuples(index=False, name=None)) - allowed:
        raise ValueError('Unexpected arms/budgets in selected matched protocol')
    by_arm = {}
    for budget, arm in [(b, a) for b in sizes for a in arms] + [(-1, 'full_context_cached')]:
        rows = frame[(frame.arm == arm) & (frame._budget == budget)] if not frame.empty else frame
        audit = audit_grid(rows, ['dataset', 'fold', 'seed', 'arm', '_budget'],
                           itertools.product(names, [meta['fold']], seeds, [arm], [budget]))
        label = arm if budget == -1 else f'{arm} K={budget}'
        result['arms'].append(arm_summary(rows, label, audit))
        by_arm[(arm, budget)] = (rows, audit)
    for budget in sizes:
        pairs = [('embedding_ce_kl', 'embedding_ce'), ('feature_ce_kl', 'feature_ce'),
                 ('embedding_ce', 'feature_ce'), ('embedding_ce_kl', 'feature_ce_kl'),
                 ('embedding_ce_kl', 'selected_rows'), ('feature_ce_kl', 'selected_rows'),
                 ('embedding_ce_kl', 'full_context_cached'), ('feature_ce_kl', 'full_context_cached')]
        if include_released:
            pairs += [(a, MATCHED_ARMS[-1]) for a in ['embedding_ce', 'embedding_ce_kl', 'feature_ce_kl']]
        for a, b in pairs:
            left, la = by_arm[(a, budget)]
            right, ra = by_arm[(b, -1 if b == 'full_context_cached' else budget)]
            label = f'{a} minus {b}, K={budget}'
            result['comparisons'].append(paired_summary(left, right, names, label)
                if la['complete'] and ra['complete'] else {'comparison': label, 'status': 'pending'})
        factorial = ['embedding_ce_kl', 'embedding_ce', 'feature_ce_kl', 'feature_ce']
        if all(by_arm[(a, budget)][1]['complete'] for a in factorial) and len(names) > 1:
            means = [dataset_means(by_arm[(a, budget)][0]) for a in factorial]
            delta = means[0]-means[1]-means[2]+means[3]
            result['comparisons'].append({'comparison': f'KL gain interaction: embedding minus feature, K={budget}',
                                           'status': 'complete', **bootstrap_delta(delta)})
    result['complete'] = all(a['complete'] for a in result['arms'])
    result['status'] = 'complete' if result['complete'] else 'pending'
    result['expected_cells'] = sum(a['expected_cells'] for a in result['arms'])
    result['observed_cells'] = sum(a['observed_cells'] for a in result['arms'])
    result['scope'] = ('One TabPFN v1 checkpoint; same 85% fit / 15% validation split. '
                       'Separate from modern-backbone all-pool protocol. All predictions use the shared '
                       'evaluation kernel and temperature 0.8. Timing is diagnostic and potentially contended.')
    if include_released:
        records, parity, missing = [], [], []
        for dataset, seed, budget in itertools.product(names, seeds, sizes):
            directory = path.parent / 'artifacts' / dataset / str(seed) / f'released_K{budget}'
            diagnostic = read_json(directory / 'optimization_diagnostics.json')
            agreement = read_json(directory / 'prediction_parity.json')
            if diagnostic is not None:
                records.append({'dataset': dataset, 'seed': seed, 'budget': budget, **diagnostic})
            if agreement is not None:
                parity.append({'dataset': dataset, 'seed': seed, 'budget': budget, **agreement})
            if diagnostic is None or agreement is None:
                missing.append([dataset, seed, budget])
        expected = len(names)*len(seeds)*len(sizes)
        diagnostics = {'expected_cells': expected, 'observed_optimization_cells': len(records),
                       'observed_parity_cells': len(parity), 'complete': not missing,
                       'missing_examples': missing[:8]}
        if not missing:
            for metric in ['training_batches', 'empty_query_batches', 'supervised_query_rows',
                           'optimizer_steps', 'steps_with_nonzero_gradient']:
                diagnostics[f'total_{metric}'] = sum(int(r[metric]) for r in records)
            diagnostics['all_cells_have_nonzero_gradient_steps'] = all(r['steps_with_nonzero_gradient'] > 0 for r in records)
            diagnostics['all_backbone_weights_unchanged'] = all(r['backbone_weights_unchanged'] for r in parity)
            diagnostics['max_native_common_probability_difference'] = max(r['max_probability_difference'] for r in parity)
        result['released_diagnostics'] = diagnostics
    return result


def deployment_summary(directory):
    directory = Path(directory)
    result = {'status': 'pending', 'path': str(directory)}
    if any('smoke' in p.lower() for p in directory.parts):
        raise ValueError('Smoke deployment paths cannot be used in the scientific report')
    required = ['deployment_raw.csv', 'deployment_metadata.json', 'deployment_audit.jsonl']
    if not all((directory/p).exists() for p in required):
        result['reason'] = 'combined deployment ledger or completion audit not yet available'
        return result
    process = subprocess.run([sys.executable, str(ROOT/'analyze_deployment_revision.py'),
                              '--directory', str(directory)], capture_output=True, text=True, timeout=60)
    if process.returncode:
        result['reason'] = 'no analyzable complete deployment condition yet'
        result['analyzer_message'] = (process.stderr or process.stdout)[-2000:]
        return result
    summary = read_json(directory/'deployment_summary.json')
    result['summary'] = summary
    result['status'] = 'complete' if summary.get('scientific_comparisons_ready', False) else 'pending'
    result['metadata'] = read_json(directory/'deployment_metadata.json')
    _, result['input'] = read_log(directory/'deployment_raw.csv')
    return result


def table(headers, rows):
    return ['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] + [
        '| '+' | '.join(str(c) for c in row)+' |' for row in rows]


def render(report):
    lines = ['# Review revision experiment results', '',
             f"Generated from explicit input snapshots: {report['generated_utc']}.", '',
             'All AUC differences below are percentage points. Seeds are averaged within each dataset/fold, '
             'then folds within each dataset. Intervals use 10,000 paired dataset-cluster bootstrap resamples '
             '(seed 2027); datasets receive equal weight. Intervals are unadjusted for multiple comparisons. '
             'A CI containing zero does not establish equivalence. No inference is emitted from incomplete '
             'expected arm grids or unmatched dataset sets.', '',
             'Historical CSVs use a different preprocessing protocol and are excluded from every paired test. '
             'The new loaders fit categorical vocabularies, finite medians and PCA on training rows only; '
             'tuning and streaming fit on their explicitly permitted inner training/calibration rows. '
             'See [preprocessing protocol](PREPROCESSING.md).', '']
    for key, title in [('clean_static', 'Clean modern-backbone classification'),
                       ('matched_context', 'Matched-checkpoint context optimization')]:
        section = report[key]
        lines += [f'## {title}', '', f"Status: **{section['status']}**.", '']
        if 'expected_cells' in section:
            lines += [f"Verified unique cells: {section['observed_cells']} / {section['expected_cells']}.", '']
        if section.get('reason'):
            lines += [section['reason'], '']
        if section.get('scope'):
            lines += [section['scope'], '']
        if key == 'clean_static':
            lines += ['Every modern backbone and tree uses the same complete outer training split. '
                      'The controlled CE and CE+KL arms have K=512, 100 steps and paired initialization/minibatch streams. '
                      'XGBoost uses 300 trees and CatBoost uses 1,000 iterations, for both default and tuned arms. '
                      'CPU fit measurements were collected under contention and do not support serving-latency claims.', '']
        arms = section.get('arms', [])
        if arms:
            rows = []
            for arm in arms:
                mean = f"{arm['mean_test_auc']:.4f}" if 'mean_test_auc' in arm else 'pending'
                issue = 'complete' if arm['complete'] else f"missing {arm['missing_cells']}; duplicates {arm['duplicate_rows']}; invalid {arm['nonfinite_cells']}"
                rows.append([arm['arm'], f"{arm['observed_cells']}/{arm['expected_cells']}", mean, issue])
            lines += table(['Arm', 'Cells', 'Mean AUC', 'Grid check'], rows) + ['']
        complete = [c for c in section.get('comparisons', []) if c['status'] == 'complete']
        pending = len(section.get('comparisons', []))-len(complete)
        if complete:
            lines += table(['Paired comparison', 'Datasets', 'Mean delta', '95% cluster CI', 'Win fraction'], [
                [c['comparison'], c['n_datasets'], f"{c['mean_delta_points']:+.3f}",
                 f"[{c['ci95_points'][0]:+.3f}, {c['ci95_points'][1]:+.3f}]",
                 f"{c['dataset_win_fraction']:.1%}"] for c in complete]) + ['']
        if pending:
            lines += [f'{pending} planned paired comparisons remain pending; no partial-suite significance claims are made.', '']
        diagnostics = section.get('released_diagnostics')
        if diagnostics:
            lines += [f"Released-optimizer diagnostic files: {diagnostics['observed_optimization_cells']} / "
                      f"{diagnostics['expected_cells']}; native/shared prediction-parity files: "
                      f"{diagnostics['observed_parity_cells']} / {diagnostics['expected_cells']}.", '']
            if diagnostics['complete']:
                lines += [f"Across the complete declared grid, the released recipe executed "
                          f"{diagnostics['total_training_batches']} training batches, including "
                          f"{diagnostics['total_empty_query_batches']} empty-query batches, and "
                          f"{diagnostics['total_steps_with_nonzero_gradient']} optimizer steps with nonzero gradients. "
                          f"Every cell had nonzero-gradient updates: {diagnostics['all_cells_have_nonzero_gradient_steps']}. "
                          f"All backbone weights were unchanged: {diagnostics['all_backbone_weights_unchanged']}. "
                          f"Maximum native/shared probability difference: {diagnostics['max_native_common_probability_difference']:.3g}.", '']
            else:
                lines += ['Full-grid optimizer and prediction diagnostics remain pending.', '']
    deployment = report['deployment']
    lines += ['## Combined deployment workload', '', f"Status: **{deployment['status']}**.", '']
    if deployment.get('reason'):
        lines += [deployment['reason'], '']
    summary = deployment.get('summary', {})
    if summary:
        lines += [f"Completed conditions: {summary.get('n_complete_conditions', 'pending')}; "
                  f"verified rows: {summary.get('n_rows', 'pending')}.", '',
                  'The detailed ledger and completeness checks are in deployment_summary.json in the selected deployment directory.', '']
    lines += ['The deployment experiment evaluates CE+KL compilation, nested prefixes, four shard arrivals, '
              'and deletion in the same memory. Calibration is training-only, fixed and nondeletable. '
              'The serving context is bounded by K; retained leaves and root rebuilding grow with shard count. '
              'Structural shard removal is distinct from individual-row unlearning, privacy, or retraining equivalence.', '']
    if deployment['status'] == 'complete':
        for label, field, scale in [('Deletion-to-ready median (ms)', 'delete_to_ready_median_seconds', 1000),
                                    ('Deletion-to-ready maximum (ms)', 'delete_to_ready_max_seconds', 1000),
                                    ('Maximum export/reload log-probability error', 'artifact_export_reload_max_logprob_error', 1)]:
            if field in summary:
                lines.append(f"- {label}: {summary[field]*scale:.6g}.")
        lines += ['', '[Detailed deployment tables](deployment_combined/deployment_summary.md).', '']
        comparisons = summary.get('paired_comparisons', [])
        if comparisons:
            lines += table(['Order / event', 'K', 'Memory minus baseline', 'Mean delta', '95% cluster CI', 'Win fraction'], [
                [f"{c['order']} / {c['event']}", c['k'], c['comparator'],
                 f"{c['paired_mean_auc_points']:+.3f}",
                 f"[{c['dataset_cluster_ci95_points'][0]:+.3f}, {c['dataset_cluster_ci95_points'][1]:+.3f}]",
                 f"{c['dataset_win_fraction']:.1%}"] for c in comparisons]) + ['']
        panels = summary.get('state_and_latency_by_event', [])
        if panels:
            def median(panel, metric, scale=1):
                value = panel.get(metric, {}).get('median')
                return 'unavailable' if value is None else f'{scale*value:.3f}'
            lines += table(['Order / event / step', 'States', 'Leaf MB', 'Artifact MB', 'Update ms', 'Batch 1 ms', 'Batch 1000 ms'], [
                [f"{p['order']} / {p['event']} / {p['step']}", p['n_states'],
                 median(p, 'leaf_tensor_bytes', 1e-6), median(p, 'artifact_bytes', 1e-6),
                 median(p, 'update_seconds', 1000), median(p, 'batch1_seconds', 1000),
                 median(p, 'batch1000_seconds', 1000)] for p in panels]) + ['']
        audit = summary.get('fresh_process_audit')
        if audit:
            lines += [f"Fresh-process artifact audit: {audit.get('n_artifacts')} / {audit.get('expected_artifacts')} "
                      f"artifacts; complete={audit.get('complete')}; all passed={audit.get('all_passed')}; "
                      f"maximum log-probability error={audit.get('max_logprob_error')}.", '']
    lines += ['## Numerical verification and boundaries', '',
              'The JSON companion records exact input paths and SHA-256 snapshots, expected and missing cells, '
              'duplicates, invalid metrics, protocol metadata, and per-dataset paired deltas. '
              'Matched-checkpoint and modern-backbone results are reported separately because their training pools '
              'and checkpoints differ. Only the explicit primary matched protocol is read; smoke runs are rejected.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clean-models', type=Path, default=BASE/'clean_models_raw.csv')
    parser.add_argument('--clean-trees', type=Path, default=BASE/'clean_trees_raw.csv')
    parser.add_argument('--matched', type=Path, help='Explicit primary protocol/results.csv; never discovered by glob')
    parser.add_argument('--deployment', type=Path, default=BASE/'deployment_combined')
    parser.add_argument('--output', type=Path, default=BASE/'REVISION_EXPERIMENT_RESULTS.md')
    args = parser.parse_args()
    report = {'generated_utc': datetime.now(timezone.utc).isoformat(),
              'analysis_sources': [{'file': name, 'sha256': hashlib.sha256((ROOT/name).read_bytes()).hexdigest()}
                  for name in ['analyze_review_revision.py', 'analyze_deployment_revision.py', 'dataset_statistics.py']],
              'clean_static': static_summary(args.clean_models, args.clean_trees),
              'matched_context': matched_summary(args.matched),
              'deployment': deployment_summary(args.deployment)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report)+'\n')
    args.output.with_suffix('.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: {'status': v['status'], 'observed_cells': v.get('observed_cells'),
                         'expected_cells': v.get('expected_cells')}
                      for k, v in report.items() if isinstance(v, dict)}, indent=2))


if __name__ == '__main__':
    main()
