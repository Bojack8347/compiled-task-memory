#!/usr/bin/env python3
"""Report the separate, locked 840-record confidence-matched smoothing comparison."""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_review_revision import DATASETS35, audit_grid
from dataset_statistics import bootstrap_delta
from teacher_uniform_rescoring_analysis import audit_uniform_rescoring, corrected_primary_v1
from quality_result_validation import dataset_label, tex_escape, validate_inputs

ROOT = Path(__file__).resolve().parent
FAMILIES = ['v1_feature', 'v1_embedding', 'tabdpt', 'tabicl']
LABELS = {'v1_feature': 'TabPFN v1, feature', 'v1_embedding': 'TabPFN v1, embedding',
          'tabdpt': 'TabDPT', 'tabicl': 'TabICLv2'}
VERSION = 'teacher_confidence_matched_uniform_smoothing_v2'
RULE = '.5*mean_training_OOF(1-q_y)/(1-1/C)'
OBJECTIVE = '2*CE((1-alpha)*onehot+alpha/C,p)'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT/path


def validate_protocol(protocol):
    if (protocol.get('version') != VERSION or protocol.get('expected_cells') != 840
            or protocol.get('expected_control_cells') != 420
            or protocol.get('expected_fresh_reference_cells') != 420
            or protocol.get('fresh_modern_references') is not True
            or set(protocol.get('datasets', [])) != set(DATASETS35)
            or len(protocol.get('datasets', [])) != 35
            or sorted(protocol.get('seeds', [])) != [41, 42, 43]
            or sorted(protocol.get('families', [])) != sorted(FAMILIES)
            or protocol.get('fold') != 0 or protocol.get('k') != 512
            or protocol.get('steps') != 100 or protocol.get('alpha_rule') != RULE
            or protocol.get('objective') != OBJECTIVE):
        raise ValueError('Control must contain 420 LS fits and 420 fresh modern reference fits')


def pair_references(raw, modern, matched, matched_id, control_id):
    """Modern arms pair within this run; v1 pairs to the original matched run."""
    joined = []
    keys = ['dataset', 'fold', 'seed']
    for family in FAMILIES:
        all_rows = raw[raw.family == family].copy()
        rows = all_rows[all_rows.objective == 'confidence_matched_ls'].copy()
        is_v1 = family.startswith('v1_')
        source = matched if is_v1 else all_rows
        original = matched if is_v1 else modern
        prefix = family.removeprefix('v1_')
        baseline_id = matched_id if is_v1 else control_id
        if set(all_rows.baseline_protocol) != {baseline_id}:
            raise ValueError(f'Wrong control baseline identity for {family}')
        for suffix in ['ce', 'ce_kl']:
            reference = source[source.arm == prefix+'_'+suffix]
            if set(map(tuple, rows[keys].to_numpy())) != set(map(tuple, reference[keys].to_numpy())):
                raise ValueError(f'Control and {family}/{suffix} do not have identical paired cells')
            reference = reference[keys+['test_auc', 'n_train', 'n_test']].rename(
                columns={k:k+'_'+suffix for k in ['test_auc', 'n_train', 'n_test']})
            rows = rows.merge(reference, on=keys, validate='one_to_one')
            for field in ['n_train', 'n_test']:
                if not (rows[field] == rows[field+'_'+suffix]).all():
                    raise ValueError(f'Control changed {field}: {family}/{suffix}')
            if not np.allclose(rows['reference_'+suffix+'_auc'], rows['test_auc_'+suffix], atol=1e-12, rtol=0):
                raise ValueError(f'Logged reference AUC differs from paired source: {family}/{suffix}')
            old = original[original.arm == prefix+'_'+suffix][keys+['test_auc', 'n_train', 'n_test']]
            check = all_rows.merge(old, on=keys, suffixes=('', '_original'), validate='many_to_one')
            if len(check) != len(all_rows):
                raise ValueError('Original diagnostic rows are missing')
            if not np.allclose(check['historical_'+suffix+'_auc'], check.test_auc_original, atol=1e-12, rtol=0):
                raise ValueError('Historical diagnostic AUC differs from locked original source')
            if not (check.n_train == check.n_train_original).all() or not (check.n_test == check.n_test_original).all():
                raise ValueError('Follow-up pool sizes differ from the original protocol')
        joined.append(rows)
    return pd.concat(joined, ignore_index=True)


def validate_control_values(frame):
    fields = ['test_auc', 'test_acc', 'test_logloss', 'alpha', 'teacher_mean_correct_probability',
              'historical_ce_auc', 'historical_ce_kl_auc', 'n_classes', 'n_train', 'n_test']
    if not np.isfinite(frame[fields].to_numpy(dtype=float)).all():
        raise ValueError('Control metrics, alpha or counts are nonfinite')
    for field in ['test_auc', 'test_acc', 'alpha', 'teacher_mean_correct_probability']:
        if not frame[field].between(0, 1).all():
            raise ValueError(f'Invalid control value: {field}')
    if ((frame.test_logloss < 0).any() or not frame.n_classes.between(2, 10).all()
            or (frame.n_classes != frame.n_classes.astype(int)).any()
            or (frame.n_train <= 0).any() or (frame.n_test <= 0).any()
            or not (frame.k == 512).all() or not (frame.steps == 100).all()):
        raise ValueError('Invalid control metric, class count or optimization budget')
    if not (frame.arm == frame.family+'_'+frame.objective).all():
        raise ValueError('Control arm names disagree with their objectives')
    controls = frame[frame.objective == 'confidence_matched_ls']
    if not np.isfinite(controls[['reference_ce_auc', 'reference_ce_kl_auc']].to_numpy()).all():
        raise ValueError('LS reference metrics must be finite')
    expected = .5*(1-frame.teacher_mean_correct_probability)/(1-1/frame.n_classes)
    if not np.allclose(frame.alpha, expected, atol=1e-12, rtol=0):
        raise ValueError('Recorded alpha does not match the locked correct-target-mass rule')
    if not (frame.groupby(['dataset', 'seed']).n_classes.nunique() == 1).all():
        raise ValueError('Class counts differ across paired families')


def artifact_audit(frame, directory):
    errors, differences, gradients, replay_differences = [], [], [], []
    precisions = set()
    context_records = []
    import torch
    torch.set_num_threads(1)
    fingerprints = {}
    for row in frame.itertuples(index=False):
        expected = directory/'artifacts'/row.dataset/str(row.seed)/row.family
        artifact = resolve(row.artifact_directory)
        if artifact.resolve() != expected.resolve():
            raise ValueError(f'Unexpected artifact identity: {artifact}')
        files = ['control.json', 'verification.json', 'fingerprints.json', 'training_inputs.npz', 'context.pt']
        if not row.family.startswith('v1_'):
            files += ['context_ce.pt', 'context_ce_kl.pt']
        if any(not (artifact/name).is_file() for name in files):
            errors.append([row.dataset, row.seed, row.family])
            continue
        objectives = ['confidence_matched_ls'] if row.family.startswith('v1_') else ['ce', 'ce_kl', 'confidence_matched_ls']
        for objective in objectives:
            filename = 'context.pt' if objective == 'confidence_matched_ls' else 'context_'+objective+'.pt'
            context_path = artifact/filename
            payload = context_path.read_bytes()
            state = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=True)
            if (state.get('family') != row.family or state.get('objective') != objective
                    or state.get('protocol_id') != row.protocol_id
                    or not np.isclose(state.get('alpha', np.nan), row.alpha, atol=1e-12, rtol=0)):
                raise ValueError(f'Context identity does not match its condition/objective: {context_path}')
            values, labels = state['values'], state['labels']
            if (not torch.is_tensor(values) or values.ndim != 2 or values.shape[0] != 512
                    or values.shape[1] == 0 or not torch.isfinite(values).all()):
                raise ValueError(f'Invalid context slot tensor: {context_path}')
            if row.family == 'tabicl':
                if labels is not None:
                    raise ValueError('TabICLv2 context must use its label-baked representation')
            elif (not torch.is_tensor(labels) or tuple(labels.shape) != (512,)
                    or not torch.isfinite(labels).all()
                    or (labels < 0).any() or (labels >= row.n_classes).any()):
                raise ValueError(f'Invalid fixed context labels: {context_path}')
            context_records.append({'path':str(context_path), 'sha256':hashlib.sha256(payload).hexdigest(),
                                    'family':row.family, 'objective':objective,
                                    'dataset':row.dataset, 'seed':row.seed})
        control = json.loads((artifact/'control.json').read_text())
        checks = json.loads((artifact/'verification.json').read_text())
        fingerprints[(row.dataset, row.seed, row.family)] = json.loads((artifact/'fingerprints.json').read_text())
        for field in ['alpha', 'teacher_mean_correct_probability']:
            if not np.isclose(control[field], getattr(row, field), atol=1e-12, rtol=0):
                raise ValueError(f'Artifact/CSV mismatch in {field}: {artifact}')
        if (control['n_train'] != row.n_train or control['n_classes'] != row.n_classes
                or checks.get('loss_constant_identity') is not True):
            raise ValueError(f'Invalid objective identity check: {artifact}')
        delta, norm = checks['max_gradient_difference'], checks['gradient_norm']
        if not np.isfinite([delta, norm]).all() or delta < 0 or norm <= 0:
            raise ValueError(f'Invalid gradient verification: {artifact}')
        differences.append(float(delta)); gradients.append(float(norm))
        precisions.add(checks.get('gradient_check_precision', 'unspecified'))
        if row.family.startswith('v1_') and 'primary_ce_kl_replay_metric_absolute_differences' in checks:
            replay = list(checks['primary_ce_kl_replay_metric_absolute_differences'].values())
            if not np.isfinite(replay).all() or max(replay) > 2e-5:
                raise ValueError(f'Primary replay mismatch: {artifact}')
            replay_differences.append(max(replay))
    if not errors:
        for name, seed in itertools.product(DATASETS35, [41, 42, 43]):
            if fingerprints[(name, seed, 'v1_feature')] != fingerprints[(name, seed, 'v1_embedding')]:
                raise ValueError('Matched feature and embedding control inputs differ')
    return {'complete':not errors, 'expected_artifact_cells':420,
            'verified_artifact_cells':len(differences), 'missing_artifact_cells':errors,
            'max_objective_gradient_difference':max(differences, default=None),
            'min_verified_gradient_norm':min(gradients, default=None),
            'objective_gradient_diagnostic_precision':sorted(precisions),
            'verified_new_context_artifacts':len(context_records), 'context_artifacts':context_records,
            'primary_replay_cells':len(replay_differences),
            'max_primary_replay_metric_difference':max(replay_differences, default=None)}



def v1_verification_audit(directory, raw, protocol_id, control_sha, matched_source):
    """Require all 210 saved-input/artifact checks, without claiming retraining."""
    root = directory/'v1_artifact_verification'
    protocol_path, ledger, completion_path = [root/name for name in
        ['verification_protocol.json', 'checks.jsonl', 'completion.json']]
    pending = {'complete':False, 'expected_cells':210, 'expected_artifacts':630,
               'reason':'All 210 v1 saved-input and saved-artifact checks must complete.'}
    if not all(path.is_file() for path in [protocol_path, ledger, completion_path]):
        return pending
    verification = json.loads(protocol_path.read_text())
    completion = json.loads(completion_path.read_text())
    payload = ledger.read_bytes()
    checks = [json.loads(line) for line in payload.decode().splitlines() if line.strip()]
    expected = set(itertools.product(DATASETS35, [0], [41, 42, 43], ['v1_feature', 'v1_embedding']))
    observed = [(r['dataset'], r['fold'], r['seed'], r['family']) for r in checks]
    if len(observed) != 210 or set(observed) != expected:
        raise ValueError('V1 verifier ledger is not the unique expected 210-condition grid')
    if (verification.get('version') != 'v1_saved_artifact_replay_v3'
            or verification.get('smoke') is not False or completion.get('smoke') is not False
            or verification.get('control_protocol_id') != protocol_id
            or verification.get('control_csv_sha256') != control_sha
            or verification.get('primary_csv_sha256') != matched_source['sha256']
            or verification.get('expected_cells') != 210
            or verification.get('metric_absolute_tolerance') != 2e-5
            or verification.get('native_probability_absolute_tolerance') != 5e-5
            or verification.get('native_probability_relative_tolerance') != 5e-4):
        raise ValueError('V1 artifact verification scope/provenance does not match the primary control')
    criterion = verification.get('parity_criterion_source', {})
    if (criterion.get('path') != 'benchmark_matched_context_revision.py'
            or criterion.get('sha256') != sha(ROOT/'benchmark_matched_context_revision.py')
            or criterion.get('line') != 218
            or criterion.get('criterion') != 'torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-4)'
            or criterion.get('actual') != 'native forward probabilities'
            or criterion.get('expected') != 'common runtime probabilities'):
        raise ValueError('Native parity criterion does not match its original production source')
    if (completion.get('status') != 'complete' or completion.get('all_passed') is not True
            or completion.get('control_protocol_id') != protocol_id
            or completion.get('expected_cells') != 210 or completion.get('verified_cells') != 210
            or completion.get('verified_artifacts') != 630
            or completion.get('checks_jsonl_sha256') != hashlib.sha256(payload).hexdigest()
            or completion.get('verification_protocol_sha256') != sha(protocol_path)):
        raise ValueError('V1 verification completion certificate is invalid or stale')
    native_scope = verification.get('full_test_native_scope', {})
    if (native_scope.get('batch_size') != 512 or native_scope.get('temperature') != .8
            or native_scope.get('expected_artifacts') != 630):
        raise ValueError('Full-test native inference must cover all 630 artifacts at the original serving batch/temperature')
    native_path = root/'native_metrics.csv'
    native_payload = native_path.read_bytes()
    native_frame = pd.read_csv(io.BytesIO(native_payload))
    native_keys = ['dataset', 'fold', 'seed', 'family', 'objective']
    native_expected = [(*key, objective) for key in expected
                       for objective in ['ce', 'ce_kl', 'confidence_matched_ls']]
    native_grid = audit_grid(native_frame, native_keys, native_expected)
    if (not native_grid['complete'] or set(native_frame.control_protocol_id) != {protocol_id}
            or completion.get('native_metrics_rows') != 630
            or completion.get('native_metrics_csv_sha256') != hashlib.sha256(native_payload).hexdigest()):
        raise ValueError('Native inference metrics must contain the exact finite 630-artifact grid')
    native_index = native_frame.set_index(native_keys)
    native_failures, full_native_errors, native_auc_errors = [], [], []
    matched_failures, matched_errors, matched_ratios, matched_relative_errors = [], [], [], []
    controls = raw[raw.family.str.startswith('v1_')].set_index(['dataset', 'fold', 'seed', 'family'])
    primary = resolve(matched_source['path']).parent/'artifacts'
    metric_errors, native_errors, normalization_errors, mixed_ratios, relative_errors = [], [], [], [], []
    for check in checks:
        key = (check['dataset'], check['fold'], check['seed'], check['family'])
        row = controls.loc[key]
        artifact_dir = resolve(row.artifact_directory)
        if (check.get('passed') is not True or check.get('input_identity_passed') is not True
                or check.get('control_protocol_id') != protocol_id
                or check.get('control_csv_sha256') != control_sha
                or check.get('primary_csv_sha256') != matched_source['sha256']
                or check.get('fingerprints') != json.loads((artifact_dir/'fingerprints.json').read_text())
                or set(check.get('artifacts', {})) != {'ce', 'ce_kl', 'confidence_matched_ls'}):
            raise ValueError(f'V1 artifact/input verification failed: {key}')
        for objective, result in check['artifacts'].items():
            expected_path = (artifact_dir/'context.pt' if objective == 'confidence_matched_ls' else
                primary/check['dataset']/str(check['seed'])/(check['family'].removeprefix('v1_')+'_'+objective+'_K512.pt'))
            errors = result.get('metric_absolute_errors', {})
            if set(errors) != {'test_auc', 'test_acc', 'test_logloss'}:
                raise ValueError(f'V1 verification omits required metrics: {key}/{objective}')
            values = list(errors.values())
            native = result.get('max_native_probability_difference', np.nan)
            normalization = result.get('normalization_auc_absolute_difference', np.nan)
            ratio = result.get('max_native_mixed_tolerance_ratio', np.nan)
            relative = result.get('max_native_relative_probability_difference', np.nan)
            if (result.get('passed') is not True or result.get('fixed_labels_identical') is not True
                    or resolve(result['path']).resolve() != expected_path.resolve()
                    or result.get('sha256') != sha(expected_path)
                    or not np.isfinite([*values, native, normalization, ratio, relative]).all()
                    or min([*values, native, normalization, ratio, relative]) < 0
                    or max(values) > 2e-5 or result.get('saved_metric_passed') is not True):
                raise ValueError(f'V1 saved-artifact metrics or identity failed: {key}/{objective}')
            metric_errors.extend(values); native_errors.append(native); normalization_errors.append(normalization)
            mixed_ratios.append(ratio); relative_errors.append(relative)
            native_row = native_index.loc[(*key, objective)]
            common_metrics = result.get('common_test_metrics', {})
            native_metrics = result.get('native_test_metrics', {})
            metric_differences = result.get('native_minus_common_metric_differences', {})
            if any(set(item) != set(errors) for item in [common_metrics, native_metrics, metric_differences]):
                raise ValueError('Native/common metrics omit required metric fields')
            for metric in errors:
                c, n, d = common_metrics[metric], native_metrics[metric], metric_differences[metric]
                if (not np.isfinite([c, n, d]).all()
                        or not np.isclose(n-c, d, atol=1e-12, rtol=0)
                        or not np.isclose(native_row[metric], n, atol=1e-12, rtol=0)
                        or not np.isclose(native_row['common_'+metric], c, atol=1e-12, rtol=0)
                        or (metric in ['test_auc', 'test_acc'] and not (0 <= c <= 1 and 0 <= n <= 1))
                        or (metric == 'test_logloss' and min(c, n) < 0)):
                    raise ValueError(f'Native/common metric identity failed: {key}/{objective}/{metric}')
            passed = result.get('native_128_diagnostic_passed')
            full_error = result.get('max_full_test_native_probability_difference', np.nan)
            if (passed not in [True, False] or passed != (ratio <= 1)
                    or bool(native_row.native_128_diagnostic_passed) != passed
                    or not np.isfinite(full_error) or full_error < 0
                    or not np.isclose(native_row.max_full_test_native_probability_difference, full_error, atol=1e-12, rtol=0)
                    or not np.isclose(native_row.max_native_mixed_tolerance_ratio, ratio, atol=1e-12, rtol=0)):
                raise ValueError('Native diagnostic flag or full-test error disagrees with its ledger')
            if not passed:
                native_failures.append({'dataset':key[0], 'fold':key[1], 'seed':key[2],
                    'family':key[3], 'objective':objective, 'max_probability_difference':native,
                    'max_mixed_tolerance_ratio':ratio})
            matched_passed = result.get('native_128_matched_diagnostic_passed')
            matched_error = result.get('max_native_128_matched_probability_difference', np.nan)
            matched_ratio = result.get('max_native_128_matched_mixed_tolerance_ratio', np.nan)
            matched_relative = result.get('max_native_128_matched_relative_probability_difference', np.nan)
            if (not np.isfinite([matched_error, matched_ratio, matched_relative]).all()
                    or min(matched_error, matched_ratio, matched_relative) < 0
                    or matched_passed not in [True, False] or matched_passed != (matched_ratio <= 1)
                    or bool(native_row.native_128_matched_diagnostic_passed) != matched_passed
                    or not np.isclose(native_row.max_native_128_matched_mixed_tolerance_ratio, matched_ratio, atol=1e-12, rtol=0)):
                raise ValueError('Matched-batch native diagnostic is invalid or differs from its CSV')
            if not matched_passed:
                matched_failures.append({'dataset':key[0], 'fold':key[1], 'seed':key[2],
                    'family':key[3], 'objective':objective, 'max_probability_difference':matched_error,
                    'max_mixed_tolerance_ratio':matched_ratio})
            matched_errors.append(matched_error); matched_ratios.append(matched_ratio)
            matched_relative_errors.append(matched_relative)
            full_native_errors.append(full_error)
            native_auc_errors.append(abs(metric_differences['test_auc']))
    for name, value in [('max_metric_absolute_error', max(metric_errors)),
                        ('max_native_probability_difference', max(native_errors)),
                        ('max_normalization_auc_absolute_difference', max(normalization_errors)),
                        ('max_native_mixed_tolerance_ratio', max(mixed_ratios)),
                        ('max_native_relative_probability_difference', max(relative_errors)),
                        ('max_full_test_native_probability_difference', max(full_native_errors)),
                        ('max_native_common_auc_absolute_difference', max(native_auc_errors)),
                        ('max_native_128_matched_probability_difference', max(matched_errors)),
                        ('max_native_128_matched_mixed_tolerance_ratio', max(matched_ratios)),
                        ('max_native_128_matched_relative_probability_difference', max(matched_relative_errors))]:
        if not np.isclose(completion.get(name, np.nan), value, atol=1e-15, rtol=0):
            raise ValueError('V1 verification aggregate differs from its ledger: '+name)
    if (completion.get('native_128_diagnostic_failures') != len(native_failures)
            or completion.get('native_128_all_passed') is not (len(native_failures) == 0)
            or completion.get('native_128_matched_diagnostic_failures') != len(matched_failures)
            or completion.get('native_128_matched_all_passed') is not (len(matched_failures) == 0)):
        raise ValueError('Native diagnostic failure aggregate differs from its ledger')
    return {'complete':True, 'expected_cells':210, 'verified_cells':210, 'verified_artifacts':630,
            'max_metric_absolute_error':max(metric_errors), 'max_native_probability_difference':max(native_errors),
            'max_normalization_auc_absolute_difference':max(normalization_errors),
            'max_native_mixed_tolerance_ratio':max(mixed_ratios),
            'max_native_relative_probability_difference':max(relative_errors),
            'native_128_diagnostic_failures':len(native_failures),
            'native_128_failure_details':native_failures,
            'native_128_all_passed':not native_failures,
            'native_128_matched_diagnostic_failures':len(matched_failures),
            'native_128_matched_failure_details':matched_failures,
            'native_128_matched_all_passed':not matched_failures,
            'max_native_128_matched_probability_difference':max(matched_errors),
            'max_native_128_matched_mixed_tolerance_ratio':max(matched_ratios),
            'max_native_128_matched_relative_probability_difference':max(matched_relative_errors),
            'max_full_test_native_probability_difference':max(full_native_errors),
            'max_native_common_auc_absolute_difference':max(native_auc_errors),
            'native_metrics_source':{'path':str(native_path), 'sha256':hashlib.sha256(native_payload).hexdigest()},
            'native_metrics_grid_audit':native_grid,
            'native_metrics':native_frame.to_dict(orient='records'),
            'metric_absolute_tolerance':2e-5,
            'native_probability_absolute_tolerance':5e-5,
            'native_probability_relative_tolerance':5e-4,
            'protocol_path':str(protocol_path), 'checks_path':str(ledger),
            'checks_sha256':hashlib.sha256(payload).hexdigest(), 'verification_protocol':verification,
            'scope':'All 210 conditions: saved-input and saved-artifact inference checks, without retraining. '
                    'Training replay was tested only in four prelaunch binary/multiclass v1 cases.'}


def summarize(joined):
    rows = []
    for family in FAMILIES:
        frame = joined[joined.family == family].set_index(['dataset', 'fold', 'seed']).sort_index()
        comparisons = {}
        for name, left, right in [('kl_minus_smoothing', 'test_auc_ce_kl', 'test_auc'),
                                  ('smoothing_minus_ce', 'test_auc', 'test_auc_ce')]:
            comparisons[name] = bootstrap_delta(frame[left]-frame[right], resamples=10000, seed=2027)
        dataset_values = frame.groupby(level='dataset').mean(numeric_only=True)
        rows.append({'family':family, 'label':LABELS[family], 'n_datasets':35, 'n_seed_cells':105,
                     'reference_scope':'original matched primary arms' if family.startswith('v1_') else 'fresh CE/CE+KL arms within this control run',
                     'historical_optimized_drift':{key:float((dataset_values['test_auc_'+key]-dataset_values['historical_'+key+'_auc']).mean()*100) for key in ['ce','ce_kl']},
                     'mean_smoothing_auc':float(dataset_values.test_auc.mean()),
                     'mean_ce_auc':float(dataset_values.test_auc_ce.mean()),
                     'mean_ce_kl_auc':float(dataset_values.test_auc_ce_kl.mean()),
                     'alpha':{'median_dataset_mean':float(dataset_values.alpha.median()),
                              'mean_dataset_mean':float(dataset_values.alpha.mean()),
                              'min_seed_cell':float(frame.alpha.min()), 'max_seed_cell':float(frame.alpha.max())},
                     'comparisons':comparisons,
                     'per_dataset':dataset_values[['test_auc', 'test_auc_ce', 'test_auc_ce_kl', 'alpha',
                                                   'teacher_mean_correct_probability', 'historical_ce_auc', 'historical_ce_kl_auc']].to_dict(orient='index')})
    return rows



def summarize_native_sensitivity(native, joined):
    """Compare both inference implementations on the same saved v1 contexts."""
    families = ['v1_feature', 'v1_embedding']
    keys = ['dataset', 'fold', 'seed', 'family', 'objective']
    expected = itertools.product(DATASETS35, [0], [41, 42, 43], families,
                                 ['ce', 'ce_kl', 'confidence_matched_ls'])
    grid = audit_grid(native, keys, expected)
    if not grid['complete']:
        raise ValueError('Native sensitivity requires the complete 630-cell inference grid')
    rows = []
    for family in families:
        frame = native[native.family == family].pivot(index=['dataset', 'fold', 'seed'],
                    columns='objective', values='test_auc').sort_index()
        common = joined[joined.family == family].set_index(['dataset', 'fold', 'seed']).sort_index()
        if not frame.index.equals(common.index):
            raise ValueError('Native and declared common inference do not have identical paired cells')
        for objective, column in [('ce', 'test_auc_ce'), ('ce_kl', 'test_auc_ce_kl'),
                                   ('confidence_matched_ls', 'test_auc')]:
            replay = native[(native.family == family) & (native.objective == objective)].set_index(
                ['dataset', 'fold', 'seed']).sort_index()
            if not np.allclose(replay.common_test_auc, common[column], atol=2e-5, rtol=0):
                raise ValueError('Replayed common-runtime AUC differs from declared primary/control metrics')
        dataset_means = frame.groupby(level='dataset').mean()
        comparisons = {}
        for name, left, right, common_left, common_right in [
            ('kl_minus_smoothing', 'ce_kl', 'confidence_matched_ls', 'test_auc_ce_kl', 'test_auc'),
            ('smoothing_minus_ce', 'confidence_matched_ls', 'ce', 'test_auc', 'test_auc_ce')]:
            n = bootstrap_delta(frame[left]-frame[right], resamples=10000, seed=2027)
            c = bootstrap_delta(common[common_left]-common[common_right], resamples=10000, seed=2027)
            def direction(interval):
                return 'above_zero' if interval[0] > 0 else ('below_zero' if interval[1] < 0 else 'includes_zero')
            comparisons[name] = {'native':n, 'common':c,
                'native_minus_common_mean_effect_points':n['mean_delta_points']-c['mean_delta_points'],
                'same_interval_direction':direction(n['ci95_points']) == direction(c['ci95_points'])}
        rows.append({'family':family, 'label':LABELS[family], 'n_datasets':35, 'n_seed_cells':105,
                     'native_mean_auc':dataset_means.mean().to_dict(), 'comparisons':comparisons,
                     'native_per_dataset':dataset_means.to_dict(orient='index')})
    return {'scope':'Full-test native inference in batches of 512 at temperature 0.8, using the same 630 saved v1 CE/CE+KL/LS contexts and uniform raw-FP32 scoring for all three objectives. '
                    'The primary comparison remains the declared common runtime; neither runtime is selected according to outcomes.',
            'grid_audit':grid, 'rows':rows,
            'max_individual_native_common_auc_difference':float((native.test_auc-native.common_test_auc).abs().max()),
            'all_four_interval_directions_unchanged':all(c['same_interval_direction'] for row in rows for c in row['comparisons'].values()),
            'max_absolute_mean_effect_difference_points':max(abs(c['native_minus_common_mean_effect_points']) for row in rows for c in row['comparisons'].values())}



def native_frame_for_convention(frame, convention):
    keys=['dataset','fold','seed','family','objective']
    rows=frame[frame.metric_convention==convention]
    common=rows[rows.runtime=='common'][keys+['test_auc','test_acc','test_logloss']].rename(
        columns={m:'common_'+m for m in ['test_auc','test_acc','test_logloss']})
    return rows[rows.runtime=='native'].merge(common,on=keys,validate='one_to_one')


def summarize_uniform_scoring(frame):
    rows=[]
    for family in ['v1_feature','v1_embedding']:
        comparisons={}
        for runtime in ['common','native']:
            values=frame[(frame.family==family)&(frame.runtime==runtime)].pivot(
                index=['dataset','fold','seed'],columns=['metric_convention','objective'],values='test_auc').sort_index()
            for name,left,right in [('kl_minus_smoothing','ce_kl','confidence_matched_ls'),
                                    ('smoothing_minus_ce','confidence_matched_ls','ce')]:
                pair={convention:bootstrap_delta(values[(convention,left)]-values[(convention,right)],resamples=10000,seed=2027)
                      for convention in ['raw_fp32','modern_normalized']}
                def direction(c):
                    lo,hi=c['ci95_points']
                    return 'above_zero' if lo>0 else ('below_zero' if hi<0 else 'includes_zero')
                pair['same_interval_direction']=direction(pair['raw_fp32'])==direction(pair['modern_normalized'])
                pair['normalized_minus_raw_mean_effect_points']=pair['modern_normalized']['mean_delta_points']-pair['raw_fp32']['mean_delta_points']
                comparisons[runtime+'/'+name]=pair
        rows.append({'family':family,'label':LABELS[family],'comparisons':comparisons})
    all_values=frame.pivot(index=['dataset','fold','seed','family','objective','runtime'],
                           columns='metric_convention',values='test_auc')
    return {'scope':'Uniform raw-FP32 versus uniform clipping/float64 renormalization across CE, CE+KL and LS, with both common and native inference retained. '
                    'The primary v1 convention is the original matched raw-FP32 convention; the mixed per-objective harness scores are diagnostic only.',
            'rows':rows,'max_individual_auc_convention_difference':float((all_values.raw_fp32-all_values.modern_normalized).abs().max()),
            'all_common_interval_directions_unchanged':all(c['same_interval_direction'] for row in rows for name,c in row['comparisons'].items() if name.startswith('common/')),
            'all_native_interval_directions_unchanged':all(c['same_interval_direction'] for row in rows for name,c in row['comparisons'].items() if name.startswith('native/')),
            'max_absolute_mean_effect_difference_points':max(abs(c['normalized_minus_raw_mean_effect_points']) for row in rows for c in row['comparisons'].values())}


def analyze(path):
    path = resolve(path)
    if 'smoke' in str(path).lower():
        raise ValueError('Smoke paths cannot enter the primary control report')
    protocol = json.loads((path.parent/'protocol.json').read_text())
    validate_protocol(protocol)
    pid = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    payload = path.read_bytes() if path.exists() else None
    result = {'status':'pending', 'expected_cells':840, 'expected_control_cells':420, 'expected_fresh_reference_cells':420, 'protocol_id':pid, 'protocol':protocol,
              'source':{'path':str(path), 'sha256':hashlib.sha256(payload).hexdigest()} if payload is not None else {'path':str(path)},
              'rows':[], 'statistical_protocol':'Pair dataset/fold/seed cells; average seeds within datasets; '
                  '10,000 percentile bootstrap resamples of 35 datasets, seed 2027, unadjusted intervals.'}
    raw = pd.read_csv(io.BytesIO(payload)) if payload is not None else pd.DataFrame()
    expected = [(name, 0, seed, family, objective)
                for name, seed, family in itertools.product(DATASETS35, [41, 42, 43], FAMILIES)
                for objective in (['confidence_matched_ls'] if family.startswith('v1_') else ['ce', 'ce_kl', 'confidence_matched_ls'])]
    result['grid_audit'] = audit_grid(raw, ['dataset', 'fold', 'seed', 'family', 'objective'], expected)
    if not raw.empty and set(raw.protocol_id) != {pid}:
        raise ValueError('CSV rows disagree with the selected smoothing protocol')
    if not result['grid_audit']['complete']:
        result['reason'] = 'The exact complete 840-record grid (420 LS plus 420 fresh modern references) is required before scientific comparisons.'
        return result
    validate_control_values(raw)
    baselines = protocol['baseline_sources']
    if set(baselines) != {'modern', 'matched'}:
        raise ValueError('Expected exactly two original primary sources')
    for record in baselines.values():
        if sha(resolve(record['path'])) != record['sha256']:
            raise ValueError('Original primary CSV changed from the locked control source')
    modern, matched, sources = validate_inputs(resolve(baselines['modern']['path']), resolve(baselines['matched']['path']))
    mid = hashlib.sha256(json.dumps(sources['matched']['metadata'], sort_keys=True).encode()).hexdigest()[:16]
    joined = pair_references(raw, modern, matched, mid, pid)
    result['primary_sources'] = sources
    result['v1_artifact_verification'] = v1_verification_audit(
        path.parent, raw, pid, result['source']['sha256'], baselines['matched'])
    if not result['v1_artifact_verification']['complete']:
        result['reason'] = result['v1_artifact_verification']['reason']
        return result
    result['uniform_rescoring'] = audit_uniform_rescoring(path.parent, pid, result['source']['sha256'],
        baselines['matched'], raw, matched)
    if not result['uniform_rescoring']['complete']:
        result['reason'] = result['uniform_rescoring']['reason']
        return result
    result['original_mixed_convention_harness_diagnostic'] = [row for row in summarize(joined) if row['family'].startswith('v1_')]
    uniform_frame = pd.DataFrame(result['uniform_rescoring']['metrics'])
    joined = corrected_primary_v1(joined, uniform_frame)
    result['artifact_audit'] = artifact_audit(raw[raw.objective == 'confidence_matched_ls'], path.parent)
    if not result['artifact_audit']['complete']:
        result['reason'] = 'All control objective checks and artifacts must be present.'
        return result
    result['analysis_source_sha256'] = {name:sha(ROOT/name) for name in [
        'analyze_label_smoothing_revision.py', 'dataset_statistics.py',
        'quality_result_validation.py', 'analyze_review_revision.py', 'teacher_uniform_rescoring_analysis.py']}
    result['rows'] = summarize(joined)
    result['native_sensitivity'] = summarize_native_sensitivity(
        native_frame_for_convention(uniform_frame, 'raw_fp32'), joined)
    result['uniform_scoring_sensitivity'] = summarize_uniform_scoring(uniform_frame)
    result['status'] = 'complete'
    result['observed_cells'] = len(raw)
    return result


def signed(value):
    # Keep a tiny nonzero CI endpoint visibly nonzero after rounding.
    return f'{value:+.2f}' if round(value, 2) != 0 or value == 0 else f'{value:+.2g}'


def effect(c, tex=False):
    mean = signed(c['mean_delta_points'])
    low, high = [signed(v) for v in c['ci95_points']]
    return f'${mean}\\;[{low},{high}]$' if tex else f'{mean} [{low}, {high}]'


def markdown(report):
    lines = ['# Teacher-confidence-matched smoothing control', '',
             f"Status: **{report['status']}**; planned records: 840 (420 LS, 420 fresh modern references); observed complete-grid cells: "
             f"{report['grid_audit']['observed_cells']}.", '',
             f"Explicit source: `{report['source']['path']}`; protocol `{report['protocol_id']}`.", '']
    if report['status'] != 'complete':
        return '\n'.join(lines+[report['reason'], ''])
    lines += ['Each family has 35 datasets and three paired seeds on official fold 0. '
              'Original pools, preprocessing, initializations, minibatches, learning rates and 100-step '
              'optimization schedules are preserved. The matched TabPFN v1 arms use their original 85% '
              'learning pools and saved original CE/CE+KL arms; modern arms use their full outer training pools '
              'with fresh CE/CE+KL/LS triplets from this follow-up run. Original modern optimized scores '
              'are retained only as diagnostic drift and never paired against LS. Raw means are not pooled '
              'across these protocols. V1 primary scores use uniform raw-FP32 rescoring of all saved CE/CE+KL/LS contexts. '
              'The original 840-row harness applied clipping/float64 renormalization to v1 LS only; its mixed-convention '
              'values remain immutable diagnostics and are not the primary v1 estimates. Modern triplets already use one '
              'uniform convention and are unchanged.', '',
              'The smoothing coefficient is computed for each dataset/seed/family as '
              '`alpha = 0.5 * mean_training_OOF(1 - q_y) / (1 - 1/C)`. The loss is '
              '`2 * CE((1-alpha)*onehot + alpha/C, p)`, matching the average correct-target mass and '
              'overall loss scale of CE+KL with lambda=1. The control retains one aggregate OOF '
              'confidence statistic; it is not teacher-free. It removes example-specific teacher '
              'confidence and non-target class structure, and does not match every property of the '
              'teacher distribution (for example, entropy). The smoothing-control-minus-CE contrast also '
              'changes the loss scale from 1x to 2x; Adam, clipping and numerical rounding need not be '
              'perfectly scale invariant, so that contrast does not isolate smoothing alone.', '',
              '| Family/space | CE AUC | Smoothing AUC | CE+KL AUC | KL minus smoothing, points [95% CI] | Smoothing minus CE, points [95% CI] |',
              '|---|---:|---:|---:|---:|---:|']
    for row in report['rows']:
        lines.append(f"| {row['label']} | {row['mean_ce_auc']:.4f} | {row['mean_smoothing_auc']:.4f} | "
                     f"{row['mean_ce_kl_auc']:.4f} | {effect(row['comparisons']['kl_minus_smoothing'])} | "
                     f"{effect(row['comparisons']['smoothing_minus_ce'])} |")
    lines += ['', report['statistical_protocol'],
              'Intervals spanning zero are not evidence of equivalence. These are fixed-recipe '
              'contrasts against one declared smoothing rule, not a search over smoothing strategies. '
              'No timing or serving advantage is inferred from these quality-only runs.', '',
              '| Family/space | Mean alpha across datasets | Median dataset-mean alpha | Seed-cell alpha range |',
              '|---|---:|---:|---:|']
    for row in report['rows']:
        a = row['alpha']
        lines.append(f"| {row['label']} | {a['mean_dataset_mean']:.5f} | {a['median_dataset_mean']:.5f} | "
                     f"[{a['min_seed_cell']:.5f}, {a['max_seed_cell']:.5f}] |")
    v = report['v1_artifact_verification']
    lines += ['', f"All {v['verified_cells']} v1 conditions pass saved-input identity and common-runtime "
              f"metric replay for {v['verified_artifacts']} original CE/CE+KL and new LS contexts. "
              f"Maximum saved-score error is {v['max_metric_absolute_error']:.8g}, with the unchanged "
              "absolute tolerance 2e-5. The original native/common mixed probability criterion is "
              "`abs(native-common) <= 5e-5 + 5e-4*abs(common)`. All native diagnostic failures are "
              "retained below; they are distinct from the saved-score integrity checks. "
              "The initial absolute-only and subsequent interrupted verifier attempts are preserved; "
              "experimental artifacts and recorded scores are unchanged.", v['scope'], '']
    lines += native_markdown(report)
    lines += uniform_scoring_markdown(report)
    a = report['artifact_audit']
    lines += ['', f"All {a['verified_artifact_cells']} control cells include objective-gradient checks; "
              f"all {a['verified_new_context_artifacts']} newly saved contexts pass CPU identity, shape and finite-value checks. "
              f"Maximum gradient difference: {a['max_objective_gradient_difference']:.8g}. "
              f"Objective-gradient diagnostic precision: {', '.join(a['objective_gradient_diagnostic_precision'])}. "
              f"Primary CE+KL replay checks were recorded for {a['primary_replay_cells']} cells in this primary control ledger; "
              "separate smoke replay evidence is listed in the locked protocol.", '',
              'Per-dataset means, deltas, win fractions, alpha values, and source fingerprints are in the JSON report.', '']
    return '\n'.join(lines)



def native_markdown(report):
    sensitivity = report['native_sensitivity']
    v = report['v1_artifact_verification']
    lines = ['## Native-inference sensitivity', '', sensitivity['scope'], '',
             '| Space | Contrast | Declared common runtime, points [95% CI] | Full-test native runtime, points [95% CI] |',
             '|---|---|---:|---:|']
    for row in sensitivity['rows']:
        for name, label in [('kl_minus_smoothing', 'CE+KL minus smoothing'),
                            ('smoothing_minus_ce', 'Smoothing minus CE')]:
            c = row['comparisons'][name]
            lines.append(f"| {row['label']} | {label} | {effect(c['common'])} | {effect(c['native'])} |")
    lines += ['', '| Space | Native CE AUC | Native smoothing AUC | Native CE+KL AUC |',
              '|---|---:|---:|---:|']
    for row in sensitivity['rows']:
        m=row['native_mean_auc']
        lines.append(f"| {row['label']} | {m['ce']:.8f} | {m['confidence_matched_ls']:.8f} | {m['ce_kl']:.8f} |")
    lines += ['', f"All four interval directions unchanged: {sensitivity['all_four_interval_directions_unchanged']}. "
              f"Largest absolute change in a mean paired effect: {sensitivity['max_absolute_mean_effect_difference_points']:.8g} AUC points. "
              f"Maximum individual-artifact AUC difference between native and common inference: "
              f"{100*sensitivity['max_individual_native_common_auc_difference']:.8g} points; maximum full-test probability difference: "
              f"{v['max_full_test_native_probability_difference']:.8g}.", '',
              f"The first128-native versus common-serving512-prefix diagnostic fails on {v['native_128_diagnostic_failures']}/630 artifacts "
              f"(maximum error/tolerance ratio {v['max_native_mixed_tolerance_ratio']:.8g}). "
              f"The matched first128-native/common128 diagnostic fails on {v['native_128_matched_diagnostic_failures']}/630 "
              f"(maximum ratio {v['max_native_128_matched_mixed_tolerance_ratio']:.8g}). "
              "Both use the same fixed mixed tolerance; neither failed diagnostic was removed or converted into a pass. "
              "Full-test native metrics, including all affected artifacts, use batches of 512. These checks do not establish "
              "bitwise equality or tolerance agreement for arbitrary query batches.", '',
              '| Diagnostic | Dataset | Seed | Space | Objective | Max absolute probability difference | Max error/tolerance ratio |',
              '|---|---|---:|---|---|---:|---:|']
    for label, field in [('native128/common512-prefix', 'native_128_failure_details'),
                         ('native128/common128', 'native_128_matched_failure_details')]:
        for failure in v[field]:
            lines.append(f"| {label} | {failure['dataset']} | {failure['seed']} | {failure['family']} | {failure['objective']} | "
                         f"{failure['max_probability_difference']:.8g} | {failure['max_mixed_tolerance_ratio']:.8g} |")
    return lines+['']


def paper_text(report):
    if report['status'] != 'complete':
        raise ValueError('Paper control table is blocked until all 840 records and 420 condition checks complete')
    lines = [r'% Generated by analyze_label_smoothing_revision.py from the complete locked control.',
             r'\begin{table}[t]', r'\centering\small',
             r'\caption{Teacher-confidence-matched uniform smoothing (LS): 35 datasets and three seeds per row, $K=512$, 100 steps. Differences are AUC points with unadjusted 95\% paired dataset-bootstrap intervals. TabPFN~v1 uses uniform raw-FP32 scoring of saved matched contexts; modern rows compare fresh CE/CE+KL/LS triplets.}',
             r'\label{tab:teacher-control}', r'\setlength{\tabcolsep}{4pt}',
             r'\begin{tabular}{@{}lrrr@{}}', r'\toprule',
             r'Backbone / space & LS AUC & KL--LS [95\% CI] & LS--CE [95\% CI] \\', r'\midrule']
    for row in report['rows']:
        name = row['label'].replace('TabPFN v1', r'TabPFN\,v1')
        lines.append(' & '.join([name, f"{row['mean_smoothing_auc']:.4f}",
            effect(row['comparisons']['kl_minus_smoothing'], True),
            effect(row['comparisons']['smoothing_minus_ce'], True)])+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    if all(row['comparisons']['kl_minus_smoothing']['ci95_points'][0] > 0 for row in report['rows']):
        lines.append(r'CE+KL exceeds confidence-matched uniform smoothing in all four settings, with every '
                     r'95\% dataset-bootstrap interval above zero (Table~\ref{tab:teacher-control}). '
                     r'This supports a benefit from teacher targets beyond the fixed uniform-softening rule tested here.')
    else:
        lines.append(r'Table~\ref{tab:teacher-control} compares CE+KL with confidence-matched uniform smoothing '
                     r'in all four settings; intervals spanning zero do not establish equivalence.')
    lines.append(r'The control retains one aggregate OOF confidence statistic per dataset and seed, matches '
                 r'average correct-target mass and loss scale, and does not match teacher-target entropy. '
                 r'These comparisons therefore do not isolate a unique mechanism or compare every smoothing alternative. '
                 r'Modern CE and CE+KL references are fitted anew alongside smoothing because BF16 optimization replays '
                 r'vary; their means belong to this follow-up protocol. The smoothing-minus-CE comparison also changes '
                 r'loss scale from one to two, so it does not isolate smoothing alone. '
                 r'Appendix~\ref{app:teacher-per-dataset} reports uniform-scoring and native-inference sensitivity, '
                 r'including retained numerical diagnostic failures.')
    return '\n'.join(lines)+'\n'



def paper_dataset_text(report):
    """Render only complete within-protocol, three-seed dataset effects."""
    if report['status'] != 'complete':
        raise ValueError('Per-dataset control table requires complete analysis and verification')
    by_family = {row['family']: row for row in report['rows']}
    if len(report['rows']) != 4 or set(by_family) != set(FAMILIES):
        raise ValueError('Per-dataset table requires exactly the four declared families')
    for row in by_family.values():
        if set(row['per_dataset']) != set(DATASETS35):
            raise ValueError('Per-dataset table requires the complete 35-dataset cohort')
    lines = [r'% Generated by analyze_label_smoothing_revision.py from the complete locked control.',
             r'\section{Per-dataset teacher-control effects}',
             r'\label{app:teacher-per-dataset}',
             r'\begin{table}[htbp]', r'\centering\small',
             r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.04}',
             r'\caption{CE+KL minus confidence-matched smoothing in AUC points; positive values favor CE+KL. Each dataset entry averages three paired seeds on official fold~0. TabPFN~v1 uses the original matched 85\% learning pool and saved CE+KL references, with uniform raw-FP32 scoring of both objectives; modern backbones use fresh full-pool CE/CE+KL/smoothing triplets. Columns describe distinct within-protocol contrasts. The final row weights all 35 datasets equally.}',
             r'\label{tab:teacher-per-dataset}', r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
             r'Dataset & V1 feature & V1 embedding & TabDPT & TabICLv2 \\', r'\midrule']
    for name in DATASETS35:
        values = []
        for family in FAMILIES:
            d = by_family[family]['per_dataset'][name]
            value = 100 * (d['test_auc_ce_kl'] - d['test_auc'])
            if not np.isfinite(value):
                raise ValueError('Nonfinite per-dataset control effect')
            values.append(signed(value))
        lines.append(' & '.join([dataset_label(name)] + values) + r' \\')
    lines += [r'\midrule', ' & '.join(['Mean (35 datasets)'] + [
        signed(by_family[f]['comparisons']['kl_minus_smoothing']['mean_delta_points'])
        for f in FAMILIES]) + r' \\', r'\bottomrule', r'\end{tabular}', r'\end{table}']
    lines += paper_native_sensitivity(report)
    lines += paper_uniform_scoring_sensitivity(report)
    return '\n'.join(lines) + '\n'



def paper_native_sensitivity(report):
    sensitivity = report['native_sensitivity']
    v = report['v1_artifact_verification']
    lines = [r'\paragraph{Inference implementation sensitivity.}',
             r'We evaluate all 630 saved TabPFN~v1 CE, CE+KL and smoothing contexts with full-test native inference '
             r'in batches of 512 at temperature 0.8, using raw-FP32 scoring uniformly across all objectives. '
             r'Table~\ref{tab:teacher-native-sensitivity} reports both implementations on the same contexts; '
             r'the main table retains the declared common runtime. '
             f"The maximum individual-context AUC difference is {100*sensitivity['max_individual_native_common_auc_difference']:.6f} points, "
             f"and the maximum full-test probability difference is {v['max_full_test_native_probability_difference']:.6g}. ",
             r'\begin{table}[htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
             r'\caption{TabPFN~v1 teacher-control sensitivity to inference implementation: paired AUC-point differences '
             r'and unadjusted 95\% dataset-bootstrap intervals, with 35 datasets and three seeds. '
             r'CE+KL--LS is the matched-loss-scale contrast; LS--CE additionally changes loss scale.}',
             r'\label{tab:teacher-native-sensitivity}', r'\begin{tabular}{@{}llrr@{}}', r'\toprule',
             r'Space & Contrast & Common runtime & Full-test native \\', r'\midrule']
    for row in sensitivity['rows']:
        for name, label in [('kl_minus_smoothing', 'CE+KL--LS'), ('smoothing_minus_ce', 'LS--CE')]:
            c=row['comparisons'][name]
            lines.append(' & '.join([row['family'].removeprefix('v1_'), label,
                         effect(c['common'], True), effect(c['native'], True)])+r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}',
              r'We retain the original mixed probability diagnostic criterion, '
              r'$|p_{\rm native}-p_{\rm common}|\leq 5\!\times\!10^{-5}+5\!\times\!10^{-4}|p_{\rm common}|$. '
              f"The first-128-native versus common-serving-512-prefix diagnostic fails on {v['native_128_diagnostic_failures']}/630 contexts; "
              f"the matched first-128-query diagnostic fails on {v['native_128_matched_diagnostic_failures']}/630. "
              r'All failed contexts remain in the full-test native sensitivity analysis. Saved common-runtime metrics '
              r'and input identities pass their unchanged checks; these native diagnostics do not establish equality '
              r'for arbitrary query batch sizes.']
    for label, field in [('128 versus serving prefix', 'native_128_failure_details'),
                         ('matched 128 queries', 'native_128_matched_failure_details')]:
        for failure in v[field]:
            lines.append(r'Failure ('+label+'): '+tex_escape(failure['dataset'])+', seed '+str(failure['seed'])+', '
                +tex_escape(failure['family'].removeprefix('v1_'))+' '+tex_escape(failure['objective'])
                +f", maximum absolute probability error {failure['max_probability_difference']:.6g}, "
                +f"maximum error/tolerance ratio {failure['max_mixed_tolerance_ratio']:.4f}.")
    return lines



def uniform_scoring_markdown(report):
    u=report['uniform_scoring_sensitivity']
    audit=report['uniform_rescoring']
    lines=['## Uniform metric-convention sensitivity','',u['scope'], '',
        f"All {audit['verified_probability_archives']} hashed probability archives were independently rescored on CPU under both conventions and both runtimes (2520 metric rows); maximum metric recomputation error {audit['max_cpu_recomputed_metric_error']:.8g}.", '',
        '| Space | Runtime | Contrast | Uniform raw, points [95% CI] | Uniform normalized, points [95% CI] |',
        '|---|---|---|---:|---:|']
    for row in u['rows']:
        for name,c in row['comparisons'].items():
            runtime,contrast=name.split('/')
            label='CE+KL minus smoothing' if contrast=='kl_minus_smoothing' else 'Smoothing minus CE'
            lines.append(f"| {row['label']} | {runtime} | {label} | {effect(c['raw_fp32'])} | {effect(c['modern_normalized'])} |")
    lines += ['',f"All four common-runtime interval directions unchanged: {u['all_common_interval_directions_unchanged']}; "
              f"all four native-runtime interval directions unchanged: {u['all_native_interval_directions_unchanged']}. "
              f"Maximum individual-artifact AUC shift across conventions: {100*u['max_individual_auc_convention_difference']:.8g} points; "
              f"largest absolute shift in a mean paired effect across conventions: {u['max_absolute_mean_effect_difference_points']:.8g} points. "
              "Both uniform conventions are reported, without choosing the more favorable result. Raw-FP32 is primary because it preserves the original matched baseline convention.",'']
    return lines


def paper_uniform_scoring_sensitivity(report):
    u=report['uniform_scoring_sensitivity']
    audit=report['uniform_rescoring']
    lines=[r'\paragraph{Uniform scoring conventions.}',
           r'The original control harness normalized v1 smoothing probabilities in float64 while retaining the matched '
           r'CE/CE+KL raw-FP32 scores. We correct this mismatch by uniformly scoring all three objectives with the '
           r'original raw-FP32 convention; the original CSV remains unchanged. We also score all 630 contexts under '
           r'uniform clipping and float64 renormalization, with both inference implementations. All 2520 metric rows '
           r'are recomputed on CPU from hashed saved probabilities. '
           f"The largest individual-context AUC shift across conventions is {100*u['max_individual_auc_convention_difference']:.6f} points. ",
           r'\begin{table}[htbp]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
           r'\caption{Uniform metric-convention sensitivity of the four v1 paired contrasts under common inference: '
           r'AUC points and unadjusted 95\% dataset-bootstrap intervals, 35 datasets and three seeds. '
           r'Both conventions apply identically to CE, CE+KL and LS. Full native results are also retained in the analysis report.}',
           r'\label{tab:teacher-scoring-sensitivity}',r'\begin{tabular}{@{}llrr@{}}',r'\toprule',
           r'Space & Contrast & Uniform raw FP32 & Uniform normalized \\',r'\midrule']
    for row in u['rows']:
        for name,label in [('kl_minus_smoothing','CE+KL--LS'),('smoothing_minus_ce','LS--CE')]:
            c=row['comparisons']['common/'+name]
            lines.append(' & '.join([row['family'].removeprefix('v1_'),label,effect(c['raw_fp32'],True),effect(c['modern_normalized'],True)])+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=ROOT/'results/review_revision/teacher_control_analysis')
    p.add_argument('--paper-output', type=Path, default=None, help='Optional LaTeX summary export')
    p.add_argument('--paper-dataset-output', type=Path, default=None, help='Optional LaTeX dataset-table export')
    args = p.parse_args()
    report = analyze(args.control)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir/'teacher_control_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    (args.output_dir/'teacher_control_summary.md').write_text(markdown(report))
    if report['status'] == 'complete' and args.paper_output is not None:
        args.paper_output.parent.mkdir(parents=True, exist_ok=True)
        args.paper_output.write_text(paper_text(report))
    if report['status'] == 'complete' and args.paper_dataset_output is not None:
        args.paper_dataset_output.parent.mkdir(parents=True, exist_ok=True)
        args.paper_dataset_output.write_text(paper_dataset_text(report))
    print(json.dumps({'status':report['status'], 'grid_audit':report['grid_audit'],
                      'report':str(args.output_dir/'teacher_control_summary.md')}, indent=2))


if __name__ == '__main__':
    main()
