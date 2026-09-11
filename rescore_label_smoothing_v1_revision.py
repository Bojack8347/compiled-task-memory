#!/usr/bin/env python3
"""Uniformly score saved v1 contexts and retain both runtime probabilities."""
from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import benchmark_label_smoothing_revision as control


def main():
    torch.set_num_threads(4)
    source_dir = control.BASE / 'label_smoothing/3439f509f6466f63'
    source_csv = source_dir / 'results.csv'
    source = pd.read_csv(source_csv)
    metadata = json.loads((source_dir / 'protocol.json').read_text())
    pid = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:16]
    assert len(source) == 840 and set(source.protocol_id) == {pid}
    rows = source[source.family.isin(['v1_feature', 'v1_embedding'])]
    assert len(rows) == 210
    verification_dir = source_dir / 'v1_artifact_verification'
    verification = json.loads((verification_dir / 'completion.json').read_text())
    assert verification['all_passed'] and verification['verified_artifacts'] == 630
    output = source_dir / 'v1_uniform_rescoring'
    output.mkdir(parents=True, exist_ok=True)
    protocol = {
        'version': 'v1_uniform_metric_rescoring_v1',
        'control_protocol_id': pid,
        'control_csv_sha256': control.sha(source_csv),
        'primary_csv_sha256': control.sha(control.MATCHED / 'results.csv'),
        'v1_artifact_verification_completion_sha256': control.sha(verification_dir / 'completion.json'),
        'source_sha256': {Path(__file__).name: control.sha(Path(__file__)), **metadata['source_sha256']},
        'expected_conditions': 210, 'expected_artifacts': 630, 'expected_metric_rows': 2520,
        'objectives': ['ce', 'ce_kl', 'confidence_matched_ls'],
        'runtimes': ['common', 'native'],
        'metric_conventions': ['raw_fp32', 'modern_normalized'],
        'primary_v1_runtime': 'common', 'primary_v1_metric_convention': 'raw_fp32',
        'primary_modern_convention': 'unchanged modern_normalized within fresh controls',
        'batch_size': 512, 'temperature': .8, 'saved_score_absolute_tolerance': 2e-5,
        'raw_fp32_definition': 'Unmodified float32 softmax probabilities passed to frozen predictive_metrics.',
        'modern_normalized_definition': 'Frozen benchmark_clean_revision.probabilities (clipping plus float64 normalization) before the same predictive_metrics.',
        'probability_keys': ['common_raw', 'native_raw', 'y_test'],
        'scope': 'Uniform rescoring and probability preservation only; no fitting, source-score replacement, threshold tuning or runtime selection.',
    }
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2) + '\n')
    ledger = output / 'artifacts.jsonl'
    checked = [] if not ledger.exists() else [json.loads(line) for line in ledger.read_text().splitlines()]
    done = {(r['dataset'], r['seed'], r['family'], r['objective']) for r in checked}
    assert len(done) == len(checked)
    _, checkpoint, _ = control.validate_sources()
    runtime = control.FrozenTuneTablesRuntime(checkpoint, 'cuda')
    bundles = control.build_tabarena_datasets(subset=sorted(rows.dataset.unique()), fold=0, max_train=16000, verbose=False)
    original = pd.read_csv(control.MATCHED / 'results.csv')
    for (name, seed), group in rows.groupby(['dataset', 'seed'], sort=True):
        cell = control.v1_cell(runtime, bundles[name], name, int(seed), 100)
        initial_labels = cell['y'][torch.as_tensor(cell['init'], device=runtime.device)]
        for row in group.itertuples(index=False):
            artifact_dir = control.ROOT / row.artifact_directory
            assert json.loads((artifact_dir / 'fingerprints.json').read_text()) == cell['fingerprints']
            space = row.family.removeprefix('v1_')
            for objective in protocol['objectives']:
                key = (name, int(seed), row.family, objective)
                if key in done:
                    continue
                if objective == 'confidence_matched_ls':
                    context_path = artifact_dir / 'context.pt'
                    reference = row._asdict()
                    reference_convention = 'modern_normalized'
                else:
                    context_path = cell['source'] / (space + '_' + objective + '_K512.pt')
                    reference = original[(original.dataset == name) & (original.seed == seed)
                                         & (original.arm == space + '_' + objective)].iloc[0].to_dict()
                    reference_convention = 'raw_fp32'
                saved = torch.load(context_path, map_location='cpu', weights_only=True)
                values = saved['values'].to(runtime.device)
                labels = saved['labels'].to(runtime.device)
                torch.testing.assert_close(labels, initial_labels, atol=0, rtol=0)
                with torch.no_grad():
                    common = runtime.predict(values, labels, cell['queries'], cell['teacher'].shape[1], space)
                    native_fn = runtime.forward_native_features if space == 'feature' else runtime.forward_native_tokens
                    native = torch.cat([(native_fn(values, labels, batch, cell['teacher'].shape[1]) / .8).softmax(-1)
                                        for batch in cell['queries'].split(512)])
                common_raw = common.cpu().numpy()
                native_raw = native.cpu().numpy()
                y_test = np.asarray(cell['test_y'])
                assert common_raw.dtype == native_raw.dtype == np.float32
                assert common_raw.shape == native_raw.shape == (len(y_test), cell['teacher'].shape[1])
                assert np.isfinite(common_raw).all() and np.isfinite(native_raw).all()
                npz_path = output / 'probabilities' / name / str(seed) / row.family / (objective + '.npz')
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(npz_path, common_raw=common_raw, native_raw=native_raw, y_test=y_test)
                npz_sha = control.sha(npz_path)
                metric_rows = []
                errors = None
                for runtime_name, raw in [('common', common_raw), ('native', native_raw)]:
                    for convention in protocol['metric_conventions']:
                        probabilities = raw if convention == 'raw_fp32' else control.modern.probabilities(raw)
                        acc, auc, ll = control.modern.predictive_metrics(y_test, probabilities)
                        metrics = {'test_auc': auc, 'test_acc': acc, 'test_logloss': ll}
                        assert all(np.isfinite(v) for v in metrics.values())
                        if runtime_name == 'common' and convention == reference_convention:
                            errors = {k: abs(v - float(reference[k])) for k, v in metrics.items()}
                            assert max(errors.values()) <= protocol['saved_score_absolute_tolerance'], (key, errors)
                        metric_rows.append({'control_protocol_id': pid, 'dataset': name, 'fold': 0,
                            'seed': int(seed), 'family': row.family, 'objective': objective,
                            'runtime': runtime_name, 'metric_convention': convention, **metrics,
                            'n_test': len(y_test), 'n_classes': common_raw.shape[1],
                            'probabilities_path': str(npz_path.relative_to(control.ROOT)),
                            'probabilities_sha256': npz_sha})
                assert errors is not None
                record = {'control_protocol_id': pid, 'dataset': name, 'fold': 0, 'seed': int(seed),
                    'family': row.family, 'objective': objective, 'input_identity_passed': True,
                    'fixed_labels_identical': True, 'context_path': str(context_path.relative_to(control.ROOT)),
                    'context_sha256': control.sha(context_path), 'probabilities_path': str(npz_path.relative_to(control.ROOT)),
                    'probabilities_sha256': npz_sha, 'reference_metric_convention': reference_convention,
                    'saved_score_absolute_errors': errors, 'metrics': metric_rows, 'passed': True}
                with ledger.open('a') as handle:
                    handle.write(json.dumps(record) + '\n'); handle.flush(); os.fsync(handle.fileno())
                checked.append(record); done.add(key)
                del values, labels, common, native
            print(f'PASS {name}/s{seed}/{row.family}', flush=True)
        del cell
        gc.collect(); torch.cuda.empty_cache()
    assert len(done) == 630
    table = pd.DataFrame([metric for record in checked for metric in record['metrics']])
    keys = ['dataset', 'fold', 'seed', 'family', 'objective', 'runtime', 'metric_convention']
    assert len(table) == 2520 and not table.duplicated(keys).any()
    metric_path = output / 'metrics.csv'
    table.to_csv(metric_path, index=False)
    completion = {'status': 'complete', 'control_protocol_id': pid, 'verified_artifacts': len(done),
        'metric_rows': len(table), 'all_passed': all(r['passed'] for r in checked),
        'max_saved_score_absolute_error': max(max(r['saved_score_absolute_errors'].values()) for r in checked),
        'metrics_csv_sha256': control.sha(metric_path), 'artifacts_jsonl_sha256': control.sha(ledger),
        'protocol_sha256': control.sha(protocol_path), 'scope': protocol['scope']}
    (output / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')
    print(json.dumps(completion, indent=2), flush=True)


if __name__ == '__main__':
    main()
