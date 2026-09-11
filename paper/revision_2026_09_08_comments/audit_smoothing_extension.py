"""Independent CPU audit of the completed LS sweep, predictions, and contrasts.

Run with CUDA_VISIBLE_DEVICES='' .venv/bin/python <this file> RUN_DIRECTORY.
This does not import the experiment's runner, analyzer, or bootstrap function.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import json
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row['dataset'], int(row['seed']), float(row['learning_rate']), int(row['steps'])


def binary_auc(y, scores):
    positive = np.asarray(y, dtype=bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    assert n1 and n0
    ranks = rankdata(scores, method='average')
    return float((ranks[positive].sum(dtype=np.float64) - n1*(n1+1)/2) / (n1*n0))


def auc(y, probabilities):
    classes = probabilities.shape[1]
    if classes == 2:
        return binary_auc(y == 1, probabilities[:, 1])
    return float(np.mean([binary_auc(y == c, probabilities[:, c]) for c in range(classes)]))


def selected(rows, shared=False):
    out = {}
    for row in sorted(rows, key=key):
        if shared and key(row)[2:] != (.03, 100):
            continue
        pair = key(row)[:2]
        if pair not in out or (not shared and float(row['val_auc']) > float(out[pair]['val_auc'])):
            out[pair] = row
    return out


def contrast(first, second, datasets):
    values = np.array([100*np.mean([
        float(first[(name, seed)]['test_auc']) - float(second[(name, seed)]['test_auc'])
        for seed in [41, 42, 43]]) for name in datasets])
    rng = np.random.default_rng(2027)
    boot = values[rng.integers(0, len(values), size=(10000, len(values)))].mean(axis=1)
    return dict(mean_auc_points=float(values.mean()),
                ci95_auc_points=np.quantile(boot, [.025, .975]).tolist(),
                dataset_wins=int((values > 0).sum()),
                per_dataset_auc_points=dict(zip(datasets, values.tolist())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--partial', action='store_true', help='Audit committed predictions without making a final comparison')
    args = parser.parse_args()
    run = args.run_dir.resolve()
    protocol = json.loads((run/'protocol.json').read_text())
    assert hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16] == run.name
    if not args.partial:
        complete = json.loads((run/'completion.json').read_text())
        assert complete['complete'] and complete['rows'] == 1575 and complete['protocol_id'] == run.name
        assert sha(run/'results.csv') == complete['results_sha256']
    datasets = sorted(protocol['datasets'])
    assert len(datasets) == 35 and protocol['seeds'] == [41, 42, 43]
    rows = read_csv(run/'results.csv')
    expected = set(itertools.product(datasets, [41, 42, 43], [.01, .03, .1], [25, 50, 100, 200, 400]))
    assert len({key(row) for row in rows}) == len(rows)
    if args.partial:
        assert rows and {key(row) for row in rows} <= expected
    else:
        assert len(rows) == len(expected) == 1575 and {key(row) for row in rows} == expected
    for row in rows:
        assert all(np.isfinite(float(row[name])) for name in ['val_auc', 'test_auc', 'val_acc', 'test_acc', 'val_logloss', 'test_logloss', 'alpha'])
    assert all(row['protocol_id'] == run.name and row['objective'] == 'confidence_matched_ls'
               and row['space'] == 'embedding' and int(row['budget']) == 512 for row in rows)
    for collection in ['reference_identities', 'source_artifact_identities', 'source_sha256', 'inherited_source_sha256']:
        for file, digest in protocol[collection].items():
            assert sha(ROOT/file) == digest, file

    # Load the existing, versioned cache only. No network access or refitting.
    from frame_preprocessing import processed_cache_dir, read_frame_bundle
    cache = processed_cache_dir('tabarena_classification', suite='tabarena-v0.1', fold=0,
        max_classes=10, min_train=600, max_train=16000, max_features=100,
        subset=datasets, split_seed=2027, min_class_count=4)
    labels = {}
    for name in sorted({row['dataset'] for row in rows}):
        path = cache/(name+'.pkl')
        assert path.exists(), path
        bundle = read_frame_bundle(path)
        labels[name] = (np.asarray(bundle.y_train), np.asarray(bundle.y_test))

    prepared = set()
    max_errors = {metric: 0. for metric in ['val_auc', 'test_auc', 'val_acc', 'test_acc', 'val_logloss', 'test_logloss']}
    alpha_error = 0.
    for row in rows:
        prep = run/row['preparation_file']
        predictions = run/row['prediction_file']
        assert sha(prep) == row['preparation_sha256']
        assert sha(predictions) == row['prediction_sha256']
        info = json.loads(prep.read_text())
        assert info['dataset'] == row['dataset'] and info['seed'] == int(row['seed'])
        pair = key(row)[:2]
        source = ROOT/'results/review_revision/matched_context/da511c696d054bb4/artifacts'/pair[0]/str(pair[1])
        with np.load(source/'split_indices.npz') as split:
            ytrain = labels[pair[0]][0][split['fit']]
            yval = labels[pair[0]][0][split['validation']]
            ytest = labels[pair[0]][1][split['test']]
        if pair not in prepared:
            with np.load(source/'oof_teacher.npz') as teacher:
                q = teacher['probabilities'].astype(np.float64)
            C = q.shape[1]
            mean_confidence = q[np.arange(len(ytrain)), ytrain].mean()
            alpha = .5*(1-mean_confidence)/(1-1/C)
            alpha_error = max(alpha_error, abs(alpha-float(row['alpha'])))
            assert abs(alpha-float(row['alpha'])) < 1e-12
            assert abs(alpha-info['control']['alpha']) < 1e-12
            prepared.add(pair)
        assert abs(float(row['alpha'])-info['control']['alpha']) < 1e-12
        with np.load(predictions) as saved:
            for split_name, prefix, expected_y in [('validation', 'val', yval), ('test', 'test', ytest)]:
                y = saved[split_name+'_y']
                p = saved[split_name]
                np.testing.assert_array_equal(y, expected_y)
                assert p.dtype == np.float32 and p.shape == (len(y), int(row['n_classes']))
                assert np.isfinite(p).all() and (p >= 0).all()
                np.testing.assert_allclose(p.sum(axis=1), 1., atol=2e-6, rtol=0)
                observed = dict(auc=auc(y, p), acc=float(np.mean(p.argmax(axis=1) == y)),
                                logloss=float(log_loss(y, p, labels=np.arange(p.shape[1]))))
                for metric, value in observed.items():
                    name = prefix+'_'+metric
                    error = abs(value-float(row[name]))
                    max_errors[name] = max(max_errors[name], error)
                    assert error < 1e-10, (key(row), name, error)

    if args.partial:
        report = {'passed_for_committed_rows': True, 'final': False, 'rows': len(rows),
                  'protocol_id': run.name, 'max_metric_errors': max_errors,
                  'max_alpha_error': alpha_error, 'prepared_cells': len(prepared),
                  'scope': 'Early numerical audit only; no partial-cohort contrasts or model selection reported'}
        Path(__file__).with_name('smoothing_partial_audit.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report, indent=2))
        return

    reference_path = ROOT/'results/review_revision/recipe_sweep/49781e07e6aa1028'
    reference = sum([read_csv(path) for path in sorted(reference_path.glob('results_shard*.csv'))], [])
    reference_expected = set(itertools.product(datasets, [41, 42, 43], [.01, .03, .1], [25, 50, 100, 200, 400], ['embedding', 'feature'], [0., 1.]))
    reference_keys = [key(row)+(row['space'], float(row['kl_weight'])) for row in reference]
    assert len(reference_keys) == len(set(reference_keys)) == 6300
    assert set(reference_keys) == reference_expected
    for row in reference:
        assert row['protocol_id'] == reference_path.name and int(row['budget']) == 512 and int(row['fold']) == 0
        assert all(np.isfinite(float(row[name])) for name in ['val_auc', 'test_auc', 'val_acc', 'test_acc', 'val_logloss', 'test_logloss'])
    reference = [row for row in reference if row['space'] == 'embedding']
    arms = {'LS': rows,
            'CE': [row for row in reference if float(row['kl_weight']) == 0],
            'KL': [row for row in reference if float(row['kl_weight']) == 1]}
    results = {}
    means = {}
    for mode, shared in [('shared', True), ('validation_selected', False)]:
        chosen = {name: selected(values, shared) for name, values in arms.items()}
        assert all(len(values) == 105 for values in chosen.values())
        means[mode] = {name: float(np.mean([np.mean([float(values[(dataset, seed)]['test_auc']) for seed in [41, 42, 43]]) for dataset in datasets])) for name, values in chosen.items()}
        for a, b in [('KL', 'LS'), ('LS', 'CE'), ('KL', 'CE')]:
            results[mode+'_'+a+'_minus_'+b] = contrast(chosen[a], chosen[b], datasets)
    report = {'passed': True, 'protocol_id': run.name, 'rows': len(rows), 'independent_datasets': 35,
              'prediction_sets_checked': 2*len(rows), 'metrics_checked': 6*len(rows),
              'max_metric_errors': max_errors, 'max_alpha_error': alpha_error,
              'methods': 'rank-sum AUC independently recomputed from saved probabilities; direct accuracy; sklearn log loss; independent validation selection and dataset bootstrap',
              'results_sha256': sha(run/'results.csv'), 'contrasts': results, 'mean_test_auc': means}
    target = Path(__file__).with_name('smoothing_independent_audit.json')
    target.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'contrasts'}, indent=2))
    for name, result in results.items():
        print(name, result['mean_auc_points'], result['ci95_auc_points'], result['dataset_wins'])


if __name__ == '__main__':
    main()
