"""CPU audit of complete, uniformly scored saved TabPFN v1 probabilities."""
from __future__ import annotations

import hashlib
import io
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

from analyze_review_revision import DATASETS35, audit_grid

ROOT = Path(__file__).resolve().parent
FAMILIES = ['v1_feature', 'v1_embedding']
OBJECTIVES = ['ce', 'ce_kl', 'confidence_matched_ls']
METRICS = ['test_auc', 'test_acc', 'test_logloss']
KEYS = ['dataset', 'fold', 'seed', 'family', 'objective']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p


def score(y, p):
    auc = roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(
        y, p, multi_class='ovr', average='macro', labels=np.arange(p.shape[1]))
    return dict(test_auc=float(auc), test_acc=float(accuracy_score(y, np.argmax(p, axis=1))),
                test_logloss=float(log_loss(y, p, labels=np.arange(p.shape[1]))))


def audit_uniform_rescoring(directory, pid, control_sha, matched_source, raw, matched):
    root=directory/'v1_uniform_rescoring'
    paths={name:root/name for name in ['protocol.json', 'completion.json', 'artifacts.jsonl', 'metrics.csv']}
    if not all(p.is_file() for p in paths.values()):
        return {'complete':False, 'reason':'The complete 630-artifact / 2520-row uniform v1 rescoring ledger is required.'}
    protocol=json.loads(paths['protocol.json'].read_text())
    completion=json.loads(paths['completion.json'].read_text())
    if (protocol.get('version') != 'v1_uniform_metric_rescoring_v1'
            or protocol.get('control_protocol_id') != pid
            or protocol.get('control_csv_sha256') != control_sha
            or protocol.get('primary_csv_sha256') != matched_source['sha256']
            or protocol.get('v1_artifact_verification_completion_sha256') != sha(directory/'v1_artifact_verification/completion.json')
            or protocol.get('expected_conditions') != 210 or protocol.get('expected_artifacts') != 630
            or protocol.get('expected_metric_rows') != 2520
            or protocol.get('objectives') != OBJECTIVES or protocol.get('runtimes') != ['common', 'native']
            or protocol.get('metric_conventions') != ['raw_fp32', 'modern_normalized']
            or protocol.get('primary_v1_runtime') != 'common' or protocol.get('primary_v1_metric_convention') != 'raw_fp32'
            or protocol.get('batch_size') != 512 or protocol.get('temperature') != .8
            or protocol.get('saved_score_absolute_tolerance') != 2e-5
            or protocol.get('probability_keys') != ['common_raw', 'native_raw', 'y_test']):
        raise ValueError('Uniform rescoring protocol does not match the declared complete inference/scoring grid')
    payload=paths['metrics.csv'].read_bytes()
    frame=pd.read_csv(io.BytesIO(payload))
    ledger_payload=paths['artifacts.jsonl'].read_bytes()
    records=[json.loads(line) for line in ledger_payload.decode().splitlines() if line.strip()]
    expected=list(itertools.product(DATASETS35, [0], [41,42,43], FAMILIES, OBJECTIVES))
    grid=audit_grid(frame, KEYS+['runtime','metric_convention'],
        [(*key,runtime,convention) for key in expected for runtime in ['common','native']
         for convention in ['raw_fp32','modern_normalized']])
    observed=[tuple(r[k] for k in KEYS) for r in records]
    if (not grid['complete'] or len(observed) != 630 or set(observed) != set(expected)
            or set(frame.control_protocol_id) != {pid}
            or completion.get('status') != 'complete' or completion.get('all_passed') is not True
            or completion.get('control_protocol_id') != pid or completion.get('verified_artifacts') != 630
            or completion.get('metric_rows') != 2520
            or completion.get('metrics_csv_sha256') != hashlib.sha256(payload).hexdigest()
            or completion.get('artifacts_jsonl_sha256') != hashlib.sha256(ledger_payload).hexdigest()
            or completion.get('protocol_sha256') != sha(paths['protocol.json'])):
        raise ValueError('Uniform rescoring ledger/completion is incomplete, duplicated or stale')
    nested=pd.DataFrame([m for r in records for m in r['metrics']])
    sort_keys=KEYS+['runtime','metric_convention']
    pd.testing.assert_frame_equal(frame.set_index(sort_keys).sort_index(),nested.set_index(sort_keys).sort_index(),
                                  check_dtype=False, atol=1e-12, rtol=0)
    controls=raw[raw.family.isin(FAMILIES)].set_index(KEYS[:4])
    original=matched.set_index(['dataset','fold','seed','arm'])
    primary=resolve(matched_source['path']).parent/'artifacts'
    errors, recomputed_errors=[],[]
    provenance=[]
    all_index=frame.set_index(sort_keys)
    for record in records:
        key=tuple(record[k] for k in KEYS)
        name,fold,seed,family,objective=key
        cell=controls.loc[key[:4]]
        artifact=resolve(cell.artifact_directory)
        context=(artifact/'context.pt' if objective=='confidence_matched_ls' else
                 primary/name/str(seed)/(family.removeprefix('v1_')+'_'+objective+'_K512.pt'))
        probability_path=root/'probabilities'/name/str(seed)/family/(objective+'.npz')
        convention='modern_normalized' if objective=='confidence_matched_ls' else 'raw_fp32'
        if (record.get('passed') is not True or record.get('input_identity_passed') is not True
                or record.get('fixed_labels_identical') is not True or record.get('control_protocol_id') != pid
                or resolve(record['context_path']).resolve() != context.resolve()
                or record.get('context_sha256') != sha(context)
                or resolve(record['probabilities_path']).resolve() != probability_path.resolve()
                or record.get('probabilities_sha256') != sha(probability_path)
                or record.get('reference_metric_convention') != convention):
            raise ValueError('Uniform rescoring artifact/probability identity failed: '+str(key))
        saved_errors=record.get('saved_score_absolute_errors',{})
        if set(saved_errors) != set(METRICS) or not np.isfinite(list(saved_errors.values())).all() or min(saved_errors.values())<0 or max(saved_errors.values())>2e-5:
            raise ValueError('Uniform saved-score errors failed: '+str(key))
        reference=cell if objective=='confidence_matched_ls' else original.loc[(name,fold,seed,family.removeprefix('v1_')+'_'+objective)]
        reference_row=all_index.loc[(*key,'common',convention)]
        for metric in METRICS:
            actual_error=abs(reference_row[metric]-reference[metric])
            if actual_error>2e-5 or not np.isclose(actual_error,saved_errors[metric],atol=1e-12,rtol=0):
                raise ValueError('Uniform rescoring does not replay the immutable original score')
        errors.extend(saved_errors.values())
        with np.load(probability_path,allow_pickle=False) as data:
            if set(data.files) != {'common_raw','native_raw','y_test'}:
                raise ValueError('Unexpected probability archive keys')
            y=data['y_test']
            if y.shape != (int(cell.n_test),) or not np.isfinite(y).all() or (y<0).any() or (y>=cell.n_classes).any():
                raise ValueError('Invalid held-out labels in probability archive')
            for runtime in ['common','native']:
                probabilities=data[runtime+'_raw']
                if (probabilities.dtype != np.float32 or probabilities.shape != (int(cell.n_test),int(cell.n_classes))
                        or not np.isfinite(probabilities).all() or (probabilities<0).any() or (probabilities>1).any()):
                    raise ValueError('Invalid saved raw-FP32 probabilities')
                normalized=np.clip(np.asarray(probabilities,dtype=np.float64),1e-9,1)
                normalized=normalized/normalized.sum(axis=1,keepdims=True)
                for metric_convention,values in [('raw_fp32',probabilities),('modern_normalized',normalized)]:
                    row=all_index.loc[(*key,runtime,metric_convention)]
                    if (row.probabilities_sha256 != record['probabilities_sha256']
                            or resolve(row.probabilities_path).resolve() != probability_path.resolve()
                            or row.n_test != len(y) or row.n_classes != probabilities.shape[1]):
                        raise ValueError('Probability archive and metric row disagree')
                    computed=score(y,values)
                    differences=[abs(computed[m]-row[m]) for m in METRICS]
                    if not np.isfinite(differences).all() or max(differences)>1e-12:
                        raise ValueError('CPU probability rescore differs from recorded metrics: '+str(key))
                    recomputed_errors.extend(differences)
        provenance.append({k:record[k] for k in KEYS+['context_path','context_sha256','probabilities_path','probabilities_sha256']})
    if not np.isclose(completion.get('max_saved_score_absolute_error',np.nan),max(errors),atol=1e-15,rtol=0):
        raise ValueError('Saved-score completion maximum disagrees with uniform ledger')
    return {'complete':True,'protocol':protocol,'grid_audit':grid,'verified_probability_archives':630,
            'max_saved_score_absolute_error':max(errors),'max_cpu_recomputed_metric_error':max(recomputed_errors),
            'source':{'path':str(paths['metrics.csv']),'sha256':hashlib.sha256(payload).hexdigest()},
            'artifact_provenance':provenance,'metrics':frame.to_dict(orient='records')}


def corrected_primary_v1(joined, frame):
    """Replace only v1 LS metrics; historical CE/CE+KL use the same raw convention."""
    result=joined.copy()
    primary=frame[(frame.runtime=='common')&(frame.metric_convention=='raw_fp32')].set_index(KEYS)
    for i,row in result[result.family.isin(FAMILIES)].iterrows():
        key=(row.dataset,row.fold,row.seed,row.family)
        ls=primary.loc[(*key,'confidence_matched_ls')]
        for suffix in ['ce','ce_kl']:
            if abs(primary.loc[(*key,suffix)].test_auc-row['test_auc_'+suffix])>2e-5:
                raise ValueError('Uniform raw reference differs from historical primary')
        for metric in METRICS:
            result.loc[i,'harness_'+metric]=row[metric]
            result.loc[i,metric]=ls[metric]
    return result
