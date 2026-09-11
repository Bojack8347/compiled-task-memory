#!/usr/bin/env python3
"""Replay every v1 saved artifact and input identity, without retraining it."""
from __future__ import annotations

import argparse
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
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,default=control.BASE/'label_smoothing/3439f509f6466f63/results.csv')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--datasets',nargs='+')
    parser.add_argument('--seeds',nargs='+',type=int)
    parser.add_argument('--allow-partial',action='store_true',help='Smoke only; separate output directory required')
    args=parser.parse_args();torch.set_num_threads(4)
    table=args.control.resolve();source=pd.read_csv(table)
    metadata=json.loads(table.with_name('protocol.json').read_text())
    pid=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:16]
    assert set(source.protocol_id)=={pid}
    if not args.allow_partial:
        assert len(source)==840 and metadata['expected_cells']==840
        assert args.datasets is None and args.seeds is None
    else:assert args.output_dir is not None
    rows=source[source.family.isin(['v1_feature','v1_embedding'])].copy()
    if args.datasets:rows=rows[rows.dataset.isin(args.datasets)]
    if args.seeds:rows=rows[rows.seed.isin(args.seeds)]
    assert len(rows)>0
    expected=len(rows) if args.allow_partial else 210
    assert len(rows)==expected
    output=(args.output_dir or table.parent/'v1_artifact_verification').resolve()
    output.mkdir(parents=True,exist_ok=True)
    vp={'version':'v1_saved_artifact_replay_v3','control_protocol_id':pid,
        'control_csv_sha256':control.sha(table),'primary_csv_sha256':control.sha(control.MATCHED/'results.csv'),
        'expected_cells':expected,'smoke':args.allow_partial,
        'source_sha256':{Path(__file__).name:control.sha(Path(__file__)),**metadata['source_sha256']},
        'metric_absolute_tolerance':2e-5,'native_probability_absolute_tolerance':5e-5,
        'native_probability_relative_tolerance':5e-4,
        'parity_criterion_source':{'path':'benchmark_matched_context_revision.py',
            'sha256':control.sha(control.ROOT/'benchmark_matched_context_revision.py'),'line':218,
            'criterion':'torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-4)',
            'actual':'native forward probabilities','expected':'common runtime probabilities'},
        'prior_absolute_only_attempt':'v1_artifact_verification_absolute_only_diagnostic',
        'prior_mixed_tolerance_attempt':'v1_artifact_verification_unequal_batches_diagnostic',
        'native_128_diagnostic_scope':'Same diagnostic as preserved v2: native first128 queries versus common serving512 prefix; every mixed-criterion failure retained descriptively, not a saved-score integrity gate.',
        'native_128_matched_diagnostic_scope':'Native and common forward on the identical first128-query batch; same fixed mixed tolerance, every failure retained descriptively.',
        'full_test_native_scope':{'batch_size':512,'temperature':0.8,
            'metric_conventions':'Original raw float32 for CE/CEKL; control clip+float64 renormalization for smoothing, identical to corresponding common-runtime scores.',
            'expected_artifacts':3*expected},
        'mandatory_gates':'All input/preprocessor/split/teacher/init/batch/fixed-label identities, saved common-runtime score replay absolute tolerance2e-5, and finite full-test native metrics.',
        'scope':'all-condition saved-input and saved-artifact inference replay; no additional training',
        'prelaunch_training_replay':'four cases: credit-g and maternal_health_risk, seed41, feature and embedding; exact original CE+KL contexts'}
    protocol_path=output/'verification_protocol.json'
    if protocol_path.exists():assert json.loads(protocol_path.read_text())==vp
    else:protocol_path.write_text(json.dumps(vp,indent=2)+'\n')
    ledger=output/'checks.jsonl'
    checked=[] if not ledger.exists() else [json.loads(line) for line in ledger.read_text().splitlines()]
    done={(r['dataset'],r['seed'],r['family']) for r in checked}
    _,checkpoint,_=control.validate_sources()
    runtime=control.FrozenTuneTablesRuntime(checkpoint,'cuda')
    names=sorted(rows.dataset.unique())
    bundles=control.build_tabarena_datasets(subset=names,fold=0,max_train=16000,verbose=False)
    old=pd.read_csv(control.MATCHED/'results.csv')
    for (name,seed),group in rows.groupby(['dataset','seed'],sort=True):
        cell=control.v1_cell(runtime,bundles[name],name,int(seed),100)
        labels=cell['y'][torch.as_tensor(cell['init'],device=runtime.device)]
        for row in group.itertuples(index=False):
            key=(name,int(seed),row.family)
            if key in done:continue
            artifact=control.ROOT/row.artifact_directory
            assert json.loads((artifact/'fingerprints.json').read_text())==cell['fingerprints']
            original_inputs=np.load(artifact/'training_inputs.npz')
            np.testing.assert_array_equal(original_inputs['initial'],cell['init'])
            np.testing.assert_array_equal(original_inputs['batches'],np.asarray(cell['batches']))
            np.testing.assert_array_equal(original_inputs['original_teacher'],cell['teacher'])
            space=row.family.removeprefix('v1_')
            result={'control_protocol_id':pid,'control_csv_sha256':vp['control_csv_sha256'],
                    'primary_csv_sha256':vp['primary_csv_sha256'],'dataset':name,'fold':0,'seed':int(seed),
                    'family':row.family,'input_identity_passed':True,
                    'fingerprints':cell['fingerprints'],'artifacts':{},'passed':True}
            for objective in ['ce','ce_kl','confidence_matched_ls']:
                if objective=='confidence_matched_ls':
                    path=artifact/'context.pt';reference=row._asdict()
                else:
                    path=cell['source']/(space+'_'+objective+'_K512.pt')
                    reference=old[(old.dataset==name)&(old.seed==seed)&(old.arm==space+'_'+objective)].iloc[0].to_dict()
                saved=torch.load(path,map_location='cpu',weights_only=True)
                values=saved['values'].to(runtime.device);saved_labels=saved['labels'].to(runtime.device)
                torch.testing.assert_close(saved_labels,labels,atol=0,rtol=0)
                probabilities=runtime.predict(values,saved_labels,cell['queries'],cell['teacher'].shape[1],space)
                native_fn=runtime.forward_native_features if space=='feature' else runtime.forward_native_tokens
                with torch.no_grad():
                    native=(native_fn(values,saved_labels,cell['queries'][:128],cell['teacher'].shape[1])/.8).softmax(-1)
                common=probabilities[:128]
                native_error=(native-common).abs()
                max_native=float(native_error.max())
                native_bound=vp['native_probability_absolute_tolerance']+vp['native_probability_relative_tolerance']*common.abs()
                max_native_ratio=float((native_error/native_bound).max())
                max_native_relative=float((native_error/common.abs().clamp_min(torch.finfo(common.dtype).tiny)).max())
                # Preserve the same128-query diagnostic, recording rather than hiding every failure.
                native_128_passed=bool(torch.all(native_error<=native_bound).item())
                with torch.no_grad():
                    common_fn=runtime.forward_features if space=='feature' else runtime.forward_tokens
                    common128=(common_fn(values,saved_labels,cell['queries'][:128],cell['teacher'].shape[1])/.8).softmax(-1)
                    matched_error=(native-common128).abs()
                    matched_bound=vp['native_probability_absolute_tolerance']+vp['native_probability_relative_tolerance']*common128.abs()
                    matched_passed=bool(torch.all(matched_error<=matched_bound).item())
                    matched_max=float(matched_error.max())
                    matched_ratio=float((matched_error/matched_bound).max())
                    matched_relative=float((matched_error/common128.abs().clamp_min(torch.finfo(common128.dtype).tiny)).max())
                    native_full=torch.cat([(native_fn(values,saved_labels,batch,cell['teacher'].shape[1])/.8).softmax(-1)
                                           for batch in cell['queries'].split(512)])
                assert bool(torch.isfinite(native_full).all())
                max_full_native=float((native_full-probabilities).abs().max())
                raw_prob=probabilities.cpu().numpy()
                metric_prob=control.modern.probabilities(raw_prob) if objective=='confidence_matched_ls' else raw_prob
                acc,auc,ll=control.modern.predictive_metrics(cell['test_y'],metric_prob)
                observed={'test_auc':auc,'test_acc':acc,'test_logloss':ll}
                errors={k:abs(v-float(reference[k])) for k,v in observed.items()}
                assert max(errors.values())<=vp['metric_absolute_tolerance'], (key,objective,errors)
                native_raw=native_full.cpu().numpy()
                native_metric_prob=control.modern.probabilities(native_raw) if objective=='confidence_matched_ls' else native_raw
                native_acc,native_auc,native_ll=control.modern.predictive_metrics(cell['test_y'],native_metric_prob)
                native_observed={'test_auc':native_auc,'test_acc':native_acc,'test_logloss':native_ll}
                assert all(np.isfinite(v) for v in native_observed.values()), (key,objective,native_observed)
                native_metric_differences={k:native_observed[k]-observed[k] for k in observed}
                alternate=raw_prob if objective=='confidence_matched_ls' else control.modern.probabilities(raw_prob)
                alternate_auc=control.modern.predictive_metrics(cell['test_y'],alternate)[1]
                result['artifacts'][objective]={'path':str(path.relative_to(control.ROOT)),
                    'sha256':control.sha(path),'fixed_labels_identical':True,'metric_absolute_errors':errors,
                    'saved_metric_passed':True,'native_128_diagnostic_passed':native_128_passed,
                    'native_128_matched_diagnostic_passed':matched_passed,
                    'max_native_128_matched_probability_difference':matched_max,
                    'max_native_128_matched_mixed_tolerance_ratio':matched_ratio,
                    'max_native_128_matched_relative_probability_difference':matched_relative,
                    'common_test_metrics':observed,'native_test_metrics':native_observed,
                    'native_minus_common_metric_differences':native_metric_differences,
                    'max_full_test_native_probability_difference':max_full_native,
                    'max_native_probability_difference':max_native,
                    'max_native_mixed_tolerance_ratio':max_native_ratio,
                    'max_native_relative_probability_difference':max_native_relative,
                    'normalization_auc_absolute_difference':abs(alternate_auc-auc),
                    'passed':True}
                del values,saved_labels,probabilities,native,native_full,common,native_error,native_bound,common128,matched_error,matched_bound
            with ledger.open('a') as handle:
                handle.write(json.dumps(result)+'\n');handle.flush();os.fsync(handle.fileno())
            checked.append(result);done.add(key)
            print(f'PASS {name}/s{seed}/{row.family}',flush=True)
        del cell;gc.collect();torch.cuda.empty_cache()
    assert len(done)==expected
    artifacts=[a for r in checked for a in r['artifacts'].values()]
    native_rows=[]
    for r in checked:
        for objective,a in r['artifacts'].items():
            native_rows.append({'control_protocol_id':pid,'dataset':r['dataset'],'fold':r['fold'],
                'seed':r['seed'],'family':r['family'],'objective':objective,**a['native_test_metrics'],
                **{'common_'+k:v for k,v in a['common_test_metrics'].items()},
                'native_128_diagnostic_passed':a['native_128_diagnostic_passed'],
                'native_128_matched_diagnostic_passed':a['native_128_matched_diagnostic_passed'],
                'max_native_128_matched_mixed_tolerance_ratio':a['max_native_128_matched_mixed_tolerance_ratio'],
                'max_native_mixed_tolerance_ratio':a['max_native_mixed_tolerance_ratio'],
                'max_full_test_native_probability_difference':a['max_full_test_native_probability_difference']})
    native_metrics_path=output/'native_metrics.csv'
    pd.DataFrame(native_rows).to_csv(native_metrics_path,index=False)
    summary={'status':'complete','control_protocol_id':pid,'expected_cells':expected,'verified_cells':len(done),
        'verified_artifacts':len(artifacts),'all_passed':all(r['passed'] for r in checked),
        'mandatory_gates':vp['mandatory_gates'],
        'native_128_diagnostic_failures':sum(not a['native_128_diagnostic_passed'] for a in artifacts),
        'native_128_all_passed':all(a['native_128_diagnostic_passed'] for a in artifacts),
        'native_128_matched_diagnostic_failures':sum(not a['native_128_matched_diagnostic_passed'] for a in artifacts),
        'native_128_matched_all_passed':all(a['native_128_matched_diagnostic_passed'] for a in artifacts),
        'max_native_128_matched_probability_difference':max(a['max_native_128_matched_probability_difference'] for a in artifacts),
        'max_native_128_matched_mixed_tolerance_ratio':max(a['max_native_128_matched_mixed_tolerance_ratio'] for a in artifacts),
        'max_native_128_matched_relative_probability_difference':max(a['max_native_128_matched_relative_probability_difference'] for a in artifacts),
        'native_metrics_csv_sha256':control.sha(native_metrics_path),'native_metrics_rows':len(native_rows),
        'max_full_test_native_probability_difference':max(a['max_full_test_native_probability_difference'] for a in artifacts),
        'max_native_common_auc_absolute_difference':max(abs(a['native_minus_common_metric_differences']['test_auc']) for a in artifacts),
        'max_metric_absolute_error':max(max(a['metric_absolute_errors'].values()) for a in artifacts),
        'max_native_probability_difference':max(a['max_native_probability_difference'] for a in artifacts),
        'max_native_mixed_tolerance_ratio':max(a['max_native_mixed_tolerance_ratio'] for a in artifacts),
        'max_native_relative_probability_difference':max(a['max_native_relative_probability_difference'] for a in artifacts),
        'max_normalization_auc_absolute_difference':max(a['normalization_auc_absolute_difference'] for a in artifacts),
        'checks_jsonl_sha256':control.sha(ledger),'verification_protocol_sha256':control.sha(protocol_path),
        'smoke':args.allow_partial,'scope':vp['scope'],'prelaunch_training_replay':vp['prelaunch_training_replay']}
    (output/'completion.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
