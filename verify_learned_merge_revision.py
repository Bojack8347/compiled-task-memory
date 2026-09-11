#!/usr/bin/env python3
"""Fresh-process learned-memory audit using artifacts, manifests and test probes.

No training/benchmark dataset loader is called. The predictor is constructed
with the explicitly hashed local checkpoint. Source artifacts contain compiled
leaves and fitted calibration statistics; test probes contain at most32 rows.
Run only after the exact pilot grid completes, in a separate process.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deployment_memory_revision import DeploymentMemory
from learned_deployment_memory_revision import (
    compiler_state_sha256, functional_merge,
)

from learned_deployment_memory_bf16_revision import (
    BF16LearnedDeploymentMemory as LearnedDeploymentMemory, MERGER_PRECISION,
)

ROOT=Path(__file__).resolve().parent
VERSION='learned_union_artifact_verification_v1'
STATES=('fourth_arrival','after_removal')
ARMS=('current_root_512','learned_root_512','historical_checkpoint_flat512',
      'selected_rows_512','joint_recompile_512','cached_full_context','concatenated_leaves')
DATASETS={'APSFailure','Amazon_employee_access','Bank_Customer_Churn','Diabetes130US',
          'E-CommereShippingData','GiveMeSomeCredit','HR_Analytics_Job_Change_of_Data_Scientis','NATICUSdroid'}
LEVELS=(128,256,512)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p


def condition_key(name,seed,order):
    return f'{name}--s{seed}--{order}'


def atomic_json(value,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def _read_pickle(path):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def _fingerprints(leaves):
    if len(leaves)!=len({leaf.leaf_id for leaf in leaves}):
        raise ValueError('Duplicate serialized leaf identities')
    return {leaf.leaf_id:leaf.fingerprint() for leaf in leaves}


def block_dataset_loaders():
    """Fail closed if an imported legacy utility accidentally calls a loader."""
    def forbidden(*args,**kwargs):
        raise RuntimeError('Fresh artifact verification cannot load a training dataset')
    names={'benchmark_context_sweep':['build_datasets'],
           'real_datasets':['build_real_datasets'],
           'tabarena_suite':['build_tabarena_datasets','configure_openml_cache']}
    for module_name,functions in names.items():
        module=sys.modules.get(module_name)
        if module is not None:
            for name in functions:
                if hasattr(module,name):setattr(module,name,forbidden)
    module=sys.modules.get('sklearn.datasets')
    if module is not None:
        for name in dir(module):
            if name.startswith(('load_','fetch_')) and callable(getattr(module,name)):
                setattr(module,name,forbidden)
    # Additional filesystem guard covers local OpenML and processed bundle
    # caches even if a new loader bypasses the guarded convenience functions.
    forbidden_roots=[(ROOT/'results/review_revision/cache').resolve(),
                     (ROOT/'.cache/openml').resolve(),(Path.home()/'.cache/openml').resolve()]
    def audit(event,args):
        if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
            path=Path(os.fsdecode(args[0])).resolve()
            if any(path==root or root in path.parents for root in forbidden_roots):
                raise RuntimeError('Dataset cache access is forbidden in artifact verification')
    sys.addaudithook(audit)


def audit_inputs(directory):
    """Validate complete ledgers and provenance before initializing any GPU."""
    directory=resolve(directory)
    protocol_path=directory/'protocol.json'
    protocol=json.loads(protocol_path.read_text())
    pid=protocol['protocol_id']
    content={k:v for k,v in protocol.items() if k!='protocol_id'}
    if hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()[:16]!=pid:
        raise ValueError('Pilot protocol identity is invalid')
    if (protocol.get('merger_precision') != MERGER_PRECISION
            or 'learned_deployment_memory_bf16_revision.py' not in protocol.get('source_sha256', {})):
        raise ValueError('Pilot merger precision policy or implementation binding is invalid')
    smoke=protocol.get('smoke')
    expected_conditions=1 if smoke is True else 48
    source=protocol['source_protocol']
    expected_names=source['datasets'][:1] if smoke is True else source['datasets']
    if (protocol.get('version')!='synthetic_selected_flat_learned_merger_pilot_v1'
            or smoke not in [True,False] or set(source['datasets'])!=DATASETS or len(source['datasets'])!=8
            or source.get('smoke') is not False or source['seeds']!=[41,42,43]
            or set(source['orders'])!={'iid','classsorted'} or len(source['orders'])!=2
            or protocol['datasets']!=expected_names
            or protocol['seeds']!=([41] if smoke else [41,42,43])
            or protocol['orders']!=(['iid'] if smoke else source['orders'])
            or tuple(protocol['states'])!=STATES or tuple(protocol['arms'])!=ARMS
            or protocol['primary_k']!=512 or protocol['expected_conditions']!=expected_conditions
            or protocol['expected_rows']!=expected_conditions*14
            or not np.isfinite(protocol['beta']) or not 0<=protocol['beta']<=1):
        raise ValueError('Pilot cohort/state/arm configuration is not the exact declared grid')
    cohort=list(itertools.product(protocol['datasets'],protocol['seeds'],protocol['orders']))
    keys={condition_key(*identity):identity for identity in cohort}
    if len(keys)!=expected_conditions or set(protocol['input_artifacts'])!=set(keys) or set(protocol['input_condition_manifests'])!=set(keys):
        raise ValueError('Pilot input artifact/condition identities are incomplete or duplicated')
    for name,expected in protocol['source_sha256'].items():
        if sha(resolve(name))!=expected:raise ValueError('Pilot execution source changed: '+name)
    manifest=protocol['checkpoint_manifest']
    backbones=[r for r in manifest['checkpoints'] if Path(r['workspace_path']).name=='tabdpt1_2.safetensors']
    if len(backbones)!=1 or backbones[0]['sha256']!=protocol['backbone_sha256'] or sha(resolve(backbones[0]['workspace_path']))!=protocol['backbone_sha256']:
        raise ValueError('Pinned prediction-backbone identity mismatch')
    for name,expected in manifest['library_sources'].items():
        if sha(resolve(name))!=expected:raise ValueError('Pinned inference-library source changed: '+name)
    for path_field,hash_field in [('checkpoint','checkpoint_sha256'),('legacy_checkpoint','legacy_checkpoint_sha256'),('selection','selection_sha256')]:
        if sha(resolve(protocol[path_field]))!=protocol[hash_field]:
            raise ValueError('Pilot shared-checkpoint/selection hash mismatch: '+path_field)
    selection_path=resolve(protocol['selection'])
    selection=json.loads(selection_path.read_text())
    training_path=selection_path.parent/'training_protocol.json'
    training_completion_path=selection_path.parent/'training_completion.json'
    training=json.loads(training_path.read_text());training_completion=json.loads(training_completion_path.read_text())
    if (selection!=protocol['selection_record'] or selection['checkpoint_sha256']!=protocol['checkpoint_sha256']
            or float(selection['beta'])!=protocol['beta'] or training['protocol_id']!=selection['protocol_id']
            or not training_completion['complete'] or training_completion['selected_checkpoint_sha256']!=protocol['checkpoint_sha256']
            or (not smoke and training['config']['smoke'])
            or sha(training_path)!=protocol['synthetic_training_protocol_sha256']
            or sha(training_completion_path)!=protocol['synthetic_training_completion_sha256']):
        raise ValueError('Synthetic selection/training binding is invalid')
    for name,expected in training['source_sha256'].items():
        if sha(resolve(name))!=expected:raise ValueError('Selected merger training source changed: '+name)
    completion=json.loads((directory/'completion.json').read_text())
    rows=pd.read_csv(directory/'results.csv')
    row_keys=['dataset','seed','order','state','arm']
    wanted={(*identity,state,arm) for identity in cohort for state in STATES for arm in ARMS}
    observed=list(map(tuple,rows[row_keys].to_numpy()))
    if (completion.get('status')!='complete' or completion['protocol_id']!=pid
            or completion['conditions']!=expected_conditions or completion['rows']!=len(wanted) or completion['errors']!=0
            or completion['results_sha256']!=sha(directory/'results.csv')
            or len(observed)!=len(wanted) or set(observed)!=wanted
            or set(rows.protocol_id)!={pid} or not (rows.fold==0).all()
            or not np.isfinite(rows[['auc','accuracy','log_loss']].to_numpy()).all()
            or not rows.auc.between(0,1).all() or not rows.accuracy.between(0,1).all() or (rows.log_loss<0).any()):
        raise ValueError('Pilot results are incomplete, duplicated, nonfinite or stale')
    condition_paths={p.stem:p for p in (directory/'conditions').glob('*.json')}
    expected_artifacts={f'{key}--{state}' for key in keys for state in STATES}
    artifact_paths={p.stem:p for p in (directory/'artifacts').glob('*.pkl') if not p.name.endswith('.probe.pkl')}
    probe_stems={p.name.removesuffix('.probe.pkl') for p in (directory/'artifacts').glob('*.probe.pkl')}
    if set(condition_paths)!=set(keys) or set(artifact_paths)!=expected_artifacts or probe_stems!=expected_artifacts:
        raise ValueError('Missing or unexpected condition/artifact/test-probe files')
    conditions=[];source_roots=set()
    for key,identity in sorted(keys.items()):
        record=json.loads(condition_paths[key].read_text())
        if (record.get('complete') is not True or record['protocol_id']!=pid or record['condition_key']!=key
                or (record['dataset'],record['seed'],record['order'])!=identity
                or len(record['rows'])!=14 or len(record['checks'])!=2 or {c['state'] for c in record['checks']}!=set(STATES)):
            raise ValueError('Invalid condition completeness or identity: '+key)
        expected_rows=rows[(rows.dataset==identity[0])&(rows.seed==identity[1])&(rows.order==identity[2])]
        nested=pd.DataFrame(record['rows'])
        pd.testing.assert_frame_equal(expected_rows.set_index(row_keys).sort_index(),nested.set_index(row_keys).sort_index(),
                                      check_dtype=False,atol=1e-12,rtol=0)
        source_path=resolve(record['source_artifact']);source_condition_path=resolve(record['source_condition'])
        source_roots.add(source_condition_path.parent.parent)
        if (source_path.stem!=key or source_condition_path.stem!=key
                or sha(source_path)!=record['source_artifact_sha256'] or record['source_artifact_sha256']!=protocol['input_artifacts'][key]
                or sha(source_condition_path)!=record['source_condition_sha256'] or record['source_condition_sha256']!=protocol['input_condition_manifests'][key]):
            raise ValueError('Source artifact/condition hash or identity mismatch')
        source_condition=json.loads(source_condition_path.read_text())
        source_payload=_read_pickle(source_path)
        source_fingerprints=_fingerprints(source_payload['leaves'])
        if (source_condition['protocol_id']!=source['protocol_id'] or source_condition['condition_key']!=key
                or source_condition['condition_complete'] is not True
                or set(source_fingerprints)!={f'batch-{i}' for i in range(4)}
                or any(len(leaf.tokens)!=512 for leaf in source_payload['leaves'])
                or tuple(source_payload['levels'])!=LEVELS
                or source_fingerprints!=record['source_leaf_fingerprints']
                or source_fingerprints!={leaf['leaf_id']:leaf['leaf_fingerprint'] for leaf in source_condition['leaves']}):
            raise ValueError('Full original source-leaf identity is not verified')
        for check in record['checks']:
            state=check['state'];path=artifact_paths[key+'--'+state]
            leaf_ids=[f'batch-{i}' for i in range(0 if state=='fourth_arrival' else 1,4)]
            if (resolve(check['artifact']).resolve()!=path.resolve() or sha(path)!=check['artifact_sha256']
                    or sha(path.with_suffix('.probe.pkl'))!=check['probe_sha256']
                    or check['expected_leaf_ids']!=leaf_ids
                    or check['leaf_fingerprints']!={k:source_fingerprints[k] for k in leaf_ids}
                    or any(check.get(field) is not True for field in ['fresh_survivor_reconstruction_exact','blend_zero_identity_exact','leaves_unchanged'])):
                raise ValueError('State artifact/probe/source-leaf check failed: '+key+'/'+state)
        conditions.append(record)
    if len(source_roots)!=1:raise ValueError('Mixed source experiment directories')
    source_root=source_roots.pop()
    for name,expected in protocol['source_evidence_sha256'].items():
        if sha(source_root/name)!=expected:raise ValueError('Original source certificate changed: '+name)
    source_summary=json.loads((source_root/'summary.json').read_text())
    source_verification=[json.loads(line) for line in (source_root/'fresh_process_verification.jsonl').read_text().splitlines() if line.strip()]
    source_expected={condition_key(d,s,o) for d,s,o in itertools.product(source['datasets'],source['seeds'],source['orders'])}
    if (source_summary.get('protocol_id')!=source['protocol_id'] or source_summary.get('protocol_complete') is not True
            or source_summary.get('fresh_process_verification_complete') is not True
            or source_summary.get('observed_conditions')!=48 or source_summary.get('observed_rows')!=240
            or len(source_verification)!=48 or {r['condition_key'] for r in source_verification}!=source_expected
            or any(r.get('passed') is not True or r.get('protocol_id')!=source['protocol_id'] for r in source_verification)):
        raise ValueError('Original48-condition source lacks a complete matching verification certificate')
    if sha(source_root/'results.csv')!=protocol['source_csv_sha256'] or json.loads((source_root/'protocol.json').read_text())!=source:
        raise ValueError('Original source protocol/CSV provenance differs')
    return {'directory':directory,'protocol':protocol,'conditions':conditions,'backbone_path':resolve(backbones[0]['workspace_path']),
            'experiment_protocol_sha256':sha(protocol_path),'results_sha256':sha(directory/'results.csv'),
            'source_directory':source_root.resolve()}


def create_runtime(backbone_path,device):
    """Same frozen runtime, with explicit local weights instead of auto lookup."""
    from latent_context_runtime import TabDPTLatentRuntime
    from tabdpt import TabDPTClassifier
    runtime=TabDPTLatentRuntime.__new__(TabDPTLatentRuntime)
    runtime.estimator=TabDPTClassifier(device=device,use_flash=False,compile=False,
        context_reduction='subsample-balanced',verbose=False,model_weight_path=str(backbone_path))
    runtime.model=runtime.estimator.model.eval().requires_grad_(False)
    runtime.device=device;runtime.d=runtime.model.ninp;runtime.n_think=runtime.model.n_thinking_rows
    runtime.max_features=runtime.model.num_features;runtime.max_num_classes=runtime.model.n_out
    runtime.installed_parameters=sum(p.numel() for p in runtime.model.parameters())
    return runtime


def verify_artifact(condition,check,protocol,runtime,*,compiler_factory=None,tolerance=1e-6):
    if not np.isfinite(tolerance) or not 0<=tolerance<=1e-6:
        raise ValueError('Verification tolerance cannot exceed 1e-6')
    path=resolve(check['artifact']);probe_path=path.with_suffix('.probe.pkl')
    if sha(path)!=check['artifact_sha256'] or sha(probe_path)!=check['probe_sha256']:
        raise ValueError('Artifact/probe changed after input audit')
    if (sha(resolve(condition['source_artifact']))!=condition['source_artifact_sha256']
            or sha(resolve(condition['source_condition']))!=condition['source_condition_sha256']):
        raise ValueError('Original source changed after input audit')
    payload=_read_pickle(path);source_payload=_read_pickle(resolve(condition['source_artifact']))
    probe=_read_pickle(probe_path)
    state=check['state'];leaf_ids=check['expected_leaf_ids']
    fingerprints=_fingerprints(payload['leaves'])
    expected={key:condition['source_leaf_fingerprints'][key] for key in leaf_ids}
    encoder_identity=pickle.dumps(payload['encoder'],protocol=5)==pickle.dumps(source_payload['encoder'],protocol=5)
    if (fingerprints!=expected or tuple(payload['levels'])!=LEVELS or payload['n_classes']!=source_payload['n_classes']
            or payload.get('merger_precision')!=MERGER_PRECISION
            or protocol.get('merger_precision')!=MERGER_PRECISION
            or payload['merge_seed']!=source_payload['merge_seed'] or not encoder_identity
            or payload['beta']!=protocol['beta'] or payload['preserve_single_leaf'] is not True
            or payload['merger_checkpoint_sha256']!=protocol['checkpoint_sha256'] or payload['merger_state_dict'] is not None
            or payload['backbone_identity']!=protocol['backbone_sha256']
            or probe['state']!=state or probe['expected_leaf_ids']!=leaf_ids
            or {int(k) for k in probe['expected_log_probs']}!=set(LEVELS)
            or len(probe['expected_log_probs'])!=3):
        raise ValueError('Serialized calibration/leaf/checkpoint/probe identity mismatch')
    frame=probe['raw_test_frame'];n_classes=payload['n_classes']
    learned_row=next(row for row in condition['rows'] if row['state']==state and row['arm']=='learned_root_512')
    if len(frame)!=min(32,learned_row['n_test']) or n_classes!=learned_row['n_classes']:
        raise ValueError('Test-probe shape differs from its declared condition')
    memory=LearnedDeploymentMemory.load(path,runtime.device,merger_path=resolve(protocol['checkpoint']),
        compiler_factory=compiler_factory,expected_backbone_identity=protocol['backbone_sha256'])
    serialized_exact=(torch.equal(memory.root_tokens.cpu(),payload['root_tokens'])
                      and torch.equal(memory.root_labels.cpu(),payload['root_labels']))
    merger_before=compiler_state_sha256(memory.compiler)
    before={key:leaf.fingerprint() for key,leaf in memory.leaves.items()}
    fresh=LearnedDeploymentMemory(memory.encoder,memory.n_classes,memory.compiler,memory.levels,memory.merge_seed,
        beta=memory.beta,preserve_single_leaf=memory.preserve_single_leaf,compiler_config=memory.compiler_config,
        checkpoint_path=resolve(protocol['checkpoint']),backbone_identity=memory.backbone_identity)
    fresh.leaves=dict(reversed(list(memory.leaves.items())))
    fresh.rebuild()
    reverse_exact=(torch.equal(fresh.root_tokens,memory.root_tokens) and torch.equal(fresh.root_labels,memory.root_labels)
                   and fresh.root_lineage==memory.root_lineage)
    baseline=DeploymentMemory(memory.encoder,memory.n_classes,memory.levels,memory.merge_seed)
    baseline.leaves=dict(reversed(list(memory.leaves.items())));baseline.rebuild()
    with torch.no_grad():
        zero,zero_labels,zero_lineage=functional_merge(memory.compiler,memory.leaves,k=512,seed=memory.merge_seed,
            beta=0,preserve_single_leaf=True,n_classes=memory.n_classes)
    zero_exact=torch.equal(zero,baseline.root_tokens) and torch.equal(zero_labels,baseline.root_labels) and zero_lineage==baseline.root_lineage
    errors={};fresh_errors={}
    for k in LEVELS:
        expected_probs=np.asarray(probe['expected_log_probs'][k])
        if expected_probs.shape!=(len(frame),n_classes) or not np.isfinite(expected_probs).all():
            raise ValueError('Saved test-probe predictions have invalid shape or values')
        actual=memory.predict(frame,runtime,k).detach().cpu().numpy()
        independently_rebuilt=fresh.predict(frame,runtime,k).detach().cpu().numpy()
        if not np.isfinite(actual).all() or not np.isfinite(independently_rebuilt).all():
            raise ValueError('Fresh artifact predictions are nonfinite')
        errors[str(k)]=float(np.max(np.abs(actual-expected_probs)))
        fresh_errors[str(k)]=float(np.max(np.abs(independently_rebuilt-expected_probs)))
    unchanged=(before=={key:leaf.fingerprint() for key,leaf in memory.leaves.items()}
               and before=={key:leaf.fingerprint() for key,leaf in fresh.leaves.items()})
    merger_unchanged=merger_before==compiler_state_sha256(memory.compiler)==compiler_state_sha256(fresh.compiler)
    removed_absent='batch-0' not in memory.leaves and all(key!='batch-0' for key,_ in memory.root_initialization_lineage)
    max_error=max(*errors.values(),*fresh_errors.values())
    passed=bool(serialized_exact and reverse_exact and zero_exact and unchanged and merger_unchanged
                and (state!='after_removal' or removed_absent) and max_error<=tolerance)
    return {'condition_key':condition['condition_key'],'dataset':condition['dataset'],'seed':condition['seed'],
        'order':condition['order'],'state':state,'protocol_id':protocol['protocol_id'],
        'merger_precision':MERGER_PRECISION,
        'artifact':str(path),'artifact_sha256':sha(path),'probe_sha256':sha(probe_path),
        'source_artifact_sha256':condition['source_artifact_sha256'],
        'source_condition_sha256':condition['source_condition_sha256'],
        'checkpoint_sha256':protocol['checkpoint_sha256'],'backbone_sha256':protocol['backbone_sha256'],
        'expected_leaf_ids':leaf_ids,'surviving_leaf_ids':sorted(memory.leaves),'leaf_fingerprints':before,
        'source_leaf_ids':sorted(condition['source_leaf_fingerprints']),
        'source_leaf_fingerprints_match':before==expected,'calibration_encoder_identity_exact':encoder_identity,
        'serialized_root_exact':serialized_exact,'reverse_survivor_reconstruction_exact':reverse_exact,
        'blend_zero_identity_exact':zero_exact,'leaves_unchanged':unchanged,'merger_unchanged':merger_unchanged,
        'removal_check_applicable':state=='after_removal','deleted_batch0_absent':removed_absent,
        'prefix_errors':errors,'fresh_survivor_prefix_errors':fresh_errors,'max_logprob_error':max_error,
        'heldout_probe_rows':len(frame),'fresh_process':True,'loaded_training_dataset':False,
        'heldout_probe_only':True,'passed':passed}


def write_completion(directory,records,verification,*,tolerance=1e-6):
    directory=Path(directory)
    expected={(condition_key(d,s,o),state) for d,s,o in itertools.product(
        verification['datasets'],verification['seeds'],verification['orders']) for state in STATES}
    observed=[(r['condition_key'],r['state']) for r in records]
    exact=len(observed)==len(expected) and set(observed)==expected
    all_passed=exact and verification.get('merger_precision')==MERGER_PRECISION and all(
        r['passed'] and r['protocol_id']==verification['protocol_id']
        and r.get('merger_precision')==MERGER_PRECISION
        and np.isfinite(r['max_logprob_error']) and r['max_logprob_error']<=tolerance
        and set(r['prefix_errors'])=={str(k) for k in LEVELS}
        and set(r['fresh_survivor_prefix_errors'])=={str(k) for k in LEVELS}
        for r in records)
    ledger=directory/'fresh_process_verification.jsonl'
    temporary=ledger.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records));temporary.replace(ledger)
    completion={'status':'complete' if all_passed else 'failed','protocol_id':verification['protocol_id'],
        'merger_precision':MERGER_PRECISION,
        'expected_conditions':len(expected)//2,'expected_artifacts':len(expected),'verified_artifacts':len(records),
        'exact_condition_state_grid':exact,'all_passed':bool(all_passed),
        'max_logprob_error':max((r['max_logprob_error'] for r in records),default=None),'tolerance':tolerance,
        'checks_jsonl_sha256':sha(ledger),'verification_protocol_sha256':sha(directory/'fresh_process_protocol.json'),
        'experiment_protocol_sha256':verification['experiment_protocol_sha256'],
        'results_sha256':verification['results_sha256'],'smoke':verification['smoke'],
        'loaded_training_dataset':False,'heldout_probe_only':True,
        'scope':'Fresh process; exported memories, source compiled-leaf artifacts, shared checkpoints, manifests and held-out raw test probes only. No training dataset access.'}
    atomic_json(completion,directory/'fresh_process_completion.json')
    return completion


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    block_dataset_loaders()
    audited=audit_inputs(args.directory)
    protocol=audited['protocol'];directory=audited['directory']
    verification={'version':VERSION,'protocol_id':protocol['protocol_id'],
        'experiment_protocol_id':protocol['protocol_id'],'source_directory':str(audited['source_directory']),
        'smoke':protocol['smoke'],'merger_precision':MERGER_PRECISION,
        'datasets':protocol['datasets'],'seeds':protocol['seeds'],'orders':protocol['orders'],'states':list(STATES),
        'expected_conditions':protocol['expected_conditions'],'expected_artifacts':protocol['expected_conditions']*2,
        'prefixes':list(LEVELS),'tolerance':1e-6,'checkpoint_sha256':protocol['checkpoint_sha256'],
        'backbone_sha256':protocol['backbone_sha256'],'experiment_protocol_sha256':audited['experiment_protocol_sha256'],
        'results_sha256':audited['results_sha256'],'source_sha256':{name:sha(ROOT/name) for name in [Path(__file__).name,
            'learned_deployment_memory_bf16_revision.py','learned_deployment_memory_revision.py']},
        'loaded_training_dataset':False,'heldout_probe_only':True}
    atomic_json(verification,directory/'fresh_process_protocol.json')
    runtime=create_runtime(audited['backbone_path'],args.device)
    records=[]
    for condition in audited['conditions']:
        for state in STATES:
            check=next(c for c in condition['checks'] if c['state']==state)
            record=verify_artifact(condition,check,protocol,runtime)
            records.append(record);print(json.dumps(record),flush=True)
            gc.collect()
            if str(runtime.device).startswith('cuda'):torch.cuda.empty_cache()
    completion=write_completion(directory,records,verification)
    print(json.dumps(completion,indent=2),flush=True)
    return 0 if completion['all_passed'] else 1


if __name__=='__main__':raise SystemExit(main())
