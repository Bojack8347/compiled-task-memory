#!/usr/bin/env python3
"""Unequal-budget merge diagnostic for the locked combined deployment recipe.

Reconstruct four independent 512-slot leaves, compare their merged root and
2048-slot concatenation, and freshly recompute every quality reference.
Quality only: this run may overlap another GPU quality experiment.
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
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from benchmark_deployment_revision import scores, select_test
from deployment_memory_revision import CalibrationEncoder, DeploymentMemory, compile_leaf, ordered_stratified_indices
from sparse_context_runtime import SparseContextServer
from latent_context_runtime import TabDPTLatentRuntime
from tabarena_suite import build_tabarena_datasets


ROOT=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(value,path):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n')
    os.replace(temp,path)


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deployment-dir',type=Path,default=ROOT/'results/review_revision/deployment_combined')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/review_revision/merge_diagnostic')
    p.add_argument('--smoke',action='store_true')
    return p.parse_args()


def condition_key(name,seed,order):
    return f'{name}--s{seed}--{order}'


def run_condition(args,protocol,primary,runtime,bundle,name,seed,order):
    config=protocol['deployment_protocol']['arguments']
    raw_train,raw_test=bundle.raw_X_train,bundle.raw_X_test
    y=bundle.y_train
    calibration,pool=train_test_split(np.arange(len(y)),train_size=config['calibration_rows'],
                                      stratify=y,random_state=2027)
    calibration=np.sort(calibration)
    vocabulary=np.unique(y[calibration])
    if not np.array_equal(vocabulary,np.unique(y)) or not np.array_equal(vocabulary,np.arange(len(vocabulary))):
        raise ValueError('Calibration does not cover the complete consecutive class vocabulary')
    runtime._deployment_n_classes=len(vocabulary)
    encoder=CalibrationEncoder.fit(raw_train.iloc[calibration],runtime)
    rng=np.random.default_rng(seed)
    arrival=(rng.permutation(pool) if order=='iid' else
             pool[np.argsort(y[pool]+rng.uniform(0,.5,len(pool)))])
    batches=np.array_split(arrival,config['shards'])
    if min(map(len,batches))<max(config['levels']):
        raise ValueError('Insufficient independent shard rows')
    test=select_test(bundle.y_test,config['test_cap'])
    test_frame,y_test=raw_test.iloc[test],bundle.y_test[test]
    query=encoder.encode(test_frame,runtime)
    memory=DeploymentMemory(encoder,len(vocabulary),config['levels'],merge_seed=seed)
    old_path=args.deployment_dir/'artifacts'/f'{name}-{order}-{seed}.pkl'
    old=DeploymentMemory.load(old_path,device='cpu')
    prefix_primary=primary[(primary.dataset==name)&(primary.seed==seed)&(primary.order==order)
                           &(primary.event=='arrival')&(primary.step==3)]
    observed_calibration=hashlib.sha256(calibration.tobytes()).hexdigest()
    if set(prefix_primary.calibration_digest)!={observed_calibration}:
        raise AssertionError('Calibration identity mismatch')
    expected=[('compiled_tree',512),('selected_rows',512),('retained_data_recompile',512),('cached_full_context',0)]
    references={}
    for arm,k in expected:
        r=prefix_primary[(prefix_primary.arm==arm)&(prefix_primary.k==k)]
        if len(r)!=1 or not np.isfinite(r[['auc','accuracy','log_loss']].to_numpy()).all():
            raise AssertionError(f'Missing or invalid primary reference: {arm}')
        references[arm]=r.iloc[0].to_dict()
    leaves=[]
    diagnostics=[]
    for step,batch in enumerate(batches):
        leaf_id=f'batch-{step}'
        leaf,compile_stats=compile_leaf(runtime,encoder,raw_train.iloc[batch],y[batch],
            leaf_id=leaf_id,seed=seed*10000+step,levels=tuple(config['levels']),steps=config['steps'])
        memory.add(leaf)
        leaves.append(leaf)
        leaf_hash=leaf.fingerprint()
        matches_saved=None if leaf_id=='batch-0' else leaf_hash==old.leaves[leaf_id].fingerprint()
        replay_difference=None
        if step:
            difference=leaf.tokens.detach().cpu()-old.leaves[leaf_id].tokens
            replay_difference={'max_absolute':float(difference.abs().max()),
                'mean_absolute':float(difference.abs().mean()),
                'relative_norm':float(difference.norm()/old.leaves[leaf_id].tokens.norm())}
        lp=runtime.forward_tokens(leaf.tokens,leaf.labels,query,len(vocabulary))
        diagnostics.append({'leaf_id':leaf_id,'n_rows':len(batch),
            'class_counts':{str(int(c)):int(n) for c,n in zip(*np.unique(y[batch],return_counts=True))},
            'slot_class_counts':{str(int(c)):int(n) for c,n in zip(*np.unique(leaf.labels.cpu().numpy(),return_counts=True))},
            'split_sha256':hashlib.sha256(batch.tobytes()).hexdigest(),
            'leaf_fingerprint':leaf_hash,'matches_saved_surviving_leaf':matches_saved,
            'replay_slot_difference':replay_difference,
            'unique_init_rows':compile_stats['unique_init_rows'],
            'metrics':scores(lp,y_test,len(vocabulary))})
    root_metrics=scores(memory.predict(test_frame,runtime,512),y_test,len(vocabulary))
    reproduction={metric:float(abs(root_metrics[metric]-references['compiled_tree'][metric]))
                  for metric in ['auc','accuracy','log_loss']}
    limits={'auc':1e-6,'accuracy':1e-6,'log_loss':1e-5}
    primary_reproduction_passed=all(reproduction[m]<=limits[m] for m in limits)
    # Do not select/retry compiles based on this drift. BF16 training replay is
    # observed to be nondeterministic; every comparison below is fresh.
    # Keep every leaf slot, including any repeated initialization rows. This
    # intentionally quadruples the context budget and is a diagnostic only.
    union_tokens=torch.cat([leaf.tokens for leaf in leaves])
    union_labels=torch.cat([leaf.labels for leaf in leaves])
    if len(union_tokens)!=2048:
        raise AssertionError(f'Expected complete 4x512 concatenation, got {len(union_tokens)}')
    union_metrics=scores(runtime.forward_tokens(union_tokens,union_labels,query,len(vocabulary)),
                         y_test,len(vocabulary))
    retained=np.concatenate(batches)
    retained_frame=raw_train.iloc[retained]
    retained_y=y[retained]
    selected=ordered_stratified_indices(retained_y,512,seed)
    selected_tokens=encoder.encode(retained_frame.iloc[selected],runtime)
    selected_y=torch.as_tensor(retained_y[selected],dtype=torch.float32,device=runtime.device)
    fresh_references={'selected_rows':scores(runtime.forward_tokens(selected_tokens,selected_y,query,
                                                                  len(vocabulary)),y_test,len(vocabulary))}
    full_tokens=encoder.encode(retained_frame,runtime)
    full_y=torch.as_tensor(retained_y,dtype=torch.float32,device=runtime.device)
    server=SparseContextServer(runtime)
    with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
        server.build_cache(full_tokens,full_y)
        full_lp=server.query_forward(query,len(vocabulary))[0].float()
    fresh_references['cached_full_context']=scores(full_lp,y_test,len(vocabulary))
    del server,full_tokens,full_y,full_lp,selected_tokens,selected_y
    joint,_=compile_leaf(runtime,encoder,retained_frame,retained_y,leaf_id='joint',
                         seed=seed*10000+9003,levels=tuple(config['levels']),steps=config['steps'])
    fresh_references['retained_data_recompile']=scores(runtime.forward_tokens(joint.tokens,joint.labels,
                                                        query,len(vocabulary)),y_test,len(vocabulary))
    output_key=condition_key(name,seed,order)
    artifact=args.output_dir/'artifacts'/f'{output_key}.pkl'
    artifact_bytes=memory.export(artifact)
    # The new artifact retains ALL four original-budget leaves for replay of
    # both the root and union diagnostics; it contains no raw training rows.
    probe_frame=test_frame.iloc[:32]
    probe_root=memory.predict(probe_frame,runtime,512).cpu().numpy()
    probe_union=runtime.forward_tokens(union_tokens,union_labels,
                    encoder.encode(probe_frame,runtime),len(vocabulary)).cpu().numpy()
    with artifact.with_suffix('.probe.pkl').open('wb') as f:
        pickle.dump({'raw_test_frame':probe_frame,'root_log_probs':probe_root,
                     'union_log_probs':probe_union},f,protocol=5)
    loaded=DeploymentMemory.load(artifact,runtime.device)
    loaded_leaves=[loaded.leaves[k] for k in sorted(loaded.leaves)]
    loaded_union=torch.cat([leaf.tokens for leaf in loaded_leaves])
    loaded_labels=torch.cat([leaf.labels for leaf in loaded_leaves])
    reload_errors={'root':float(np.max(np.abs(loaded.predict(probe_frame,runtime,512).cpu().numpy()-probe_root))),
        'union':float(np.max(np.abs(runtime.forward_tokens(loaded_union,loaded_labels,
            loaded.encoder.encode(probe_frame,runtime),loaded.n_classes).cpu().numpy()-probe_union)))}
    if any(value>1e-6 for value in reload_errors.values()):
        raise AssertionError(f'Saved-state inference failed replay: {reload_errors}')
    rows=[]
    common={'dataset':name,'fold':0,'seed':seed,'order':order,'n_test':len(y_test),
            'n_classes':len(vocabulary),'calibration_sha256':observed_calibration,
            'primary_root_reproduced':primary_reproduction_passed,'saved_state_reproduced':True,
            'protocol_id':protocol['protocol_id']}
    for arm,k,metrics,source in [('merged_root_512',512,root_metrics,'recomputed'),
                               ('concatenated_leaves_2048',2048,union_metrics,'recomputed')]:
        rows.append({**common,'arm':arm,'k':k,'source':source,**metrics})
    for arm in ['selected_rows','retained_data_recompile','cached_full_context']:
        rows.append({**common,'arm':arm,'k':0 if arm=='cached_full_context' else 512,
                     'source':'fresh_same_calibration',**fresh_references[arm]})
    return {'dataset':name,'seed':seed,'order':order,'condition_key':output_key,
            'protocol_id':protocol['protocol_id'],'condition_complete':True,
            'root_reproduction_errors':reproduction,'reproduction_tolerances':limits,
            'primary_root_reproduction_passed':primary_reproduction_passed,
            'all_surviving_leaf_fingerprints_equal':all(leaf['matches_saved_surviving_leaf'] for leaf in diagnostics[1:]),
            'saved_state_reload_errors':reload_errors,'artifact':str(artifact),
            'artifact_bytes':artifact_bytes,'leaves':diagnostics,'rows':rows}


def main():
    args=options()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'conditions').mkdir(exist_ok=True)
    deployment=json.loads((args.deployment_dir/'deployment_metadata.json').read_text())
    # The imported recipe must still be byte-for-byte the primary recipe.
    for name,expected in deployment['source_sha256'].items():
        if sha(ROOT/name)!=expected:
            raise RuntimeError(f'Locked deployment source changed: {name}')
    names=deployment['datasets'][:1] if args.smoke else deployment['datasets']
    seeds=[41] if args.smoke else deployment['arguments']['seeds']
    orders=['iid'] if args.smoke else deployment['arguments']['orders']
    protocol={'version':'merge_full_leaf_union_diagnostic_v2_fresh_references','smoke':args.smoke,
              'datasets':names,'seeds':seeds,'orders':orders,'deployment_protocol':deployment,
              'primary_csv_sha256':sha(args.deployment_dir/'deployment_raw.csv'),
              'source_sha256':{n:sha(ROOT/n) for n in ['benchmark_merge_diagnostic_revision.py',
                  'deployment_memory_revision.py','benchmark_deployment_revision.py','frame_preprocessing.py',
                  'latent_context_runtime.py','tabarena_suite.py','sparse_context_runtime.py']},
              'comparisons':'2048 union vs merged512 from the SAME fresh4leaves; fresh joint512/full/selected512 references only; original root drift diagnostic, never selection',
              'limits':'unequal budget diagnostic; no timing or exhaustive causal isolation claims',
              'leaf_analysis':'independent leaf AUC on same test set and shard/slot class counts',
              'runtime_status':'quality-only; GPU overlap authorized',
              'training_replay':'Same-seed BF16 training is not bitwise reproducible; no replay selected by agreement. Saved-artifact inference must reproduce within1e-6.',
              'repeat_evidence':{name:sha(ROOT/name) for name in [
                  'results/review_revision/merge_replay_probe.log',
                  'results/review_revision/merge_repeat_leaf_probe.log']},
              'torch':torch.__version__}
    protocol['protocol_id']=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    protocol_path=args.output_dir/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:
        raise RuntimeError('Refusing to resume a changed diagnostic protocol; use a new directory')
    atomic_json(protocol,protocol_path)
    primary=pd.read_csv(args.deployment_dir/'deployment_raw.csv')
    datasets=build_tabarena_datasets(subset=names,verbose=False)
    if set(datasets)!=set(names):
        raise AssertionError('Incomplete source dataset cohort')
    runtime=TabDPTLatentRuntime()
    completed=[]
    errors=0
    for name,seed,order in itertools.product(names,seeds,orders):
        key=condition_key(name,seed,order)
        path=args.output_dir/'conditions'/f'{key}.json'
        if path.exists():
            r=json.loads(path.read_text())
            if (r.get('condition_complete') and r.get('protocol_id')==protocol['protocol_id']
                    and len(r.get('rows',[]))==5 and Path(r['artifact']).exists()):
                completed.append(r)
                continue
        try:
            r=run_condition(args,protocol,primary,runtime,datasets[name],name,seed,order)
            atomic_json(r,path)
            completed.append(r)
            values={row['arm']:row['auc'] for row in r['rows']}
            print(json.dumps({'complete':len(completed),'expected':len(names)*len(seeds)*len(orders),
                              'condition':key,'auc':values,'root_errors':r['root_reproduction_errors']}),flush=True)
        except Exception as exc:
            errors+=1
            with (args.output_dir/'errors.jsonl').open('a') as f:
                f.write(json.dumps({'condition':key,'error':str(exc),'traceback':traceback.format_exc()})+'\n')
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    rows=[row for result in completed for row in result['rows']]
    out=args.output_dir/'results.csv'
    temporary=out.with_suffix('.csv.tmp')
    pd.DataFrame(rows).to_csv(temporary,index=False)
    os.replace(temporary,out)
    print(f'Complete conditions={len(completed)}, results={len(rows)}, errors={errors}',flush=True)
    return 1 if errors or len(completed)!=len(names)*len(seeds)*len(orders) else 0


if __name__=='__main__':
    raise SystemExit(main())
