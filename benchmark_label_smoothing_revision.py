#!/usr/bin/env python3
"""Separate confidence-matched smoothing control; never modifies primary logs."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

import benchmark_clean_revision as modern
import benchmark_matched_context_revision as matched
from label_smoothing_revision import confidence_matched_targets, gradient_check
from tabarena_suite import build_tabarena_datasets
from tunetables_matched_runtime import FrozenTuneTablesRuntime, compile_context, stratified_indices

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'results/review_revision'
MATCHED = BASE / 'matched_context/da511c696d054bb4'
FAMILIES = ['v1_feature', 'v1_embedding', 'tabdpt', 'tabicl']
FIELDS = ['protocol_id', 'dataset', 'fold', 'seed', 'family', 'arm', 'objective', 'k',
          'steps', 'n_train', 'n_test', 'n_classes', 'alpha',
          'teacher_mean_correct_probability', 'test_auc', 'test_acc', 'test_logloss',
          'reference_ce_auc', 'reference_ce_kl_auc', 'historical_ce_auc', 'historical_ce_kl_auc', 'prepare_seconds',
          'optimize_seconds', 'baseline_protocol', 'artifact_directory']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def raw_sha(bundle):
    h = hashlib.sha256()
    for frame in [bundle.raw_X_train, bundle.raw_X_test]:
        h.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    h.update(np.asarray(bundle.y_train).tobytes())
    h.update(np.asarray(bundle.y_test).tobytes())
    return h.hexdigest()


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--families', nargs='+', choices=FAMILIES, default=FAMILIES)
    p.add_argument('--datasets', nargs='+')
    p.add_argument('--seeds', nargs='+', type=int, default=[41, 42, 43])
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--verify-primary', action='store_true', help='Replay original CE+KL before the control')
    p.add_argument('--output-dir', type=Path, default=BASE/'label_smoothing')
    return p.parse_args()


def validate_sources():
    mp = json.loads((MATCHED/'protocol.json').read_text())
    for file, digest in mp['source_sha256'].items():
        assert sha(ROOT/file) == digest, f'Historical matched source changed: {file}'
    for file, digest in json.loads((BASE/'clean_source_manifest.json').read_text())['sha256'].items():
        assert sha(ROOT/file) == digest, f'Historical modern source changed: {file}'
    checkpoint = BASE/'assets'/mp['checkpoint_filename']
    assert sha(checkpoint) == mp['checkpoint_sha256']
    checkpoints = {'v1': mp['checkpoint_sha256']}
    for row in json.loads((BASE/'modern_checkpoint_manifest.json').read_text())['checkpoints']:
        assert sha(row['workspace_path']) == row['sha256']
        checkpoints[Path(row['workspace_path']).name] = row['sha256']
    return mp, checkpoint, checkpoints


def v1_cell(runtime, bundle, name, seed, steps):
    source = MATCHED/'artifacts'/name/str(seed)
    assert (source/'dataset_sha256.txt').read_text() == raw_sha(bundle)
    splits = np.load(source/'split_indices.npz')
    expected_fit, expected_val = train_test_split(np.arange(len(bundle.y_train)), test_size=.15,
                                                random_state=seed+171, stratify=bundle.y_train)
    np.testing.assert_array_equal(splits['fit'], expected_fit)
    np.testing.assert_array_equal(splits['validation'], expected_val)
    with (source/'preprocessing.pkl').open('rb') as handle:
        prep, scaler = pickle.load(handle)
    X = runtime.tensor(scaler.transform(prep.transform(bundle.raw_X_train.iloc[splits['fit']])))
    queries = runtime.tensor(scaler.transform(prep.transform(bundle.raw_X_test.iloc[splits['test']])))
    y = runtime.tensor(bundle.y_train[splits['fit']], torch.long)
    test_y = bundle.y_test[splits['test']]
    teacher = np.load(source/'oof_teacher.npz')['probabilities']
    initial = np.load(source/'initial_K512.npy')
    np.testing.assert_array_equal(initial, stratified_indices(y.cpu().numpy(), 512, seed))
    rng = np.random.default_rng(seed+481)
    batches = [rng.choice(len(y), min(512,len(y)), replace=False) for _ in range(steps)]
    return dict(runtime=runtime, X=X, queries=queries, y=y, teacher=teacher,
                init=initial, batches=batches, test_y=test_y, source=source,
                fingerprints={'raw_dataset':raw_sha(bundle), 'prepared_train':array_sha(X),
                              'prepared_test':array_sha(queries), 'labels':array_sha(y),
                              'teacher':array_sha(teacher), 'initial':array_sha(initial),
                              'batches':array_sha(np.asarray(batches)),
                              'saved_preprocessor':sha(source/'preprocessing.pkl'),
                              'saved_splits':sha(source/'split_indices.npz')})


def modern_cell(family, bundle, seed, steps):
    modern.set_global_seed(seed)
    Xq, test_y = modern.fixed_subset(bundle.X_test,bundle.y_test,2000,seed=4040)
    Xq = np.ascontiguousarray(Xq,np.float32)
    if family == 'tabdpt':
        from latent_context_runtime import TabDPTLatentRuntime
        runtime = TabDPTLatentRuntime()
        data = modern.prepare_dpt(runtime,bundle,Xq,seed)
        labels = data.y_pool
        teacher_log = modern.teacher_dpt(runtime,data)
        y = data.pool_y_dev.long()
        prepared = data.pool_tokens
    else:
        from tabicl_latent_runtime import TabICLLatentRuntime
        runtime = TabICLLatentRuntime(); runtime.clf.random_state=seed
        data = runtime.fit_capture(bundle.X_train,bundle.y_train,Xq)
        labels = data.y_train.cpu().numpy().astype(int)
        teacher_log = modern.teacher_icl(runtime,data)
        y = data.y_train.long()
        prepared = data.R_train
    init = modern.nested_stratified_indices(labels,min(512,len(labels)-1),seed)
    batches = list(modern.batch_indices(len(labels),seed*1000,steps))
    teacher = teacher_log.exp().cpu().numpy()
    return dict(runtime=runtime,data=data,Xq=Xq,y=y,teacher=teacher,teacher_log=teacher_log,
                init=init,batches=batches,test_y=test_y,
                fingerprints={'raw_dataset':raw_sha(bundle),'prepared_train':array_sha(prepared),
                              'prepared_test_frame':array_sha(Xq),'labels':array_sha(y),
                              'teacher':array_sha(teacher),'initial':array_sha(init),
                              'batches':array_sha(torch.stack(batches))})


def fit(family, cell, teacher, steps):
    runtime = cell['runtime']
    if family.startswith('v1_'):
        space = family.removeprefix('v1_')
        values, labels, _ = compile_context(runtime,cell['X'],cell['y'],teacher,
                                            cell['init'],cell['batches'],space,1.,.03)
        return values,labels
    if family == 'tabdpt':
        values,labels,_ = modern.compile_dpt(runtime,cell['data'],cell['init'],steps,cell['seed']*1000,teacher)
        return values,labels
    values,_ = modern.compile_icl(runtime,cell['data'],cell['init'],steps,cell['seed']*1000,teacher)
    return values,None


def predict(family,cell,values,labels):
    runtime=cell['runtime']; classes=cell['teacher'].shape[1]
    if family.startswith('v1_'):
        return runtime.predict(values,labels,cell['queries'],classes,family.removeprefix('v1_')).cpu().numpy()
    if family=='tabdpt':
        return runtime.forward_tokens(values,labels,cell['data'].test_tokens,classes).exp().cpu().numpy()
    return runtime.query_logits(cell['Xq'],values)


def runtime_gradient_check(family,cell,replacement,alpha):
    runtime=cell['runtime']; device=runtime.device
    ix=torch.as_tensor(cell['init'],device=device)
    sample=torch.as_tensor(cell['batches'][0][:32],device=device)
    classes=cell['teacher'].shape[1]
    if family.startswith('v1_'):
        space=family.removeprefix('v1_')
        init=runtime.encode(cell['X'][ix]).detach() if space=='embedding' else cell['X'][ix].detach()
        slots=init.clone().requires_grad_(True)
        fn=runtime.forward_tokens if space=='embedding' else runtime.forward_features
        lp=fn(slots,cell['y'][ix],cell['X'][sample],classes).log_softmax(-1)
    elif family=='tabdpt':
        data=cell['data'];slots=data.pool_tokens[ix].detach().clone().requires_grad_(True)
        lp=runtime.forward_tokens(slots,data.pool_y_dev[ix],data.pool_tokens[sample],classes,precision='fp32',enable_grad=True)
    else:
        data=cell['data'];slots=runtime.bake_labels(data.R_train,data.y_train)[ix].detach().clone().requires_grad_(True)
        with torch.autocast('cuda',enabled=False):
            merged=torch.cat([slots[None],data.R_train[sample][None]],dim=1)
            logits=runtime.icl_direct(merged,len(slots))[0,:,:classes]
        lp=logits.float().log_softmax(-1)
    result=gradient_check(lp,cell['y'][sample],replacement[sample],alpha,[slots])
    result['gradient_check_precision']='FP32 diagnostic forward; original training precision unchanged'
    assert result['gradient_norm'] > 0
    assert all(not p.requires_grad and p.grad is None for p in runtime.model.parameters())
    return result


def reference_rows(family,name,seed,frames):
    source='matched' if family.startswith('v1_') else 'modern'
    prefix=family.removeprefix('v1_') if source=='matched' else family
    frame=frames[source]
    selected=frame[(frame.dataset==name)&(frame.seed==seed)&(frame.fold==0)]
    out={}
    for suffix in ['ce','ce_kl']:
        rows=selected[selected.arm==prefix+'_'+suffix]
        assert len(rows)==1
        out[suffix]=rows.iloc[0]
    return out


def main():
    args=args_parser();torch.set_num_threads(4)
    if args.verify_primary and args.steps!=100:
        raise ValueError('Primary replay requires exactly 100 steps')
    mp,checkpoint,checkpoints=validate_sources()
    names=sorted(args.datasets or mp['datasets'])
    assert set(names)<=set(mp['datasets']) and set(args.seeds)<=set(mp['seeds'])
    files=['benchmark_label_smoothing_revision.py','label_smoothing_revision.py','test_label_smoothing_revision.py',
           'benchmark_matched_context_revision.py','tunetables_matched_runtime.py',
           'benchmark_clean_revision.py','latent_context_runtime.py','tabicl_latent_runtime.py',
           'frame_preprocessing.py','tabarena_suite.py']
    baselines={'matched':MATCHED/'results.csv','modern':BASE/'clean_models_raw.csv'}
    protocol={'version':'teacher_confidence_matched_uniform_smoothing_v2',
              'datasets':names,'seeds':sorted(args.seeds),'families':sorted(args.families),
              'fold':0,'k':512,'steps':args.steps,
              'expected_cells':len(names)*len(args.seeds)*sum(1 if f.startswith('v1_') else 3 for f in args.families),
              'expected_control_cells':len(names)*len(args.seeds)*len(args.families),
              'expected_fresh_reference_cells':len(names)*len(args.seeds)*sum(0 if f.startswith('v1_') else 2 for f in args.families),
              'fresh_modern_references':True,
              'modern_pairing':'fresh CE/CEKL/LS triplets; historical optimized modern scores used only for drift diagnostics',
              'numerical_reproducibility':'v1 exact replay; modern same-input training is numerically nondeterministic; no best-of-replays',
              'alpha_rule':'.5*mean_training_OOF(1-q_y)/(1-1/C)',
              'objective':'2*CE((1-alpha)*onehot+alpha/C,p)',
              'scope':'one dataset-level teacher-confidence-matched uniform smoothing control; alpha retains one OOF aggregate',
              'optimizer':'reuse frozen CE+KL loops, replacing only teacher targets; same init/batches/lr/clip/schedule',
              'v1_pool':'saved original85%pool/split/preprocessing/OOFtargets',
              'modern_pool':'entire outer training pool; exact original OOF at ICL stage regenerated',
              'evaluation':'unchanged original per-runtime prediction/temperature; no test tuning',
              'training_precision':'FP32 v1; unchanged BF16 modern; FP32 objective-gradient diagnostics only',
              'validation_evidence':'label_smoothing_smoke_v3/f6035cfdaba5d834/completion_audit.json; label_smoothing_replay_diagnostic.json',
              'timing':'quality-only; may overlap merge diagnostic, no runtime claims',
              'verify_primary':args.verify_primary,'checkpoint_sha256':checkpoints,
              'baseline_sources':{k:{'path':str(v.relative_to(ROOT)),'sha256':sha(v)} for k,v in baselines.items()},
              'source_sha256':{f:sha(ROOT/f) for f in files},'torch':torch.__version__,'numpy':np.__version__}
    pid=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()[:16]
    output=args.output_dir.resolve()/pid;output.mkdir(parents=True,exist_ok=True)
    metadata=output/'protocol.json'
    if metadata.exists(): assert json.loads(metadata.read_text())==protocol
    else: metadata.write_text(json.dumps(protocol,indent=2)+'\n')
    table=output/'results.csv'
    prior=pd.read_csv(table) if table.exists() else None
    done=set(zip(prior.dataset,prior.seed,prior.family,prior.objective)) if prior is not None else set()
    saved_rows={} if prior is None else {(r['dataset'],r['seed'],r['family'],r['objective']):r for r in prior.to_dict('records')}
    frames={k:pd.read_csv(v) for k,v in baselines.items()}
    bundles=build_tabarena_datasets(subset=names,fold=0,max_train=16000,verbose=False)
    assert sorted(bundles)==names
    print(f'Protocol {pid}: expected {protocol["expected_cells"]}; {table}',flush=True)
    v1_runtime=FrozenTuneTablesRuntime(checkpoint,'cuda') if any(f.startswith('v1_') for f in args.families) else None
    errors=0
    for name,bundle in sorted(bundles.items()):
        for seed in args.seeds:
            cached_v1=None
            for family in args.families:
                objectives=['confidence_matched_ls'] if family.startswith('v1_') else ['ce','ce_kl','confidence_matched_ls']
                if all((name,seed,family,o) in done for o in objectives): continue
                try:
                    matched.set_seed(seed);start=time.perf_counter()
                    if family.startswith('v1_'):
                        if cached_v1 is None: cached_v1=v1_cell(v1_runtime,bundle,name,seed,args.steps)
                        cell=cached_v1
                    else: cell=modern_cell(family,bundle,seed,args.steps)
                    cell['seed']=seed
                    prepare_seconds=time.perf_counter()-start
                    artifact=output/'artifacts'/name/str(seed)/family
                    artifact.mkdir(parents=True,exist_ok=True)
                    replacement,info=confidence_matched_targets(cell['teacher'],cell['y'].cpu().numpy())
                    r=torch.as_tensor(replacement,device=cell['runtime'].device)
                    control_targets=r if family.startswith('v1_') else r.clamp_min(1e-30).log()
                    historical=reference_rows(family,name,seed,frames)
                    (artifact/'control.json').write_text(json.dumps(info,indent=2)+'\n')
                    fingerprint_path=artifact/'fingerprints.json'
                    if fingerprint_path.exists():
                        assert json.loads(fingerprint_path.read_text())==cell['fingerprints'], 'Prepared inputs changed on resume'
                    else:fingerprint_path.write_text(json.dumps(cell['fingerprints'],indent=2)+'\n')
                    np.savez(artifact/'training_inputs.npz',initial=cell['init'],
                             batches=np.asarray([np.asarray(b.cpu() if torch.is_tensor(b) else b) for b in cell['batches']]),
                             original_teacher=cell['teacher'],replacement_teacher=replacement)
                    checks=runtime_gradient_check(family,cell,r,info['alpha'])
                    if args.verify_primary and family.startswith('v1_'):
                        original=torch.as_tensor(cell['teacher'],device=cell['runtime'].device)
                        values,labels=fit(family,cell,original,args.steps)
                        probabilities=predict(family,cell,values,labels)
                        acc,auc,ll=modern.predictive_metrics(cell['test_y'],modern.probabilities(probabilities))
                        observed={'test_auc':auc,'test_acc':acc,'test_logloss':ll}
                        delta={k:abs(v-float(historical['ce_kl'][k])) for k,v in observed.items()}
                        assert max(delta.values())<=2e-5, delta
                        checks['primary_ce_kl_replay_metric_absolute_differences']=delta
                        saved=torch.load(cell['source']/(family.removeprefix('v1_')+'_ce_kl_K512.pt'),map_location='cpu',weights_only=True)
                        checks['primary_saved_context_max_difference']=float((values.cpu()-saved['values']).abs().max())
                        torch.testing.assert_close(values.cpu(),saved['values'],atol=3e-4,rtol=2e-3)
                        del values,labels,probabilities
                    if args.verify_primary and not family.startswith('v1_'):
                        unoptimized={}
                        runtime=cell['runtime'];data=cell['data']
                        ix=torch.as_tensor(cell['init'],device=runtime.device)
                        if family=='tabdpt':
                            full=predict(family,cell,data.pool_tokens,data.pool_y_dev)
                            selected=predict(family,cell,data.pool_tokens[ix],data.pool_y_dev[ix])
                        else:
                            full=runtime.query_logits(cell['Xq'],None)
                            selected=predict(family,cell,runtime.bake_labels(data.R_train,data.y_train)[ix],None)
                        for suffix,prob in [('full',full),('rows',selected)]:
                            original=frames['modern']
                            original=original[(original.dataset==name)&(original.seed==seed)&(original.fold==0)&(original.arm==family+'_'+suffix)].iloc[0]
                            acc,auc,ll=modern.predictive_metrics(cell['test_y'],modern.probabilities(prob))
                            delta={k:abs(v-float(original[k])) for k,v in {'test_auc':auc,'test_acc':acc,'test_logloss':ll}.items()}
                            assert max(delta.values())<=2e-5, delta
                            unoptimized[suffix]=delta
                        checks['historical_unoptimized_replay_absolute_differences']=unoptimized
                        checks['optimized_references']='Fresh CE/CEKL required; original optimized values are diagnostic only'
                    (artifact/'verification.json').write_text(json.dumps(checks,indent=2)+'\n')
                    for objective in objectives:
                        if (name,seed,family,objective) in done:continue
                        targets=control_targets if objective=='confidence_matched_ls' else (cell['teacher_log'] if objective=='ce_kl' else None)
                        modern.sync();start=time.perf_counter()
                        values,labels=fit(family,cell,targets,args.steps)
                        modern.sync();seconds=time.perf_counter()-start
                        probabilities=predict(family,cell,values,labels)
                        acc,auc,ll=modern.predictive_metrics(cell['test_y'],modern.probabilities(probabilities))
                        context_name='context.pt' if objective=='confidence_matched_ls' else 'context_'+objective+'.pt'
                        torch.save({'values':values.cpu(),'labels':None if labels is None else labels.cpu(),
                                    'family':family,'objective':objective,'protocol_id':pid,'alpha':info['alpha']},artifact/context_name)
                        references={}
                        if objective=='confidence_matched_ls':
                            refs=historical if family.startswith('v1_') else {o:saved_rows[(name,seed,family,o)] for o in ['ce','ce_kl']}
                            references={'reference_ce_auc':float(refs['ce']['test_auc']),'reference_ce_kl_auc':float(refs['ce_kl']['test_auc'])}
                        row=dict(protocol_id=pid,dataset=name,fold=0,seed=seed,family=family,
                                 arm=family+'_'+objective,objective=objective,k=512,steps=args.steps,
                                 n_train=len(cell['y']),n_test=len(cell['test_y']),n_classes=cell['teacher'].shape[1],
                                 alpha=info['alpha'],teacher_mean_correct_probability=info['teacher_mean_correct_probability'],
                                 test_auc=auc,test_acc=acc,test_logloss=ll,**references,
                                 historical_ce_auc=float(historical['ce']['test_auc']),historical_ce_kl_auc=float(historical['ce_kl']['test_auc']),
                                 prepare_seconds=prepare_seconds,optimize_seconds=seconds,
                                 baseline_protocol='da511c696d054bb4' if family.startswith('v1_') else pid,
                                 artifact_directory=str(artifact.relative_to(ROOT)))
                        fresh=not table.exists()
                        with table.open('a',newline='') as handle:
                            writer=csv.DictWriter(handle,fieldnames=FIELDS)
                            if fresh: writer.writeheader()
                            writer.writerow(row);handle.flush();os.fsync(handle.fileno())
                        done.add((name,seed,family,objective));saved_rows[(name,seed,family,objective)]=row
                        print(f'OK {name}/s{seed}/{family}/{objective} alpha={info["alpha"]:.5f} AUC={auc:.6f}',flush=True)
                        del values,labels,probabilities
                    del r,control_targets
                    if not family.startswith('v1_'): del cell
                except Exception as exc:
                    errors+=1
                    detail=dict(dataset=name,seed=seed,family=family,error=repr(exc),traceback=traceback.format_exc())
                    with (output/'errors.jsonl').open('a') as handle:handle.write(json.dumps(detail)+'\n')
                    print(detail['traceback'],flush=True)
                finally:
                    gc.collect();torch.cuda.empty_cache()
            cached_v1=None
    print(f'Complete: {len(done)} records; {errors} errors; {table}',flush=True)
    return int(errors>0)


if __name__=='__main__':
    raise SystemExit(main())
