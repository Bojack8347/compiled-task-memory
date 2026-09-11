#!/usr/bin/env python3
"""Clean, matched-pool classification rerun for the September 2026 review.

Every arm gets the entire same outer training split. Frame preprocessing is
training-only; tree tuning refits preprocessing within its holdout. Results
live separately from the historical campaign and are never joined to it for
significance tests. GPU quality runs are deliberately separate from CPU trees.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

from benchmark_context_sweep import predictive_metrics
from benchmark_context_depth_grid import fixed_subset, nested_stratified_indices, set_global_seed
from tabarena_suite import build_tabarena_datasets
from frame_preprocessing import PREPROCESSING_VERSION

ROOT = Path(__file__).resolve().parent


def args_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--families', nargs='+', choices=['tabdpt', 'tabicl', 'trees'],
                   default=['tabdpt', 'tabicl'])
    p.add_argument('--folds', nargs='+', type=int, default=[0])
    p.add_argument('--seeds', nargs='+', type=int, default=[41, 42, 43])
    p.add_argument('--datasets', nargs='+')
    p.add_argument('--k', type=int, default=512)
    p.add_argument('--steps', type=int, default=100)
    p.add_argument('--test-cap', type=int, default=2000)
    p.add_argument('--trials', type=int, default=10)
    p.add_argument('--output', type=Path, default=ROOT/'results/review_revision/clean_static_raw.csv')
    return p.parse_args()


def probabilities(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-9, 1)
    return p / p.sum(axis=1, keepdims=True)


def sync():
    torch.cuda.synchronize()


def batch_indices(n, seed, steps, batch=512):
    """O(B) independent draws with replacement; identical across paired arms."""
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        yield torch.randint(n, (min(batch, n),), generator=g)


def compile_dpt(runtime, data, init, steps, seed, teacher=None):
    idx = torch.as_tensor(init, device=runtime.device)
    slots = torch.nn.Parameter(data.pool_tokens[idx].detach().clone())
    labels = data.pool_y_dev[idx].detach().clone()
    optimizer = torch.optim.Adam([slots], lr=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0015)
    sync(); start = time.perf_counter()
    for sample in batch_indices(len(data.y_pool), seed, steps):
        sample = sample.to(runtime.device)
        lp = runtime.forward_tokens(slots, labels, data.pool_tokens[sample],
                                    data.n_classes, enable_grad=True)
        loss = torch.nn.functional.nll_loss(lp, data.pool_y_dev[sample].long())
        if teacher is not None:
            t = teacher[sample]
            loss = loss + (t.exp() * (t-lp)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([slots], 1.)
        optimizer.step(); schedule.step()
    sync()
    return slots.detach(), labels, time.perf_counter()-start


def compile_icl(runtime, task, init, steps, seed, teacher=None):
    baked = runtime.bake_labels(task.R_train, task.y_train)
    idx = torch.as_tensor(init, device=runtime.device)
    slots = torch.nn.Parameter(baked[idx].detach().clone())
    optimizer = torch.optim.Adam([slots], lr=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0015)
    sync(); start = time.perf_counter()
    for sample in batch_indices(len(task.y_train), seed, steps):
        sample = sample.to(runtime.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            r = torch.cat([slots[None], task.R_train[sample][None]], dim=1)
            logits = runtime.icl_direct(r, len(slots))[0, :, :task.n_classes]
        lp = logits.float().log_softmax(-1)
        loss = torch.nn.functional.nll_loss(lp, task.y_train[sample].long())
        if teacher is not None:
            t = teacher[sample]
            loss = loss + (t.exp()*(t-lp)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([slots], 1.)
        optimizer.step(); schedule.step()
    sync()
    return slots.detach(), time.perf_counter()-start


def teacher_dpt(runtime, data):
    out = torch.empty(len(data.y_pool), data.n_classes, device=runtime.device)
    for context, query in StratifiedKFold(2, shuffle=True, random_state=1234).split(
            np.zeros(len(data.y_pool)), data.y_pool):
        ci = torch.as_tensor(context, device=runtime.device)
        qi = torch.as_tensor(query, device=runtime.device)
        out[qi] = runtime.forward_tokens(data.pool_tokens[ci], data.pool_y_dev[ci],
                                          data.pool_tokens[qi], data.n_classes)
    return out.detach()


def teacher_icl(runtime, task):
    baked = runtime.bake_labels(task.R_train, task.y_train)
    out = torch.empty(len(task.y_train), task.n_classes, device=runtime.device)
    y = task.y_train.cpu().numpy()
    for context, query in StratifiedKFold(2, shuffle=True, random_state=1234).split(
            np.zeros(len(y)), y):
        ci = torch.as_tensor(context, device=runtime.device)
        qi = torch.as_tensor(query, device=runtime.device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            r = torch.cat([baked[ci][None], task.R_train[qi][None]], dim=1)
            logits = runtime.icl_direct(r, len(ci))[0, :, :task.n_classes]
        out[qi] = logits.float().log_softmax(-1)
    return out.detach()


def prepare_dpt(runtime, bundle, Xq, seed):
    from tabdpt.utils import generate_random_permutation, pad_x
    scaler = StandardScaler().fit(bundle.X_train)
    perm = generate_random_permutation(bundle.X_train.shape[1], seed).numpy()
    X = np.concatenate([bundle.X_train, Xq])
    X = scaler.transform(X).astype(np.float32)[:, perm]
    X = pad_x(torch.from_numpy(X).to(runtime.device), runtime.max_features)
    Z = runtime.encode_rows(runtime.model_preprocess(X, len(bundle.y_train)))
    n = len(bundle.y_train)
    return SimpleNamespace(pool_tokens=Z[:n], test_tokens=Z[n:],
                           y_pool=bundle.y_train,
                           pool_y_dev=torch.as_tensor(bundle.y_train, device=runtime.device).float(),
                           n_classes=len(np.unique(bundle.y_train)))


def tree_predict(bundle, Xq, kind, tuned, trials):
    from frame_preprocessing import fit_frame_preprocessor
    from xgboost import XGBClassifier
    from catboost import CatBoostClassifier
    def make(params=None):
        params = params or {}
        if kind == 'xgb':
            return XGBClassifier(n_estimators=300, tree_method='hist', n_jobs=10,
                                 random_state=42, **params)
        return CatBoostClassifier(iterations=1000, verbose=False, thread_count=10,
                                  random_seed=42, allow_writing_files=False, **params)
    best = {}
    if tuned:
        a, b = train_test_split(np.arange(len(bundle.y_train)), test_size=.25,
                                stratify=bundle.y_train, random_state=42)
        if bundle.raw_X_train is None:
            raise RuntimeError('Raw frame required for leakage-free tuning')
        prep = fit_frame_preprocessor(bundle.raw_X_train.iloc[a], max_features=100)
        Xa, Xb = prep.transform(bundle.raw_X_train.iloc[a]), prep.transform(bundle.raw_X_train.iloc[b])
        rng, score_best = np.random.default_rng(42), -np.inf
        for _ in range(trials):
            if kind == 'xgb':
                params = dict(max_depth=int(rng.choice([4,6,8,10])),
                              learning_rate=float(10**rng.uniform(-2,-.5)),
                              subsample=float(rng.uniform(.6,1)),
                              colsample_bytree=float(rng.uniform(.6,1)))
            else:
                params = dict(depth=int(rng.choice([4,6,8])),
                              learning_rate=float(10**rng.uniform(-2,np.log10(.3))),
                              l2_leaf_reg=float(10**rng.uniform(0,1)))
            model = make(params).fit(Xa, bundle.y_train[a])
            _, score, _ = predictive_metrics(bundle.y_train[b], probabilities(model.predict_proba(Xb)))
            if score > score_best:
                best, score_best = params, score
    model = make(best).fit(bundle.X_train, bundle.y_train)
    return probabilities(model.predict_proba(Xq)), best


def main():
    args = args_parser()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    meta = args.output.with_suffix('.metadata.json')
    protocol = {'version':'train_only_matched_pool_v1', 'families':args.families,
                'preprocessing_version':PREPROCESSING_VERSION,
                'folds':args.folds, 'seeds':args.seeds, 'datasets':args.datasets,
                'k':args.k, 'steps':args.steps, 'test_cap':args.test_cap,
                'trials':args.trials, 'sampling':'with_replacement_O(B)',
                'pool':'entire outer training split, no calibration',
                'teacher':'2-fold stratified OOF at ICL stage',
                'precision':'BF16', 'timing':'quality campaign; no serving claims',
                'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if meta.exists() and json.loads(meta.read_text()) != protocol:
        raise RuntimeError('Refusing to resume with different protocol/code; use a new output path')
    meta.write_text(json.dumps(protocol, indent=2)+'\n')
    rows = pd.read_csv(args.output).to_dict('records') if args.output.exists() else []
    done = {(r['dataset'],r['fold'],r['seed'],r['arm']) for r in rows}
    errors = 0
    for fold in args.folds:
        bundles = build_tabarena_datasets(fold=fold, subset=args.datasets, verbose=True)
        if not bundles:
            raise RuntimeError('No clean datasets loaded')
        for name, bundle in sorted(bundles.items()):
            if getattr(bundle, 'preprocessing_version', None) != PREPROCESSING_VERSION:
                raise RuntimeError('Refusing a legacy or unversioned dataset bundle')
            Xq, yq = fixed_subset(bundle.X_test, bundle.y_test, args.test_cap, seed=4040)
            Xq = np.ascontiguousarray(Xq, np.float32)
            def emit(arm, seed, p, prep=0., teacher=0., optimize=0., extra=None):
                acc, auc, ll = predictive_metrics(yq, probabilities(p))
                row = dict(dataset=name, fold=fold, seed=seed, arm=arm, k=args.k,
                           n_train=len(bundle.y_train), n_test=len(yq), test_auc=auc,
                           test_acc=acc, test_logloss=ll, prepare_seconds=prep,
                           teacher_seconds=teacher, optimize_seconds=optimize,
                           fit_seconds=prep+teacher+optimize, protocol=protocol['version'],
                           extra=json.dumps(extra or {}, sort_keys=True))
                rows.append(row); done.add((name,fold,seed,arm))
                pd.DataFrame(rows).to_csv(args.output,index=False)
                print(f'{name}/f{fold}/s{seed}/{arm} AUC={auc:.5f}',flush=True)
            for family in args.families:
                for seed in ([42] if family=='trees' else args.seeds):
                    arms = ([f'{a}_{t}' for a in ['xgb','catboost'] for t in ['default','tuned']]
                            if family=='trees' else [f'{family}_{a}' for a in ['full','rows','ce','ce_kl']])
                    if all((name,fold,seed,a) in done for a in arms):
                        continue
                    try:
                        set_global_seed(seed)
                        if family=='trees':
                            for kind in ['xgb','catboost']:
                                for tuned in [False,True]:
                                    arm=f'{kind}_{"tuned" if tuned else "default"}'
                                    if (name,fold,seed,arm) in done: continue
                                    start=time.perf_counter()
                                    p,params=tree_predict(bundle,Xq,'xgb' if kind=='xgb' else 'cat',tuned,args.trials)
                                    emit(arm,seed,p,optimize=time.perf_counter()-start,extra=params)
                            continue
                        gc.collect(); torch.cuda.empty_cache()
                        start=time.perf_counter()
                        if family=='tabdpt':
                            from latent_context_runtime import TabDPTLatentRuntime
                            runtime=TabDPTLatentRuntime()
                            data=prepare_dpt(runtime,bundle,Xq,seed)
                            labels=data.y_pool
                            def predict(slots=None,sy=None):
                                if slots is None: slots,sy=data.pool_tokens,data.pool_y_dev
                                return runtime.forward_tokens(slots,sy,data.test_tokens,data.n_classes).exp().cpu().numpy()
                        else:
                            from tabicl_latent_runtime import TabICLLatentRuntime
                            runtime=TabICLLatentRuntime();runtime.clf.random_state=seed
                            data=runtime.fit_capture(bundle.X_train,bundle.y_train,Xq)
                            labels=data.y_train.cpu().numpy().astype(int)
                            def predict(slots=None,sy=None):
                                return runtime.query_logits(Xq,slots)
                        sync(); prep=time.perf_counter()-start
                        init=nested_stratified_indices(labels,min(args.k,len(labels)-1),seed)
                        ix=torch.as_tensor(init,device=runtime.device)
                        if (name,fold,seed,f'{family}_full') not in done:
                            emit(f'{family}_full',seed,predict(),prep=prep)
                        if (name,fold,seed,f'{family}_rows') not in done:
                            if family=='tabdpt': z,sy=data.pool_tokens[ix],data.pool_y_dev[ix]
                            else: z,sy=runtime.bake_labels(data.R_train,data.y_train)[ix],None
                            emit(f'{family}_rows',seed,predict(z,sy),prep=prep)
                        teacher=None; teacher_s=0.
                        for use_teacher in [False,True]:
                            arm=f'{family}_{"ce_kl" if use_teacher else "ce"}'
                            if (name,fold,seed,arm) in done:continue
                            if use_teacher:
                                sync();t=time.perf_counter()
                                teacher=teacher_dpt(runtime,data) if family=='tabdpt' else teacher_icl(runtime,data)
                                sync();teacher_s=time.perf_counter()-t
                            if family=='tabdpt':
                                z,sy,elapsed=compile_dpt(runtime,data,init,args.steps,seed*1000,teacher)
                            else:
                                z,elapsed=compile_icl(runtime,data,init,args.steps,seed*1000,teacher);sy=None
                            emit(arm,seed,predict(z,sy),prep=prep,teacher=teacher_s,optimize=elapsed)
                        del runtime,data,teacher,z
                        gc.collect();torch.cuda.empty_cache()
                    except Exception as exc:
                        errors+=1
                        detail=dict(dataset=name,fold=fold,seed=seed,family=family,
                                    error=str(exc),traceback=traceback.format_exc())
                        with args.output.with_suffix('.errors.jsonl').open('a') as f:
                            f.write(json.dumps(detail)+'\n')
                        print(detail['traceback'],flush=True)
    print(f'Complete: {len(rows)} rows; {errors} errors; {args.output}',flush=True)
    return 1 if errors else 0


if __name__=='__main__':
    raise SystemExit(main())
