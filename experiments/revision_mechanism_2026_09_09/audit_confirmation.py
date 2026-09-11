#!/usr/bin/env python3
"""Independent CPU validation for the prespecified held-out mechanism replication.

The runner's metrics and inferential helpers are not imported. Implementation
of the finalized artifact schema follows after the protocol is frozen.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd


def require(ok, message):
    if not bool(ok):
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for value in iter(lambda: stream.read(1048576), b''):
            h.update(value)
    return h.hexdigest()


def rank_auc(y, score):
    y = np.asarray(y, dtype=np.int64); score = np.asarray(score)
    require(y.ndim == score.ndim == 1 and len(y) == len(score), 'AUC shape mismatch')
    require(set(np.unique(y)).issubset({0, 1}) and np.isfinite(score).all(), 'Invalid AUC input')
    positive, negative = int(np.count_nonzero(y == 1)), int(np.count_nonzero(y == 0))
    if not positive or not negative:
        return None
    permutation = np.argsort(score, kind='stable')
    ordered = score[permutation]
    starts = np.r_[0, 1 + np.flatnonzero(ordered[1:] != ordered[:-1])]
    stops = np.r_[starts[1:], len(score)]
    rank = np.empty(len(score), dtype=float)
    for start, stop in zip(starts, stops):
        rank[permutation[start:stop]] = (start + stop + 1) / 2
    return float((rank[y == 1].sum() - positive * (positive + 1) / 2) / (positive * negative))


def exact_six_task_bootstrap(values):
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (6,) and np.isfinite(values).all(), 'Expected six finite task effects')
    draws = np.asarray(list(itertools.product(range(6), repeat=6)), dtype=np.int64)
    means = np.sum(values[draws], axis=1) / 6
    low, high = np.percentile(means, [2.5, 97.5], method='linear')
    return {'mean': float(values.mean()), 'ci_low': float(low), 'ci_high': float(high),
            'n_datasets': 6, 'bootstrap_resamples': len(means), 'bootstrap_kind': 'exhaustive_ordered_dataset_resampling',
            'positive_datasets': int(np.count_nonzero(values > 0)),
            'negative_datasets': int(np.count_nonzero(values < 0)),
            'tied_datasets': int(np.count_nonzero(values == 0))}


def one_sided_sign_test(values, direction):
    require(direction in (-1, 1), 'Invalid declared sign direction')
    values = np.asarray(values, dtype=np.float64)
    require(values.ndim == 1 and np.isfinite(values).all(), 'Invalid sign-test effects')
    signed = direction * values
    wins = int(np.count_nonzero(signed > 0)); losses = int(np.count_nonzero(signed < 0))
    n = wins + losses
    probability = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else 1.
    return {'direction': 'positive' if direction == 1 else 'negative', 'expected_sign_datasets': wins,
            'opposite_sign_datasets': losses, 'exact_zero_datasets': int(np.count_nonzero(signed == 0)),
            'effective_nonzero_datasets': n, 'one_sided_exact_p': float(probability),
            'ties': 'exact zero task effects excluded from conditional sign test; retained in mean/bootstrap'}


def holm_two(pvalues):
    require(len(pvalues) == 2 and all(0 <= p <= 1 for p in pvalues.values()), 'Expected two valid primary p-values')
    ordered = sorted(pvalues, key=lambda name: (pvalues[name], name))
    adjusted = {}; running = 0.
    for index, name in enumerate(ordered):
        running = max(running, min(1., (2 - index) * pvalues[name]))
        adjusted[name] = {'raw_one_sided_p': float(pvalues[name]), 'holm_adjusted_p': running,
                          'reject_at_family_alpha_0_05': running <= .05}
    return adjusted

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/review_revision/mechanism_confirmation'
TAGS = ['original_0', 'original_1', 'original_2', 'original_3', 'enrich05_sameinit', 'enrich05_newinit', 'original_0_replay']


def read(path):
    return json.loads(Path(path).read_text())


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        result = {k: z[k].copy() for k in z.files}
    require(all(v.dtype.kind != 'O' and np.isfinite(v).all() for v in result.values()), 'Non-numeric/nonfinite archive: ' + str(path))
    return result


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def array_sha(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(str((value.dtype.str, value.shape)).encode() + value.tobytes()).hexdigest()


def equal(a, b, message):
    require(np.array_equal(a, b), message)


def independent_order(y, k, seed):
    y = np.asarray(y, dtype=np.int64)
    classes, counts = np.unique(y, return_counts=True)
    rng = np.random.default_rng(seed)
    bins = [rng.permutation(np.nonzero(y == value)[0]) for value in classes]
    used = np.zeros(len(classes), dtype=int); chosen = []
    for i in range(min(k, len(y))):
        if i < len(classes):
            group = i
        else:
            priority = (i + 1) * counts / len(y) - used
            priority[used == counts] = -np.inf
            group = int(priority.argmax())
        chosen.append(bins[group][used[group]]); used[group] += 1
    return np.asarray(chosen, dtype=np.int64)


def metrics(lp, y):
    import torch
    lp = np.asarray(lp, dtype=np.float32); y = np.asarray(y, dtype=np.int64)
    require(lp.shape == (len(y), 2) and np.isfinite(lp).all(), 'Invalid binary log probabilities')
    require(np.max(np.abs(np.exp(lp.astype(float)).sum(1) - 1)) < 1e-5, 'Unnormalized log probabilities')
    p = torch.from_numpy(lp.copy()).exp().numpy(); p = p / p.sum(1, keepdims=True)
    margin = lp[:, 1].astype(float) - lp[:, 0].astype(float)
    both = set(np.unique(y)) == {0, 1}
    clipped = np.clip(p, np.finfo(np.float32).eps, 1 - np.finfo(np.float32).eps).astype(float)
    return {'auc': float(np.mean([rank_auc(y == c, p[:, c]) for c in (0, 1)])) if both else None,
            'margin_auc': rank_auc(y, margin), 'accuracy': float(np.mean(p.argmax(1) == y)),
            'log_loss': float(-np.log(clipped[np.arange(len(y)), y]).mean()),
            'nll_lp': float(-lp[np.arange(len(y)), y].astype(float).mean()),
            'class0_nll_lp': float(-lp[y == 0, 0].astype(float).mean()) if np.any(y == 0) else None,
            'class1_nll_lp': float(-lp[y == 1, 1].astype(float).mean()) if np.any(y == 1) else None,
            'positive_probability': float(p[:, 1].mean()), 'confidence': float(p.max(1).mean()),
            'margin_mean': float(margin.mean()), 'margin_std': float(margin.std()),
            'margin_unique_fraction': float(len(np.unique(margin)) / len(margin)),
            'p0_one_fraction': float(np.mean(p[:, 0] == 1)), 'p1_zero_fraction': float(np.mean(p[:, 1] == 0))}


def geometry(tokens, initial):
    x, z = np.asarray(tokens, dtype=float), np.asarray(initial, dtype=float)
    return {'rms_displacement': float(np.sqrt(np.mean((x-z)**2))),
            'mean_token_norm': float(np.linalg.norm(x, axis=1).mean()),
            'initial_mean_token_norm': float(np.linalg.norm(z, axis=1).mean()),
            'mean_cosine_initial': float(np.mean(np.sum(x*z, axis=1)/(np.linalg.norm(x, axis=1)*np.linalg.norm(z, axis=1)+1e-30))),
            'prefix_group_rms': [float(np.sqrt(np.mean((x[a:b]-z[a:b])**2))) for a,b in [(0,128),(128,256),(256,512)]]}


class PreparationAudit:
    def __init__(self):
        self.hash_checks = 0; self.checked_arrays = 0; self.results = []

    def check_hash(self, path, digest):
        require(sha(path) == digest, 'SHA mismatch: ' + str(path)); self.hash_checks += 1

    def check_array(self, actual, expected, label):
        equal(actual, expected, label); self.checked_arrays += 1

    def run(self):
        import sys
        from types import SimpleNamespace
        from sklearn.model_selection import train_test_split
        sys.path.insert(0, str(ROOT))
        from deployment_memory_revision import CalibrationEncoder
        completion = read(BASE / 'prepared/completion.json')
        require(completion['complete'] and completion['eligible_conditions'] == completion['conditions'] == 18, 'Incomplete preparation')
        self.check_hash(BASE / 'selection_manifest.json', completion['selection_sha256'])
        self.check_hash(BASE / 'preparation_protocol.json', completion['preparation_protocol_sha256'])
        protocol = read(BASE / 'preparation_protocol.json'); selection = read(BASE / 'selection_manifest.json')
        require(selection['created_utc'] < protocol['created_utc'] <= completion['created_utc'], 'Selection/preparation ordering')
        self.check_hash(ROOT / 'experiments/revision_mechanism_2026_09_09/data_inventory.json', selection['historical_inventory_sha256'])
        inventory = read(ROOT / 'experiments/revision_mechanism_2026_09_09/data_inventory.json')
        for path, digest in protocol['source_sha256'].items():
            self.check_hash(ROOT / path, digest); self.check_hash(BASE / 'preparation_sources' / path, digest)
        for path, digest in selection['metadata_sha256'].items():
            self.check_hash(BASE / path, digest)
        eligible = [r for r in selection['candidate_rows'] if r['status'] == 'active' and r['n_classes'] == 2 and r['n_rows'] >= 5000 and r['minimum_class_count'] >= 100]
        chosen = sorted(r['openml_id'] for r in eligible)[:6]
        require(chosen == selection['selected_openml_ids'] == [24,1046,1116,1120,1471,1486], 'Metadata selection differs')
        selected = [r for r in selection['candidate_rows'] if r['selected']]
        require(sorted(r['openml_id'] for r in selected) == chosen, 'Selected flags differ')
        import re
        pattern = re.compile(selection['historical_text_search']['pattern'], re.I)
        require(not any(pattern.search(name) for name in inventory['historical_dataset_names']), 'Historical task family reused')
        require(selection['historical_text_search']['candidate_outcome_hits'] == [] and selection['historical_text_search']['name_hits'] == [], 'Prior-use search hits')
        records = {r['condition_key']: r for r in completion['records']}
        for row in selected:
            name, did = row['name'], row['openml_id']
            desc = read(BASE / f'metadata/{did}_description.json')['data_set_description']
            require(int(desc['id']) == did and desc['name'] == name and desc['status'] == 'active', 'Official description identity')
            raw_path = BASE / f'raw/openml_{did}.parquet'; download = read(raw_path.with_suffix('.json'))
            self.check_hash(raw_path, download['sha256'])
            require(selection['created_utc'] <= download['download_started_utc'], 'Raw downloaded before selection')
            original = pd.read_parquet(raw_path)
            features = read(BASE / f'metadata/{did}_features.json')['data_features']['feature']
            ignored = [r['name'] for r in features if r.get('is_ignore') == 'true' or r.get('is_row_identifier') == 'true']
            target = row['target']; require(target == desc['default_target_attribute'], 'Target metadata mismatch')
            available = np.flatnonzero(original[target].notna().to_numpy()).astype(np.int64)
            raw_y = original[target].iloc[available].astype(str).to_numpy()
            train, test = train_test_split(np.arange(len(available)), test_size=.2, stratify=raw_y, random_state=2027)
            if len(train) > 16000:
                train, _ = train_test_split(train, train_size=16000, stratify=raw_y[train], random_state=2027)
            if len(test) > 2000:
                test, _ = train_test_split(test, train_size=2000, stratify=raw_y[test], random_state=2027)
            classes, counts = np.unique(raw_y[train], return_counts=True)
            ordered_classes = sorted(zip(classes, counts), key=lambda pair: (-pair[1], pair[0]))
            mapping = {str(label): i for i, (label, _) in enumerate(ordered_classes)}
            y = np.asarray([mapping[label] for label in raw_y], dtype=np.int64)
            frame = original.drop(columns=[target, *ignored]).iloc[available].reset_index(drop=True)
            train_frame, test_frame = frame.iloc[train].reset_index(drop=True), frame.iloc[test].reset_index(drop=True)
            train_y, test_y, train_pos, test_pos = y[train], y[test], available[train], available[test]
            split = arrays(BASE / f'splits/{name}.npz'); info = read(BASE / f'splits/{name}.json')
            for k, v in dict(train_positions=train_pos, test_positions=test_pos, train_labels=train_y, test_labels=test_y).items():
                self.check_array(split[k], v, name + ' split ' + k)
            require(info['official_ignored_features'] == ignored and info['feature_names'] == list(frame.columns) and info['label_mapping'] == mapping, 'Feature/target roles mismatch')
            require(not np.intersect1d(train_pos, test_pos).size, 'Train/test overlap')
            for seed in [41,42,43]:
                key = f'{name}--s{seed}--classsorted'; record = records[key]
                fixture = BASE / 'prepared' / (key + '.npz'); side = fixture.with_suffix('.json')
                for suffix, path in [('npz', fixture), ('json', side)]:
                    self.check_hash(path, completion['fixtures'][key][suffix + '_sha256'])
                meta = read(side); require(meta == record, 'Record differs from fixture JSON')
                f = arrays(fixture); require(set(f) == set(meta['arrays']) and len(f) == 37, 'Fixture schema')
                for k,v in f.items():
                    require(array_sha(v) == meta['arrays'][k]['sha256'] and list(v.shape) == meta['arrays'][k]['shape'] and str(v.dtype) == meta['arrays'][k]['dtype'], 'Array identity ' + key + ' ' + k)
                cal = independent_order(train_y, 512, seed)
                remaining = np.setdiff1d(np.arange(len(train_y)), cal)
                order = remaining[np.lexsort((train_pos[remaining], train_y[remaining]))]
                parts = np.array_split(order, 4)
                for k,v in dict(test_labels=test_y, test_positions=test_pos, calibration_positions=train_pos[cal], calibration_labels=train_y[cal]).items():
                    self.check_array(f[k], v, key + ' ' + k)
                counts = [np.bincount(train_y[p], minlength=2).tolist() for p in parts]
                complete = [all(c > 0 for c in pair) for pair in counts]
                require(sum(complete) == 1 and counts[0][1] == 0 and min(map(len,parts)) >= 512 and counts == meta['shard_class_counts'] and complete == meta['class_complete'], 'Training eligibility')
                # Refit the immutable preprocessing implementation exclusively on independently reselected calibration rows.
                # Selection, split, feature roles, state comparisons and all subsequent scoring remain independent of the runner.
                encoder = CalibrationEncoder.fit(train_frame.iloc[cal], SimpleNamespace(max_features=128, model=SimpleNamespace(clip_sigma=8.)))
                norm_train = encoder.normalized(train_frame); norm_test = encoder.normalized(test_frame)
                self.check_array(f['normalized_test_features'], norm_test, key + ' test normalization')
                self.check_array(f['normalized_calibration_features'], norm_train[cal], key + ' calibration normalization')
                state_path = BASE / 'calibration_state' / key
                for ext in ['.npz','.json']:
                    self.check_hash(state_path.with_suffix(ext), meta['calibration_state_sha256'][ext])
                state, state_arrays = read(state_path.with_suffix('.json')), arrays(state_path.with_suffix('.npz'))
                for k in ['scaler_mean','scaler_scale','first_lower','first_upper','norm_mean','norm_scale','last_lower','last_upper']:
                    self.check_array(state_arrays[k], getattr(encoder,k), key + ' calibration state ' + k)
                transform = encoder.frame_transformer; frame_state = state['frame']
                require(frame_state['columns'] == list(transform.columns_) and frame_state['medians'] == transform.medians_ and frame_state['has_pca'] == (transform.pca_ is not None), 'Frame state mismatch')
                expected_maps = {str(c): [[v.item() if isinstance(v,np.generic) else v,int(n)] for v,n in values.items()] for c,values in transform.category_maps_.items()}
                require(frame_state['category_maps'] == expected_maps, 'Category vocabulary not calibration-only')
                if transform.pca_ is not None:
                    for k in ['components','mean','explained_variance','explained_variance_ratio','singular_values']:
                        self.check_array(state_arrays['pca_' + k], getattr(transform.pca_, k + '_'), key + ' PCA ' + k)
                for i,p in enumerate(parts):
                    for suffix, expected in [('features',norm_train[p]),('labels',train_y[p]),('positions',train_pos[p])]:
                        self.check_array(f[f'shard_{i}_{suffix}'], expected, key + ' original shard ' + suffix)
                    self.check_array(f[f'initial_{i}_indices'], independent_order(train_y[p],512,seed*10000+i), key + ' initializer')
                eligible_out = np.setdiff1d(np.arange(len(parts[0])), f['initial_0_indices'])
                donors = np.asarray([(i,j) for i in range(1,4) for j in np.flatnonzero(f[f'shard_{i}_labels'] == 1)],dtype=np.int64)
                q = min(max(1,round(.05*len(parts[0]))), len(eligible_out), len(donors))
                rng = np.random.default_rng(seed*10000+23001)
                outgoing = rng.permutation(eligible_out)[:q]; incoming = donors[rng.permutation(len(donors))[:q]]
                self.check_array(f['replaced_first_positions'], outgoing, key + ' outgoing RNG')
                self.check_array(f['donor_shard_and_local_positions'], incoming, key + ' donor RNG')
                require(q == meta['enrichment_count'] and abs(q/len(parts[0])-meta['enrichment_fraction']) < 1e-15, 'Enrichment amount')
                for field in ['features','labels','positions']:
                    original_parts = [f[f'shard_{i}_{field}'] for i in range(4)]
                    changed = [v.copy() for v in original_parts]
                    for out,(shard,local) in zip(outgoing,incoming):
                        changed[0][out] = original_parts[shard][local]
                        changed[shard][local] = original_parts[0][out]
                    for i in range(4):
                        saved_name = 'enriched_' + field if i == 0 else f'counterfactual_shard_{i}_{field}'
                        self.check_array(f[saved_name], changed[i], key + ' exact whole-record swap ' + saved_name)
                    self.check_array(changed[0][f['initial_0_indices']], original_parts[0][f['initial_0_indices']], key + ' initializer preservation ' + field)
                self.check_array(f['enriched_initial_indices'], independent_order(f['enriched_labels'],512,seed*10000), key + ' class-aware enrichment initializer')
                require(not np.intersect1d(train_pos[remaining],train_pos[cal]).size and not np.intersect1d(train_pos[remaining],test_pos).size, 'Role overlap')
                self.results.append({'condition_key':key,'dataset':name,'seed':seed,'class_counts':counts,'enrichment_count':q,'enrichment_fraction':q/len(parts[0]),'strong_initializer_counts':np.bincount(f['enriched_labels'][f['enriched_initial_indices']],minlength=2).tolist()})
                print('PREPARATION AUDITED ' + key, flush=True)
        cert = {'passed':True,'conditions':len(self.results),'hash_checks':self.hash_checks,'independently_compared_arrays':self.checked_arrays,'selection_sha256':sha(BASE/'selection_manifest.json'),'preparation_completion_sha256':sha(BASE/'prepared/completion.json'),'auditor_sha256':sha(__file__),'results':self.results,'scope':'CPU-only raw-source split/selection/swaps reconstruction; immutable calibration routine independently rerun on calibration rows; no model loading or predictions.'}
        write(BASE/'preparation_independent_cpu_audit.json',cert)
        return cert


class RunAudit:
    def __init__(self, run):
        self.run = Path(run).resolve(); self.protocol = read(self.run/'protocol.json')
        self.hash_checks = 0; self.numeric_checks = 0; self.undefined_checks = 0; self.max_error = 0.; self.teacher_max_error = 0.
        self.fit_rows = []; self.context_rows = []; self.teacher_rows = []; self.effect_rows = []; self.geometry_rows = []; self.condition_hashes = {}

    def check_hash(self,path,digest):
        require(sha(path) == digest, 'SHA mismatch: ' + str(path)); self.hash_checks += 1

    def compare(self,actual,expected,label,tolerance=1e-9,teacher=False):
        require(set(actual) == set(expected), 'Metric schema differs: ' + label)
        for name,value in actual.items():
            other = expected[name]
            if value is None or other is None:
                require(value is other, 'Undefined metric mismatch: ' + label + ' ' + name); self.undefined_checks += 1
            elif isinstance(value,(list,tuple)):
                require(np.allclose(value,other,atol=tolerance,rtol=0), 'List metric mismatch: ' + label + ' ' + name)
                self.numeric_checks += len(value)
            else:
                error = abs(float(value)-float(other))
                require(np.isfinite(error) and error < tolerance, 'Metric mismatch: ' + label + ' ' + name + ' ' + str(error))
                self.numeric_checks += 1
                if teacher:self.teacher_max_error = max(self.teacher_max_error,error)
                else:self.max_error = max(self.max_error,error)

    def audit_fit(self,record,f,dest,tag):
        import torch
        z = arrays(dest/(tag+'.npz')); meta = read(dest/(tag+'.json'))
        self.check_hash(dest/(tag+'.npz'),meta['array_sha256'])
        i = int(tag.split('_')[-1]) if tag in TAGS[:4] else 0
        seed = int(record['seed'])*10000+i
        enriched = tag.startswith('enrich')
        pool_y = f['enriched_labels'] if enriched else f[f'shard_{i}_labels']
        pool_pos = f['enriched_positions'] if enriched else f[f'shard_{i}_positions']
        idx = f['enriched_initial_indices'] if tag == 'enrich05_newinit' else f[f'initial_{i}_indices']
        require(meta['tag'] == tag and meta['seed'] == seed and meta['steps'] == self.protocol['steps'], 'Fit metadata identity')
        equal(z['pool_labels'],pool_y,'Fit pool labels');equal(z['pool_positions'],pool_pos,'Fit pool positions')
        equal(z['initial_indices'],idx,'Fit initializer indices');equal(z['initial_labels'],pool_y[idx],'Fit initializer labels')
        equal(z['final_labels'],z['initial_labels'],'Fit labels changed');equal(z['test_y'],f['test_labels'],'Fit test labels')
        equal(z['checkpoints'],self.protocol['checkpoints'],'Fit checkpoint schedule')
        require(z['initial_tokens'].shape == z['final_tokens'].shape and z['initial_tokens'].shape[0] == 512 and z['initial_labels'].shape == (512,), 'Slot shapes')
        local_positions = np.random.default_rng(seed+9191).choice(len(pool_y),size=min(512,len(pool_y)),replace=False)
        equal(z['local_positions'],local_positions,'Local panel draw');equal(z['local_y'],pool_y[local_positions],'Local panel labels')
        generator = torch.Generator(device='cpu').manual_seed(seed);draws=[];prefixes=[]
        for _ in range(self.protocol['steps']):
            draws.append(torch.randint(len(pool_y),(min(512,len(pool_y)),),generator=generator).numpy())
            prefixes.append([128,256,512][int(torch.randint(3,(1,),generator=generator))])
        draws,prefixes=np.stack(draws),np.asarray(prefixes)
        equal(z['sample_indices'],draws,'Query schedule');equal(z['sampled_prefix'],prefixes,'Prefix schedule')
        require(meta['sample_sha256'] == array_sha(draws) and meta['prefix_sha256'] == array_sha(prefixes),'Schedule declared hash')
        halves = np.array_split(np.random.default_rng(seed+1234).permutation(len(pool_y)),2)
        for h in [0,1]:equal(z[f'teacher_half{h}'],halves[h],'Teacher OOF half')
        require(not np.intersect1d(*halves).size and len(np.unique(np.r_[halves[0],halves[1]])) == len(pool_y),'Teacher split overlap/coverage')
        teacher=z['teacher_lp'];require(teacher.shape==(len(pool_y),2) and np.max(np.abs(np.exp(teacher.astype(float)).sum(1)-1))<1e-5,'Teacher shape/normalization')
        probs = np.exp(teacher.astype(float));target=.5*(np.eye(2)[pool_y]+probs)
        ts={'class_counts':np.bincount(pool_y,minlength=2).tolist(),'mean_correct_probability':float(probs[np.arange(len(pool_y)),pool_y].mean()),'mean_positive_probability':float(probs[:,1].mean()),'mean_target_positive_probability':float(target[:,1].mean())}
        for c in [0,1]:
            take=pool_y==c;ts[f'class{c}_correct_probability']=float(probs[take,c].mean()) if take.any() else None
            ts[f'class{c}_target_positive_probability']=float(target[take,1].mean()) if take.any() else None
        self.compare(ts,meta['teacher'],record['condition_key']+' '+tag+' teacher',2e-6,True)
        self.teacher_rows.append({'dataset':record['dataset'],'seed':record['seed'],'tag':tag,**{k:v for k,v in ts.items() if k!='class_counts'},'class0_count':int((pool_y==0).sum()),'class1_count':int((pool_y==1).sum())})
        require(len(meta['loss_history'])==self.protocol['steps'],'Missing optimizer steps')
        for step,loss in enumerate(meta['loss_history']):
            require(loss['step']==step+1 and loss['prefix']==int(prefixes[step]),'Loss/prefix step identity')
            self.compare({'loss':loss['ce']+loss['kl']},{'loss':loss['loss']},'Objective CE+KL',2e-6)
            lr=.0015+.5*(.03-.0015)*(1+math.cos(math.pi*step/self.protocol['steps']))
            self.compare({'lr':lr},{'lr':loss['learning_rate']},'Cosine learning rate',1e-12)
            require(np.isfinite(list(loss.values())).all() and loss['gradient_norm_before_clip'] >= 0,'Invalid optimizer diagnostics')
        require(meta['roundtrip_prediction_max_error']==0 and meta['fixed_labels_unchanged'] and meta['frozen_parameters_unchanged'],'State/inference integrity flags')
        history=meta['history'];require(len(history)==len(self.protocol['checkpoints']),'History length')
        require(z['test_lp'].shape==(len(history),len(f['test_labels']),2) and z['local_lp'].shape==(len(history),len(local_positions),2),'Prediction shapes')
        for cp,h in enumerate(history):
            require(h['step']==self.protocol['checkpoints'][cp],'History step')
            for panel,y in [('test',z['test_y']),('local',z['local_y'])]:
                result=metrics(z[panel+'_lp'][cp],y);self.compare(result,h[panel],record['condition_key']+' '+tag+' '+panel)
                self.fit_rows.append({'dataset':record['dataset'],'seed':record['seed'],'tag':tag,'step':h['step'],'panel':panel,**result})
        self.compare(geometry(z['initial_tokens'],z['initial_tokens']),history[0]['geometry'],'Initial geometry')
        self.compare(geometry(z['final_tokens'],z['initial_tokens']),history[-1]['geometry'],'Final geometry')
        return z

    def audit_context(self,record,f,dest,fits):
        z=arrays(dest/'contexts.npz');meta=read(dest/'contexts.json');self.check_hash(dest/'contexts.npz',meta['array_sha256'])
        equal(z['test_y'],f['test_labels'],'Context test labels');equal(z['masks'],np.arange(16),'All masks')
        require(z['coalition_lp'].shape==(16,2,len(f['test_labels']),2) and z['standalone_lp'].shape==(4,2,len(f['test_labels']),2),'Context prediction shapes')
        labels=np.stack([fits[f'original_{i}']['initial_labels'] for i in range(4)])
        equal(z['leaf_labels'],labels,'Context labels');equal(z['union_labels'],labels.reshape(-1),'Union labels')
        idx=independent_order(labels.reshape(-1),512,int(record['seed']))
        equal(z['root_lineage'],np.stack([idx//512,idx%512],axis=1),'Deterministic root lineage')
        equal(z['root_labels'],labels.reshape(-1)[idx],'Root labels')
        complete=np.asarray([len(np.unique(f[f'shard_{i}_labels']))==2 for i in range(4)])
        equal(z['class_complete'],complete,'Complete-class classification');require(complete.sum()==1,'Ambiguous complete leaf')
        require(meta['root_labels_and_lineage_identical'] and meta['standalone_predictions_exactly_reproduced'],'Context identity flags')
        require(len(meta['metrics'])==32 and len(meta['standalone_metrics'])==8,'Context metric count')
        cm={};sm={};metric_names=['margin_auc','auc','nll_lp','class0_nll_lp','class1_nll_lp','confidence']
        for mask in range(16):
            for m,mode in enumerate(['root512','full_union']):
                result=metrics(z['coalition_lp'][mask,m],z['test_y']);saved=meta['metrics'][2*mask+m]
                require(saved['mask']==mask and saved['mode']==mode,'Context result order')
                self.compare(result,{k:v for k,v in saved.items() if k not in ['mask','mode']},'Coalition metric')
                cm[mask,mode]=result;self.context_rows.append({'dataset':record['dataset'],'seed':record['seed'],'kind':'coalition','mask':mask,'mode':mode,'leaf':-1,'optimized':-1,**result})
        for i in range(4):
            for state in range(2):
                equal(z['standalone_lp'][i,state],fits[f'original_{i}']['test_lp'][0 if state==0 else -1],'Standalone fit identity')
                result=metrics(z['standalone_lp'][i,state],z['test_y']);saved=meta['standalone_metrics'][2*i+state]
                require(saved['leaf']==i and saved['optimized']==state,'Standalone result order')
                self.compare(result,{k:v for k,v in saved.items() if k not in ['leaf','optimized']},'Standalone metric')
                sm[i,state]=result;self.context_rows.append({'dataset':record['dataset'],'seed':record['seed'],'kind':'standalone','mask':-1,'mode':'single_leaf512','leaf':i,'optimized':state,**result})
        j=int(np.flatnonzero(complete)[0]);c_mask=1<<j;incomplete=[i for i in range(4) if i!=j];i_mask=15^c_mask
        for mode in ['root512','full_union']:
            for metric in metric_names:
                standalone=sm[j,1][metric]-sm[j,0][metric]
                encoded=cm[c_mask,mode][metric]-cm[0,mode][metric]
                inc_enc=np.mean([cm[1<<i,mode][metric]-cm[0,mode][metric] for i in incomplete])
                inc_comp=np.mean([cm[15,mode][metric]-cm[15^(1<<i),mode][metric] for i in incomplete])
                contrasts={'complete_standalone':standalone,'complete_in_encoded_peers':encoded,'h2_context_minus_standalone':encoded-standalone,
                           'complete_in_compiled_peers':cm[15,mode][metric]-cm[i_mask,mode][metric],
                           'all_compiled_minus_encoded':cm[15,mode][metric]-cm[0,mode][metric],
                           'incomplete_only_minus_encoded':cm[i_mask,mode][metric]-cm[0,mode][metric],
                           'two_block_interaction':cm[15,mode][metric]-cm[c_mask,mode][metric]-cm[i_mask,mode][metric]+cm[0,mode][metric],
                           'incomplete_standalone_mean':np.mean([sm[i,1][metric]-sm[i,0][metric] for i in incomplete]),
                           'incomplete_in_encoded_peers_mean':inc_enc,'incomplete_in_compiled_peers_mean':inc_comp,
                           'incomplete_background_difference':inc_comp-inc_enc}
                for name,value in contrasts.items():self.effect_rows.append({'dataset':record['dataset'],'seed':record['seed'],'scope':mode,'contrast':name,'metric':metric,'value':float(value)})
        margin=z['coalition_lp'][:,:,:,1].astype(float)-z['coalition_lp'][:,:,:,0].astype(float)
        for m,mode in enumerate(['root512','full_union']):
            overall=margin[15,m]-margin[0,m]
            residual=overall-sum(margin[1<<i,m]-margin[0,m] for i in range(4))
            block=margin[15,m]-margin[c_mask,m]-margin[i_mask,m]+margin[0,m]
            for kind,value in [('all_compiled_delta',overall),('after_singletons_residual',residual),('two_block_residual',block)]:
                self.geometry_rows.append({'dataset':record['dataset'],'seed':record['seed'],'mode':mode,'kind':kind,'rms':float(np.sqrt(np.mean(value**2))),'std':float(np.std(value)),'mean':float(np.mean(value)),'max_abs':float(np.max(np.abs(value)))})

    def run_all(self):
        p=self.protocol;expected=1 if p['smoke'] else 18
        require(len(p['records'])==expected and p['fit_tags']==TAGS and p['masks']==list(range(16)) and p['modes']==['root512','full_union'],'Protocol grid')
        require(p['steps']==(3 if p['smoke'] else 100) and p['checkpoints']==([0,1,3] if p['smoke'] else [0,25,100]),'Protocol recipe')
        if not p['smoke']:
            require(len({r['dataset'] for r in p['records']})==6,'Dataset count')
            for dataset in {r['dataset'] for r in p['records']}:
                require(sorted(r['seed'] for r in p['records'] if r['dataset']==dataset)==[41,42,43],'Seed grid')
        self.check_hash(BASE/'prepared/completion.json',p['preparation_completion_sha256'])
        for path,digest in p['source_sha256'].items():
            # Historical preliminary smoke can deliberately bind its immutable snapshot after a documented administrative source patch.
            self.check_hash(self.run/'source_snapshot'/path,digest)
            if self.run.name!='smoke_pre_provenance_patch':self.check_hash(ROOT/path,digest)
        self.check_hash(ROOT/p['checkpoint']['path'],p['checkpoint']['sha256'])
        done=read(self.run/'completion.json');require(done['complete'] and done['conditions']==expected and done['fits']==7*expected and done['context_prediction_cells']==40*expected,'Incomplete run')
        self.check_hash(self.run/'protocol.json',done['protocol_sha256'])
        for record in p['records']:
            key=record['condition_key'];dest=self.run/'conditions'/key
            self.check_hash(dest/'completion.json',done['condition_completion_sha256'][key]);self.condition_hashes[key]=sha(dest/'completion.json')
            condition=read(dest/'completion.json');require(condition['fits']==7 and condition['prediction_cells']==40 and condition['dataset']==record['dataset'] and condition['seed']==record['seed'],'Condition identity')
            self.check_hash(self.run/'protocol.json',condition['protocol_sha256'])
            require(set(condition['files'])=={tag+ext for tag in TAGS+['contexts'] for ext in ['.json','.npz']},'Output file grid')
            for filename,digest in condition['files'].items():self.check_hash(dest/filename,digest)
            for ext in ['npz','json']:self.check_hash(BASE/'prepared'/(key+'.'+ext),p['fixtures'][key][ext+'_sha256'])
            f=arrays(BASE/'prepared'/(key+'.npz'));fits={tag:self.audit_fit(record,f,dest,tag) for tag in TAGS}
            for field in ['initial_tokens','initial_labels','test_y','sample_indices','sampled_prefix','teacher_lp','teacher_half0','teacher_half1','pool_labels','pool_positions']:
                equal(fits['original_0'][field],fits['original_0_replay'][field],'Replay input identity '+field)
            for field in ['initial_tokens','initial_labels','sample_indices','sampled_prefix']:
                equal(fits['original_0'][field],fits['enrich05_sameinit'][field],'Preserved initializer/shared draw '+field)
            equal(fits['original_0']['test_lp'][0],fits['enrich05_sameinit']['test_lp'][0],'Same encoded baseline')
            for field in ['teacher_lp','teacher_half0','teacher_half1','sample_indices','sampled_prefix','pool_labels','pool_positions']:
                equal(fits['enrich05_sameinit'][field],fits['enrich05_newinit'][field],'Enriched-arm shared input '+field)
            replay=metrics(fits['original_0_replay']['test_lp'][-1],f['test_labels'])['margin_auc']-metrics(fits['original_0']['test_lp'][-1],f['test_labels'])['margin_auc']
            self.compare({'replay':replay},{'replay':condition['original_first_replay_margin_auc_difference']},'Replay diagnostic')
            self.audit_context(record,f,dest,fits)
            print('RUN AUDITED '+key,flush=True)
        fit=pd.DataFrame(self.fit_rows);context=pd.DataFrame(self.context_rows);teacher=pd.DataFrame(self.teacher_rows);geom=pd.DataFrame(self.geometry_rows)
        for (dataset,seed,panel),group in fit.groupby(['dataset','seed','panel']):
            lookup=group.set_index(['tag','step'])
            for metric in ['margin_auc','auc','nll_lp','class0_nll_lp','class1_nll_lp','confidence']:
                initial=lambda tag:float(lookup.loc[(tag,0),metric]);final=lambda tag:float(lookup.loc[(tag,p['steps']),metric])
                for tag in TAGS:
                    value=final(tag)-initial(tag)
                    if np.isfinite(value):self.effect_rows.append({'dataset':dataset,'seed':int(seed),'scope':panel,'contrast':tag+'_optimization_gain','metric':metric,'value':value})
                contrasts={'h1_support_minus_original':final('enrich05_sameinit')-final('original_0'),
                           'strong_initializer_minus_original_initializer':initial('enrich05_newinit')-initial('original_0'),
                           'newinit_minus_sameinit_final':final('enrich05_newinit')-final('enrich05_sameinit'),
                           'replay_minus_original':final('original_0_replay')-final('original_0')}
                for name,value in contrasts.items():
                    if np.isfinite(value):self.effect_rows.append({'dataset':dataset,'seed':int(seed),'scope':panel,'contrast':name,'metric':metric,'value':value})
        effects=pd.DataFrame(self.effect_rows);summary=self.summarize(effects,teacher,geom)
        dest=self.run/'independent_analysis';dest.mkdir(parents=True,exist_ok=True)
        for name,frame in [('fit_metrics',fit),('context_metrics',context),('teacher_metrics',teacher),('effects',effects),('prediction_geometry',geom)]:frame.to_csv(dest/(name+'.csv'),index=False)
        dataset_effects=effects.groupby(['dataset','scope','contrast','metric'],as_index=False).agg(value=('value','mean'),seed_count=('seed','size'))
        dataset_effects.to_csv(dest/'dataset_effects.csv',index=False)
        write(dest/'summary.json',summary)
        certificate={'passed':True,'smoke':p['smoke'],'conditions':expected,'fits':7*expected,'fit_prediction_panels':len(fit),'context_prediction_cells':len(context),'numeric_metric_checks':self.numeric_checks,'undefined_metric_checks':self.undefined_checks,'maximum_metric_error':self.max_error,'maximum_teacher_reduction_error':self.teacher_max_error,'hash_checks':self.hash_checks,'protocol_sha256':sha(self.run/'protocol.json'),'completion_sha256':sha(self.run/'completion.json'),'auditor_sha256':sha(__file__),'condition_completion_sha256':self.condition_hashes,'analysis_sha256':{file.name:sha(file) for file in sorted(dest.iterdir()) if file.is_file()},'scope':'CPU rank-sum AUC and all metrics independently recomputed from saved predictions; recipe/schedule/labels/teacher halves/root lineage/shared inputs/serialized-prediction flags checked; no GPU inference independently repeated.'}
        write(self.run/'independent_cpu_audit.json',certificate)
        return certificate

    def summarize(self,effects,teacher,geom):
        result={'smoke':self.protocol['smoke'],'statistical_unit':'Dataset; average three seeds first. Leaves/masks/test examples are not independent tasks.','primary_score':'float64 log-odds rank AUC','effect_units':'Raw AUC fraction; multiply by100 for percentage points. NLL/logodds retain their natural units.','effects':{},'primary_hypotheses':{}}
        for (scope,contrast,metric),group in effects.groupby(['scope','contrast','metric']):
            task=group.groupby('dataset')['value'].mean().sort_index();values=task.to_numpy()
            if len(task)==6 and all(group.groupby('dataset').size()==3):stat=exact_six_task_bootstrap(values)
            else:stat={'mean':float(values.mean()),'n_datasets':len(values),'ci_low':None,'ci_high':None,'scope':'Incomplete/smoke descriptive only; no inference'}
            stat.update(task_means={name:float(value) for name,value in task.items()},positive_conditions=int((group['value']>0).sum()),negative_conditions=int((group['value']<0).sum()),tied_conditions=int((group['value']==0).sum()),maximum_absolute_condition_effect=float(group['value'].abs().max()),condition_count=len(group))
            result['effects'][scope+'::'+contrast+'::'+metric]=stat
        if not self.protocol['smoke']:
            keys={'H1_support':('test::h1_support_minus_original::margin_auc',1),'H2_context':('root512::h2_context_minus_standalone::margin_auc',-1)}
            ps={}
            for hypothesis,(key,direction) in keys.items():
                estimate=result['effects'][key];test=one_sided_sign_test(list(estimate['task_means'].values()),direction)
                result['primary_hypotheses'][hypothesis]={'effect_key':key,**estimate,**test};ps[hypothesis]=test['one_sided_exact_p']
            for name,adjusted in holm_two(ps).items():result['primary_hypotheses'][name].update(adjusted)
        result['teacher_task_means']=teacher.groupby(['dataset','tag']).mean(numeric_only=True).drop(columns=['seed']).reset_index().replace({np.nan:None}).to_dict('records')
        result['prediction_geometry_task_means']=geom.groupby(['dataset','mode','kind']).mean(numeric_only=True).drop(columns=['seed']).reset_index().to_dict('records')
        return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['preparation','run']);parser.add_argument('--run',type=Path,default=BASE/'primary');args=parser.parse_args()
    certificate=PreparationAudit().run() if args.action=='preparation' else RunAudit(args.run).run_all()
    print(json.dumps({k:v for k,v in certificate.items() if k not in ['results','condition_completion_sha256','analysis_sha256']},indent=2))


if __name__=='__main__':main()
