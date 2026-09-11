#!/usr/bin/env python3
"""Fixed four-arm breadth extension; delegates fitting to immutable tested code."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
BASE = ROOT / 'results/review_revision/support_expansion'
PREP = BASE / 'prepared'
ARMS = ['original', 'enrich01_sameinit', 'enrich05_sameinit', 'enrich05_newinit']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: v.copy() for k, v in z.items()}


def lock(smoke):
    prep = json.loads((PREP / 'completion.json').read_text())
    assert prep['complete']
    records = sorted(prep['records'], key=lambda r: (r['dataset'], int(r['seed'])))
    names = sorted({r['dataset'] for r in records})
    assert len(names) > 0
    assert {(r['dataset'], int(r['seed'])) for r in records} == {(d,s) for d in names for s in [41,42,43]}
    if smoke:
        records = [r for r in records if r['dataset'] == names[0] and int(r['seed']) == 41]
        assert len(records) == 1
    paths = [Path(__file__), HERE/'EXPANSION_PROTOCOL.md', HERE/'prepare_expansion.py',
             ROOT/'benchmark_mechanism_confirmation.py', ROOT/'benchmark_failure_mechanism.py',
             ROOT/'deployment_memory_revision.py', ROOT/'encoded_selection_revision.py',
             ROOT/'latent_context_runtime.py', ROOT/'frame_preprocessing.py',
             ROOT/'benchmark_deployment_revision.py']
    fixtures = {}
    for r in records:
        key = r['condition_key']; d = PREP / key
        item = {'source_npz_sha256': sha(d/'source.npz'),
                'preparation_json_sha256': sha(d/'preparation.json'),
                'arms': {arm: sha(d/(arm+'.npz')) for arm in ARMS}}
        assert item == prep['fixtures'][key], ('preparation binding', key)
        fixtures[key] = item
    checkpoint = json.loads((ROOT/'results/review_revision/encoded_selection/primary/protocol.json').read_text())['checkpoint']
    protocol = {'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                'smoke': smoke, 'records': records, 'arms': ARMS,
                'steps': 3 if smoke else 100, 'checkpoints': [0,1,3] if smoke else [0,25,100],
                'checkpoint': checkpoint, 'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in paths},
                'preparation_completion_sha256': sha(PREP/'completion.json'), 'fixtures': fixtures,
                'scope': 'Additional eligible main-benchmark tasks; fixed four-arm offline support intervention. Benchmark-seen breadth extension, not untouched-task confirmation.'}
    # Bind all preparation-declared sources and metadata rather than inferring raw-data identity.
    if 'preparation_protocol_sha256' in prep:
        pp = BASE/'preparation_protocol.json'
        assert sha(pp) == prep['preparation_protocol_sha256']
        protocol['preparation_protocol_sha256'] = sha(pp)
        for name, digest in json.loads(pp.read_text()).get('source_sha256', {}).items():
            assert sha(ROOT/name) == digest, name
            if name not in protocol['source_sha256']:
                protocol['source_sha256'][name] = digest
                paths.append(ROOT/name)
    run = BASE / ('smoke' if smoke else 'primary')
    file = run/'protocol.json'
    if file.exists():
        old = json.loads(file.read_text())
        for k,v in protocol.items():
            if k != 'created_utc':
                assert old[k] == v, ('locked protocol changed', k)
        return run, old
    for p in paths:
        dest = run/'source_snapshot'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
    dump(file, protocol)
    return run, protocol


def condition(runtime, record, run, protocol):
    import torch
    import benchmark_failure_mechanism as b
    from benchmark_mechanism_confirmation import fit
    from deployment_memory_revision import ordered_stratified_indices

    key = record['condition_key']; source = PREP/key
    dest = run/'conditions'/key; dest.mkdir(parents=True, exist_ok=True)
    if (dest/'completion.json').exists():
        done = json.loads((dest/'completion.json').read_text())
        assert done['protocol_sha256'] == sha(run/'protocol.json')
        for name, digest in done['files'].items():
            assert sha(dest/name) == digest
        print('RESUME '+key, flush=True)
        return done
    f = arrays(source/'source.npz')
    test = runtime.encode_rows(torch.from_numpy(f['normalized_test_features']).to(runtime.device))
    test_y = f['test_labels']; seed = int(record['seed'])*10000
    base_pool = runtime.encode_rows(torch.from_numpy(f['shard_0_features']).to(runtime.device))
    base_y = torch.from_numpy(f['shard_0_labels'].astype(np.float32)).to(runtime.device)
    assert np.all(f['shard_0_labels'] == 0)
    base_idx = f['initial_0_indices']
    assert len(np.unique(base_idx)) == 512
    assert np.array_equal(base_idx, ordered_stratified_indices(f['shard_0_labels'],512,seed))
    take = torch.from_numpy(base_idx).to(runtime.device)
    base_initial, base_labels = base_pool[take].clone(), base_y[take].clone()
    saved_arms = {}; teacher5 = halves5 = pool5 = y5 = None
    for arm in ARMS:
        path = source/(arm+'.npz')
        assert sha(path) == protocol['fixtures'][key]['arms'][arm]
        a = arrays(path)
        if arm == 'enrich05_newinit':
            pool, y, teacher, halves = pool5, y5, teacher5, halves5
            paired = arrays(source/'enrich05_sameinit.npz')
            for field in ['features','labels','positions']:
                assert np.array_equal(a[field], paired[field])
        else:
            pool = runtime.encode_rows(torch.from_numpy(a['features']).to(runtime.device))
            y = torch.from_numpy(a['labels'].astype(np.float32)).to(runtime.device)
            teacher, halves = b.teacher_for(runtime, pool, y, seed)
            if arm == 'enrich05_sameinit':
                pool5,y5,teacher5,halves5 = pool,y,teacher,halves
        assert len(y) == len(base_y)
        assert torch.equal(pool[take], base_initial) and torch.equal(y[take],base_labels)
        idx = a['initial_indices']
        if arm == 'enrich05_newinit':
            assert np.array_equal(idx, ordered_stratified_indices(a['labels'],512,seed))
        else:
            assert np.array_equal(idx, base_idx)
        chosen = torch.from_numpy(idx).to(runtime.device)
        initial, labels = pool[chosen].clone(), y[chosen].clone()
        assert np.array_equal(labels.cpu().numpy(), a['initial_labels'])
        saved, meta = fit(runtime,dest,arm,pool,y,initial,labels,idx,a['positions'],test,test_y,seed,protocol,teacher,halves)
        saved_arms[arm] = saved
        if arm != 'enrich05_newinit':
            for field in ['initial_tokens','initial_labels','test_lp']:
                original = saved_arms['original'][field]
                current = saved[field]
                assert np.array_equal(current[0] if field=='test_lp' else current, original[0] if field=='test_lp' else original)
        for field in ['sample_indices','sampled_prefix']:
            assert np.array_equal(saved[field],saved_arms['original'][field])
    for field in ['teacher_lp','sample_indices','sampled_prefix','pool_labels','pool_positions']:
        assert np.array_equal(saved_arms['enrich05_sameinit'][field],saved_arms['enrich05_newinit'][field])
    done = {'condition_key':key,'dataset':record['dataset'],'seed':record['seed'],'fits':4,
            'protocol_sha256':sha(run/'protocol.json'),'preserved_initializer_exact':True,
            'shared_initial_predictions_exact':True,'same_enriched_teacher_exact':True,
            'paired_draws_exact':True,'files':{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='completion.json'}}
    dump(dest/'completion.json',done)
    print('COMPLETE '+key+' 4 fits',flush=True)
    return done


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode',choices=['lock','run'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    run,protocol=lock(args.smoke)
    if args.mode=='lock':
        print('LOCKED',run,'without GPU loading')
        return
    audit=json.loads((BASE/'independent_preparation_audit.json').read_text())
    assert audit['passed']
    assert audit['preparation_completion_sha256'] == sha(PREP/'completion.json')
    import torch
    from encoded_selection_revision import load_pinned_runtime
    torch.set_num_threads(10)
    cp=protocol['checkpoint']; runtime=load_pinned_runtime(ROOT/cp['path'],cp['sha256'])
    runtime._deployment_n_classes=2
    dump(run/'runtime.json',{'checkpoint':runtime._encoded_selection_checkpoint,'torch':torch.__version__,
                           'threads':torch.get_num_threads(),'smoke':args.smoke,
                           'preparation_audit_sha256':sha(BASE/'independent_preparation_audit.json'),
                           'protocol_sha256':sha(run/'protocol.json')})
    done=[condition(runtime,r,run,protocol) for r in protocol['records']]
    lock(args.smoke)
    dump(run/'completion.json',{'complete':True,'conditions':len(done),'fits':4*len(done),
                              'protocol_sha256':sha(run/'protocol.json'),
                              'condition_completion_sha256':{r['condition_key']:sha(run/'conditions'/r['condition_key']/'completion.json') for r in protocol['records']}})
    print('COMPLETE RUN',run,flush=True)


if __name__=='__main__':
    main()
