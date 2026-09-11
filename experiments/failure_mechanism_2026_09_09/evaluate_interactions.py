#!/usr/bin/env python3
"""All saved-leaf coalitions and standalone effects; no fitting or pickle I/O."""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from benchmark_failure_mechanism import metrics
from deployment_memory_revision import DeploymentMemory, LeafMemory
from encoded_selection_revision import load_pinned_runtime

PREP = ROOT/'results/review_revision/failure_mechanism/prepared'
OLD = ROOT/'results/review_revision/encoded_selection/primary'
PRIOR = ROOT/'results/review_revision/failure_mechanism/primary/coalitions'
OUTPUT = ROOT/'results/review_revision/failure_mechanism/interactions'
PREP_SHA = '46931acb72398ad6b94be74aa27120dc289aeaadead9c3e0131c54bbbb4ded21'
OLD_PROTOCOL_SHA = 'bce993379dc789d30defad693d911048a5814a47d78c21e6ef6d67cae82c4d09'
OLD_COMPLETION_SHA = 'f535d73dd56eab3cbc43897e7178fc509c55cc69efae8a21c514740a59a1476f'
MODES = ['root512', 'full_union']
METRICS = ['auc', 'margin_auc', 'nll_lp']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, digest):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError('Locked source changed: '+str(path))
    return content


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    os.replace(temporary, path)


def save(path, **arrays):
    path = Path(path)
    temporary = Path(str(path)+'.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def load_arrays(path, digest):
    with np.load(io.BytesIO(checked(path, digest)), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def mask_bits(mask):
    return [(mask >> i) & 1 for i in range(4)]


def make_contexts(fixture, seed, mask, device):
    memory = DeploymentMemory(None, 2, merge_seed=seed)
    for i, compiled in enumerate(mask_bits(mask)):
        prefix = 'compiled' if compiled else 'initial'
        leaf = LeafMemory(f'batch-{i}',
            torch.from_numpy(fixture[f'{prefix}_{i}_tokens']).to(device),
            torch.from_numpy(fixture[f'{prefix}_{i}_labels']).to(device),
            len(fixture[f'shard_{i}_labels']), seed*10000+i)
        memory.add(leaf)
    leaves = [memory.leaves[f'batch-{i}'] for i in range(4)]
    contexts = [memory.context(512),
                (torch.cat([v.tokens for v in leaves]), torch.cat([v.labels for v in leaves]))]
    lineage = np.asarray([(int(name.split('-')[1]), index) for name, index in memory.root_lineage], dtype=np.int64)
    return contexts, lineage


def prepare(run, smoke):
    if (run/'protocol.json').exists():
        protocol = json.loads((run/'protocol.json').read_text())
        verify(protocol, run)
        return protocol
    prep = json.loads(checked(PREP/'completion.json', PREP_SHA))
    old = json.loads(checked(OLD/'protocol.json', OLD_PROTOCOL_SHA))
    old_done = json.loads(checked(OLD/'completion.json', OLD_COMPLETION_SHA))
    assert prep['complete'] and prep['conditions_prepared'] == 48
    records = [r for r in old['conditions'] if r['cohort'] == 'original']
    if smoke:
        records = [r for r in records if r['dataset'] == 'APSFailure' and r['seed'] == 41]
    assert len(records) == (2 if smoke else 48)
    prep_records = {r['condition_key']: r for r in prep['conditions']}
    locked_records = []
    for record in records:
        key = record['condition_key']
        pr = prep_records[key]
        checked(PREP/pr['fixture_file'], pr['fixture_sha256'])
        metadata = json.loads(checked(PREP/pr['metadata_file'], pr['metadata_sha256']))
        condition_path = OLD/'conditions'/(key+'.json')
        condition_digest = old_done['conditions_sha256'][key]
        condition = json.loads(checked(condition_path, condition_digest))
        states = {s['state_key']: s for s in condition['states']}
        refs = {name: {'file': str((OLD/states[name]['prediction_file']).relative_to(ROOT)),
                      'sha256': states[name]['prediction_sha256']}
                for name in ['arrival_0', 'arrival_3']}
        for ref in refs.values():
            checked(ROOT/ref['file'], ref['sha256'])
        prior_file = PRIOR/key/'completion.json'
        prior = json.loads(prior_file.read_text())
        assert prior['condition_key'] == key and prior['source_prediction_max_error'] == 0
        prior_prediction = PRIOR/key/'predictions.npz'
        checked(prior_prediction, prior['files']['predictions.npz'])
        locked_records.append({k: record[k] for k in ['condition_key','dataset','seed','order','n_classes','n_test']} | {
            'fixture_file': str((PREP/pr['fixture_file']).relative_to(ROOT)),
            'fixture_sha256': pr['fixture_sha256'],
            'metadata_file': str((PREP/pr['metadata_file']).relative_to(ROOT)),
            'metadata_sha256': pr['metadata_sha256'],
            'old_condition_file': str(condition_path.relative_to(ROOT)),
            'old_condition_sha256': condition_digest, 'old_predictions': refs,
            'prior_completion_file': str(prior_file.relative_to(ROOT)), 'prior_completion_sha256': sha(prior_file),
            'prior_prediction_file': str(prior_prediction.relative_to(ROOT)),
            'prior_prediction_sha256': prior['files']['predictions.npz'],
            'class_complete': [leaf['class_coverage'] == 2 for leaf in metadata['leaf_records']]})
    source_files = [Path(__file__), HERE/'INTERACTION_PROTOCOL.md', ROOT/'benchmark_failure_mechanism.py',
        ROOT/'deployment_memory_revision.py', ROOT/'latent_context_runtime.py', ROOT/'encoded_selection_revision.py',
        ROOT/'experiments/revision_2026_09_08_comments/root_union_memory.py']
    sources = {str(path.relative_to(ROOT)): sha(path) for path in source_files}
    for name in ['deployment_memory_revision.py','latent_context_runtime.py','encoded_selection_revision.py']:
        assert sources[name] == old['source_sha256'][name]
    protocol = {'version': 'saved-leaf-full-factorial-v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'smoke': smoke, 'expected_conditions': len(records), 'expected_prediction_cells': len(records)*40,
        'records': locked_records, 'source_sha256': sources, 'checkpoint': old['checkpoint'],
        'parent_prepared_completion_sha256': PREP_SHA, 'old_protocol_sha256': OLD_PROTOCOL_SHA,
        'old_completion_sha256': OLD_COMPLETION_SHA, 'masks': list(range(16)),
        'mask_definition': 'bit i means leaf i compiled; zero means exact encoded initialization',
        'modes': MODES, 'derived_metrics': METRICS, 'fitted_leaves': 0,
        'scope': 'exploratory diagnostic after unexpected coverage-gate failure on inspected tasks',
        'trigger': 'coverage_gate minus encoded approximately -4.29pp root/-5.36pp union on classsorted fourtharrival',
        'evaluation_rule': 'all16coalitions plus all4leavesalone bothstates; no selected best mask',
        'comparison_tolerance': 0., 'statistical_unit': 'dataset after averaging seeds; masks and leaves are repeated measurements'}
    run.mkdir(parents=True, exist_ok=True)
    for path in source_files:
        destination = run/'source_snapshot'/path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(path.read_bytes())
    dump(run/'protocol.json', protocol)
    verify(protocol, run)
    return protocol


def verify(protocol, run):
    checked(PREP/'completion.json', PREP_SHA)
    checked(OLD/'protocol.json', OLD_PROTOCOL_SHA)
    checked(OLD/'completion.json', OLD_COMPLETION_SHA)
    for name, digest in protocol['source_sha256'].items():
        checked(ROOT/name, digest)
        checked(run/'source_snapshot'/name, digest)
    checked(ROOT/protocol['checkpoint']['path'], protocol['checkpoint']['sha256'])
    for record in protocol['records']:
        for prefix in ['fixture','metadata','old_condition','prior_completion','prior_prediction']:
            checked(ROOT/record[prefix+'_file'], record[prefix+'_sha256'])
        for ref in record['old_predictions'].values():
            checked(ROOT/ref['file'], ref['sha256'])


def interactions(scores):
    """Exact four-variable factorial identities, in the original metric unit."""
    scores = np.asarray(scores, dtype=np.float64)
    assert scores.shape == (16,) and np.isfinite(scores).all()
    dividends = scores.copy()
    for bit in range(4):
        for mask in range(16):
            if mask & (1 << bit):
                dividends[mask] -= dividends[mask ^ (1 << bit)]
    by_order = {str(order): float(sum(dividends[m] for m in range(1,16) if m.bit_count() == order))
                for order in range(1,5)}
    leaf_records = []
    for leaf in range(4):
        bit = 1 << leaf
        marginals = []
        shapley = 0.
        for mask in range(16):
            if mask & bit:
                continue
            delta = float(scores[mask|bit]-scores[mask])
            size = mask.bit_count()
            weight = math.factorial(size)*math.factorial(3-size)/math.factorial(4)
            marginals.append({'background_mask': mask, 'delta': delta, 'shapley_weight': weight})
            shapley += weight*delta
        leaf_records.append({'leaf_index': leaf, 'encoded_background_delta': float(scores[bit]-scores[0]),
            'compiled_background_delta': float(scores[15]-scores[15^bit]), 'shapley_delta': shapley,
            'all_background_marginals': marginals})
    pairs = []
    for i,j in itertools.combinations(range(4),2):
        pair_mask = (1 << i)|(1 << j)
        for background in range(16):
            if background & pair_mask:
                continue
            second = scores[background|pair_mask]-scores[background|(1 << i)]-scores[background|(1 << j)]+scores[background]
            pairs.append({'leaf_i': i, 'leaf_j': j, 'background_mask': background, 'second_difference': float(second)})
    total = float(scores[15]-scores[0])
    residual = total-by_order['1']
    errors = {'dividend_reconstruction': abs(total-float(dividends[1:].sum())),
              'shapley_efficiency': abs(total-sum(r['shapley_delta'] for r in leaf_records)),
              'nonadditive_residual': abs(residual-sum(by_order[str(k)] for k in [2,3,4]))}
    assert max(errors.values()) < 1e-10, errors
    return {'all_compiled_minus_encoded': total, 'sum_singleton_effects': by_order['1'],
            'nonadditive_residual': residual, 'sum_dividends_by_order': by_order,
            'dividends_by_mask': dividends.tolist(), 'leaf_marginals': leaf_records,
            'pair_second_differences': pairs, 'identity_max_errors': errors}


def evaluate(runtime, record, run, protocol):
    key = record['condition_key']
    destination = run/'conditions'/key
    if (destination/'completion.json').exists():
        done = json.loads((destination/'completion.json').read_text())
        assert done['protocol_sha256'] == sha(run/'protocol.json')
        for name,digest in done['files'].items():
            checked(destination/name,digest)
        print('RESUME '+key, flush=True)
        return done
    fixture = load_arrays(ROOT/record['fixture_file'],record['fixture_sha256'])
    old = {name: load_arrays(ROOT/ref['file'],ref['sha256']) for name,ref in record['old_predictions'].items()}
    prior = load_arrays(ROOT/record['prior_prediction_file'],record['prior_prediction_sha256'])
    test_y = fixture['test_labels']
    assert len(test_y) == record['n_test'] and np.array_equal(prior['test_y'],test_y)
    for i in range(4):
        np.testing.assert_array_equal(fixture[f'initial_{i}_labels'],fixture[f'compiled_{i}_labels'])
    with torch.no_grad():
        test = runtime.encode_rows(torch.from_numpy(fixture['normalized_test_features']).to(runtime.device))
    versions = [parameter._version for parameter in runtime.model.parameters()]
    coalition_lp, standalone_lp, rows, checks = [], [], [], []
    shared_lineage = None
    shared_labels = None
    complete = record['class_complete']
    known = {'encoded': 0, 'compiled': 15,
             'coverage_gate': sum((1 << i) for i in range(4) if complete[i]),
             'incomplete_only': sum((1 << i) for i in range(4) if not complete[i])}

    def parity(actual, reference, identity):
        error = float(np.max(np.abs(actual-reference)))
        assert error == 0., (key,identity,error)
        checks.append({'reference': identity, 'max_log_probability_error': error})

    for mask in range(16):
        contexts,lineage = make_contexts(fixture,int(record['seed']),mask,runtime.device)
        labels = [context[1].cpu().numpy() for context in contexts]
        if shared_lineage is None:
            shared_lineage = lineage
            shared_labels = labels
        else:
            np.testing.assert_array_equal(lineage,shared_lineage)
            for actual,reference in zip(labels,shared_labels):
                np.testing.assert_array_equal(actual,reference)
        mode_lp = []
        for mode,(tokens,context_labels) in zip(MODES,contexts):
            lp = runtime.forward_tokens(tokens,context_labels,test,2).cpu().numpy()
            assert np.isfinite(lp).all()
            mode_lp.append(lp)
            for name,value in known.items():
                if mask == value:
                    parity(lp,prior[f'{name}__arrival_3__{mode}'],f'previous_coalition:{name}:{mode}')
            if mask in [0,15]:
                objective = 'encoded_selected' if mask == 0 else 'compiled_kl'
                parity(lp,old['arrival_3'][objective+'_'+mode+'_test_log_probs'],f'original:arrival_3:{objective}:{mode}')
            rows.append({'cell': 'coalition','mask': mask,'compile_mask': mask_bits(mask),
                         'mode': mode,'context_rows': len(tokens),'metrics': metrics(lp,test_y)})
        coalition_lp.append(mode_lp)
    for leaf in range(4):
        leaf_lp = []
        for state,prefix in enumerate(['initial','compiled']):
            tokens = torch.from_numpy(fixture[f'{prefix}_{leaf}_tokens']).to(runtime.device)
            labels = torch.from_numpy(fixture[f'{prefix}_{leaf}_labels']).to(runtime.device)
            lp = runtime.forward_tokens(tokens,labels,test,2).cpu().numpy()
            assert np.isfinite(lp).all()
            if leaf == 0:
                objective = 'encoded_selected' if state == 0 else 'compiled_kl'
                parity(lp,old['arrival_0'][objective+'_root512_test_log_probs'],f'original:first_leaf:{objective}')
            leaf_lp.append(lp)
            rows.append({'cell': 'standalone','leaf_index': leaf,'compiled': bool(state),
                'context_rows': len(tokens),'class_complete': complete[leaf], 'metrics': metrics(lp,test_y)})
        standalone_lp.append(leaf_lp)
    assert len(rows) == 40
    assert versions == [parameter._version for parameter in runtime.model.parameters()]
    assert all(not parameter.requires_grad for parameter in runtime.model.parameters())
    derived = {'coalition_interactions': {}, 'standalone_differences': []}
    for mode in MODES:
        selected = [r for r in rows if r['cell'] == 'coalition' and r['mode'] == mode]
        assert [r['mask'] for r in selected] == list(range(16))
        derived['coalition_interactions'][mode] = {
            name: interactions([r['metrics'][name] for r in selected]) for name in METRICS}
    for leaf in range(4):
        selected = [r for r in rows if r['cell'] == 'standalone' and r['leaf_index'] == leaf]
        derived['standalone_differences'].append({'leaf_index': leaf, 'class_complete': complete[leaf],
            'compiled_minus_encoded': {name: selected[1]['metrics'][name]-selected[0]['metrics'][name] for name in METRICS}})
    destination.mkdir(parents=True, exist_ok=True)
    save(destination/'predictions.npz',test_y=test_y, masks=np.arange(16,dtype=np.int64),
        compile_masks=np.asarray([mask_bits(m) for m in range(16)],dtype=np.int64),
        coalition_lp=np.asarray(coalition_lp), standalone_lp=np.asarray(standalone_lp),
        root_lineage=shared_lineage, root_labels=shared_labels[0], union_labels=shared_labels[1],
        leaf_labels=np.stack([fixture[f'initial_{i}_labels'] for i in range(4)]),
        class_complete=np.asarray(complete,dtype=bool))
    dump(destination/'results.json',{'condition_key': key, 'dataset': record['dataset'],
        'seed': record['seed'], 'order': record['order'], 'rows': rows})
    dump(destination/'interactions.json',derived)
    done = {'condition_key': key, 'protocol_sha256': sha(run/'protocol.json'),
        'fixture_sha256': record['fixture_sha256'], 'prediction_cells': 40,
        'known_coalition_masks': known, 'parity_checks': checks,
        'source_prediction_max_error': max(check['max_log_probability_error'] for check in checks),
        'shared_root_lineage_and_labels': True,'frozen_parameters_unchanged': True,
        'array_schema': {'coalition_lp': '[mask, mode(root512/full_union), query, class]',
                         'standalone_lp': '[leaf, state(encoded/compiled), query, class]'},
        'files': {name: sha(destination/name) for name in ['predictions.npz','results.json','interactions.json']}}
    dump(destination/'completion.json',done)
    print('INTERACTIONS '+key+' 40 cells; all source errors zero',flush=True)
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(10)
    run = OUTPUT/('smoke' if args.smoke else 'primary')
    if args.command == 'prepare':
        protocol = prepare(run,args.smoke)
        print(json.dumps({'protocol_file': str(run/'protocol.json'), 'sha256': sha(run/'protocol.json'),
                          'expected_conditions': protocol['expected_conditions'],
                          'expected_prediction_cells': protocol['expected_prediction_cells'], 'GPU_loaded': False}),flush=True)
        return
    if not (run/'protocol.json').exists():
        raise ValueError('Run CPU prepare first, audit the protocol, then execute the GPU command')
    protocol = json.loads((run/'protocol.json').read_text())
    assert protocol['smoke'] == args.smoke
    verify(protocol,run)
    runtime = load_pinned_runtime(ROOT/protocol['checkpoint']['path'],protocol['checkpoint']['sha256'])
    runtime._deployment_n_classes = 2
    runtime_path = run/'runtime.json'
    if not runtime_path.exists():
        dump(runtime_path,{'actual_checkpoint': runtime._encoded_selection_checkpoint, 'torch': torch.__version__,
                           'threads': torch.get_num_threads(), 'device': str(runtime.device)})
    completed = [evaluate(runtime,record,run,protocol) for record in protocol['records']]
    verify(protocol,run)
    assert sum(c['prediction_cells'] for c in completed) == protocol['expected_prediction_cells']
    dump(run/'completion.json',{'complete': True,'conditions': len(completed),
        'prediction_cells': sum(c['prediction_cells'] for c in completed), 'fitted_leaves': 0,
        'protocol_sha256': sha(run/'protocol.json'), 'source_prediction_max_error': 0.,
        'condition_completion_sha256': {c['condition_key']: sha(run/'conditions'/c['condition_key']/'completion.json')
                                        for c in completed}})


if __name__ == '__main__':
    main()
