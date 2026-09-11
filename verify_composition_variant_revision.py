#!/usr/bin/env python3
"""Fresh-process audit of the bounded anchored-leaf composition variant.

Only saved ordinary/mapped leaves, fitted calibration state, shared checkpoints,
provenance manifests, and held-out test probes are read. No target-task dataset
loader or leaf optimizer is called. This verifies structural reconstruction,
not deletion of the independent audit archive or a privacy guarantee.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deployment_memory_revision import DeploymentMemory, LeafMemory
from learned_deployment_memory_revision import compiler_state_sha256, functional_merge
from learned_deployment_memory_bf16_revision import BF16LearnedDeploymentMemory, MERGER_PRECISION
from verify_learned_merge_revision import (
    ROOT, DATASETS, LEVELS, STATES, atomic_json, block_dataset_loaders,
    condition_key, create_runtime, resolve, sha,
)

VERSION = 'anchored_composition_artifact_verification_v1'
ARMS = ('A00','A01','A10','A11','selected_rows_512','joint_recompile_512',
        'ordinary_union','mapped_union')
LEAF_IDS = tuple(f'batch-{i}' for i in range(4))
LEAF_FIELDS = {'leaf_id','tokens','labels','rows_compiled','compile_seed'}


def _read_pickle(path):
    with Path(path).open('rb') as handle:
        return pickle.load(handle)


def _leaf_family(leaves, n_classes):
    """Check stored serving tensors, including absence of ephemeral map state."""
    if not isinstance(leaves, dict) or len(leaves) != 4:
        raise ValueError('A paired source must store all four leaves per family')
    if set(leaves) != set(LEAF_IDS) or any(key != leaf.leaf_id for key,leaf in leaves.items()):
        raise ValueError('The paired source leaf identities are missing or duplicated')
    result = {}
    width = None
    for leaf in leaves.values():
        if not isinstance(leaf,LeafMemory) or set(vars(leaf)) != LEAF_FIELDS:
            raise ValueError('A serving leaf contains unsupported or ephemeral state')
        if (leaf.tokens.ndim != 2 or len(leaf.tokens) != 512
                or leaf.labels.shape != (512,) or not leaf.tokens.is_floating_point()
                or leaf.tokens.requires_grad or leaf.labels.requires_grad
                or not torch.isfinite(leaf.tokens).all() or not torch.isfinite(leaf.labels).all()
                or leaf.labels.is_complex() or (leaf.labels < 0).any()
                or (leaf.labels >= n_classes).any()
                or (leaf.labels.is_floating_point() and not torch.equal(leaf.labels,leaf.labels.round()))
                or not isinstance(leaf.rows_compiled,int) or leaf.rows_compiled < 2
                or not isinstance(leaf.compile_seed,int)):
            raise ValueError('Invalid detached serving leaf tensor, labels, or local fit identity')
        if width is not None and leaf.tokens.shape[1] != width:
            raise ValueError('Source leaf feature widths differ')
        width=leaf.tokens.shape[1]
        result[leaf.leaf_id]=leaf
    return result


def validate_paired_leaves(ordinary_leaves, mapped_leaves, n_classes):
    ordinary=_leaf_family(ordinary_leaves,n_classes)
    mapped=_leaf_family(mapped_leaves,n_classes)
    for key in LEAF_IDS:
        old,new=ordinary[key],mapped[key]
        if (old.tokens.shape != new.tokens.shape or not torch.equal(old.labels,new.labels)
                or old.rows_compiled != new.rows_compiled or old.compile_seed != new.compile_seed):
            raise ValueError('Paired ordinary/mapped leaf labels, rows, seed, or shape differ')
    return ordinary,mapped


def verify_artifact(condition, check, protocol, runtime, *, compiler_factory=None,
                    tolerance=1e-6):
    """Reconstruct A11 twice from surviving saved mapped leaves only."""
    if tolerance != 1e-6:
        raise ValueError('The declared verification tolerance is exactly 1e-6')
    path=resolve(check['artifact']);probe_path=path.with_suffix('.probe.pkl')
    source_path=resolve(condition['source_artifact'])
    if (sha(path)!=check['artifact_sha256'] or sha(probe_path)!=check['probe_sha256']
            or sha(source_path)!=condition['source_sha256']):
        raise ValueError('Composition artifact, probe, or paired source changed after audit')
    payload=_read_pickle(path);source=_read_pickle(source_path);probe=_read_pickle(probe_path)
    ordinary,mapped=validate_paired_leaves(source['ordinary_leaves'],source['mapped_leaves'],source['n_classes'])
    if (source.get('merger_precision')!=MERGER_PRECISION
            or source.get('format')!='paired-ordinary-anchored-leaves-v1'
            or source.get('condition_key')!=condition['condition_key']
            or source.get('protocol_id')!=protocol['protocol_id']):
        raise ValueError('Paired source protocol or precision identity differs')
    ordinary_before={k:l.fingerprint() for k,l in ordinary.items()}
    mapped_before={k:l.fingerprint() for k,l in mapped.items()}
    state=check['state']
    expected_ids=list(LEAF_IDS if state=='fourth_arrival' else LEAF_IDS[1:])
    expected_mapped={key:mapped_before[key] for key in expected_ids}
    if state not in STATES or check['expected_leaf_ids']!=expected_ids:
        raise ValueError('Unexpected serving state or surviving leaf identities')
    allowed_artifact_fields={'format','encoder','n_classes','levels','merge_seed','leaves',
        'root_tokens','root_labels','root_lineage','guarantee','beta','preserve_single_leaf',
        'compiler_config','compiler_kind','merger_state_sha256','merger_checkpoint_sha256',
        'merger_checkpoint_path','backbone_identity','root_initialization_lineage',
        'lineage_semantics','merge_semantics','merger_state_dict','merger_precision'}
    if (set(payload)!=allowed_artifact_fields
            or payload['root_lineage']!=payload['root_initialization_lineage']):
        raise ValueError('A11 contains unexpected state or inconsistent stored initialization lineage')
    serialized_leaves=payload['leaves']
    if (len(serialized_leaves)!=len(expected_ids)
            or {l.leaf_id:l.fingerprint() for l in serialized_leaves}!=expected_mapped
            or any(set(vars(l))!=LEAF_FIELDS or l.rows_compiled!=mapped[l.leaf_id].rows_compiled
                   or l.compile_seed!=mapped[l.leaf_id].compile_seed for l in serialized_leaves)):
        raise ValueError('A11 contains an unrelated, removed, or ephemeral mapped leaf')
    calibration_exact=pickle.dumps(payload['encoder'],protocol=5)==pickle.dumps(source['encoder'],protocol=5)
    if (not calibration_exact or payload['n_classes']!=source['n_classes']
            or tuple(payload['levels'])!=LEVELS or tuple(source['levels'])!=LEVELS
            or payload['merge_seed']!=source['merge_seed']
            or payload.get('merger_precision')!=MERGER_PRECISION or protocol['merger_precision']!=MERGER_PRECISION
            or payload['beta']!=protocol['beta'] or payload['preserve_single_leaf'] is not True
            or payload['merger_checkpoint_sha256']!=protocol['checkpoint_sha256']
            or payload['backbone_identity']!=protocol['backbone_sha256']
            or payload['merger_state_dict'] is not None):
        raise ValueError('A11 calibration, precision, root recipe, or shared state differs')
    if (probe['state']!=state or probe['expected_leaf_ids']!=expected_ids
            or set(probe['expected_log_probs'])!=set(LEVELS)):
        raise ValueError('Held-out probe state, labels, or prefix identities differ')
    frame=probe['raw_test_frame'];n_classes=source['n_classes']
    row=next(row for row in condition['rows'] if row['state']==state and row['arm']=='A11')
    if len(frame)!=min(32,row['n_test']) or n_classes!=row['n_classes']:
        raise ValueError('Held-out probe size or class vocabulary differs')
    memory=BF16LearnedDeploymentMemory.load(path,runtime.device,
        merger_path=resolve(protocol['checkpoint']),compiler_factory=compiler_factory,
        expected_backbone_identity=protocol['backbone_sha256'])
    serialized_exact=(torch.equal(memory.root_tokens.cpu(),payload['root_tokens'])
        and torch.equal(memory.root_labels.cpu(),payload['root_labels'])
        and memory.root_initialization_lineage==payload['root_initialization_lineage'])
    merger_before=compiler_state_sha256(memory.compiler)
    if (merger_before!=condition['shared_state_before']['compiler']
            or compiler_state_sha256(runtime.model)!=condition['shared_state_before']['backbone']):
        raise ValueError('Fresh compiler/backbone state differs from the paired fit identity')
    loaded_before={key:leaf.fingerprint() for key,leaf in memory.leaves.items()}
    fresh=BF16LearnedDeploymentMemory(source['encoder'],source['n_classes'],memory.compiler,
        source['levels'],source['merge_seed'],beta=protocol['beta'],
        compiler_config=memory.compiler_config,checkpoint_path=resolve(protocol['checkpoint']),
        backbone_identity=protocol['backbone_sha256'])
    # Take new detached copies from the independent paired-source artifact,
    # using reverse insertion order. No serialized root is an input.
    fresh.leaves={key:mapped[key].cpu_copy() for key in reversed(expected_ids)}
    for leaf in fresh.leaves.values():
        leaf.tokens=leaf.tokens.to(runtime.device);leaf.labels=leaf.labels.to(runtime.device)
    fresh.rebuild()
    reverse_exact=(torch.equal(fresh.root_tokens,memory.root_tokens)
        and torch.equal(fresh.root_labels,memory.root_labels)
        and fresh.root_initialization_lineage==memory.root_initialization_lineage)
    baseline=DeploymentMemory(source['encoder'],source['n_classes'],source['levels'],source['merge_seed'])
    baseline.leaves=dict(reversed(list(fresh.leaves.items())));baseline.rebuild()
    with torch.no_grad():
        zero,zero_labels,zero_lineage=functional_merge(memory.compiler,fresh.leaves,
            k=512,seed=source['merge_seed'],beta=0,n_classes=source['n_classes'])
    zero_exact=(torch.equal(zero,baseline.root_tokens) and torch.equal(zero_labels,baseline.root_labels)
                and zero_lineage==baseline.root_lineage)
    errors={};fresh_errors={}
    for k in LEVELS:
        expected=np.asarray(probe['expected_log_probs'][k])
        if expected.shape!=(len(frame),n_classes) or not np.isfinite(expected).all():
            raise ValueError('Held-out probe log probabilities are malformed or nonfinite')
        actual=memory.predict(frame,runtime,k).detach().cpu().numpy()
        rebuilt=fresh.predict(frame,runtime,k).detach().cpu().numpy()
        if not np.isfinite(actual).all() or not np.isfinite(rebuilt).all():
            raise ValueError('Reconstructed predictions are nonfinite')
        errors[str(k)]=float(np.max(np.abs(actual-expected)))
        fresh_errors[str(k)]=float(np.max(np.abs(rebuilt-expected)))
    paired_unchanged=(ordinary_before=={k:l.fingerprint() for k,l in ordinary.items()}
        and mapped_before=={k:l.fingerprint() for k,l in mapped.items()})
    serving_unchanged=(loaded_before==expected_mapped
        and {k:l.fingerprint() for k,l in memory.leaves.items()}==expected_mapped
        and {k:l.fingerprint() for k,l in fresh.leaves.items()}==expected_mapped)
    merger_unchanged=merger_before==compiler_state_sha256(memory.compiler)==compiler_state_sha256(fresh.compiler)
    removed_absent=('batch-0' not in memory.leaves and 'batch-0' not in fresh.leaves
        and all(key!='batch-0' for key,_ in memory.root_initialization_lineage)
        and all(key!='batch-0' for key,_ in fresh.root_initialization_lineage))
    maximum=max(*errors.values(),*fresh_errors.values())
    passed=bool(serialized_exact and reverse_exact and zero_exact and paired_unchanged
        and serving_unchanged and merger_unchanged and maximum<=tolerance
        and (state!='after_removal' or removed_absent))
    return {'condition_key':condition['condition_key'],'dataset':condition['dataset'],
        'seed':condition['seed'],'order':condition['order'],'state':state,
        'protocol_id':protocol['protocol_id'],'merger_precision':MERGER_PRECISION,
        'artifact':str(path),'artifact_sha256':sha(path),'probe_sha256':sha(probe_path),
        'source_artifact':str(source_path),'source_artifact_sha256':sha(source_path),
        'condition_manifest_sha256':sha(resolve(condition['_condition_manifest_path'])) if '_condition_manifest_path' in condition else None,
        'checkpoint_sha256':protocol['checkpoint_sha256'],'backbone_sha256':protocol['backbone_sha256'],
        'expected_leaf_ids':expected_ids,'surviving_leaf_ids':sorted(memory.leaves),
        'source_leaf_ids':list(LEAF_IDS),'ordinary_source_leaf_fingerprints':ordinary_before,
        'mapped_source_leaf_fingerprints':mapped_before,'leaf_fingerprints':loaded_before,
        'paired_source_labels_rows_seeds_exact':True,'source_leaf_fingerprints_match':loaded_before==expected_mapped,
        'calibration_encoder_identity_exact':calibration_exact,'serialized_root_exact':serialized_exact,
        'reverse_survivor_reconstruction_exact':reverse_exact,'blend_zero_identity_exact':zero_exact,
        'paired_source_leaves_unchanged':paired_unchanged,'leaves_unchanged':serving_unchanged,
        'merger_unchanged':merger_unchanged,'ephemeral_leaf_state_absent':True,
        'removal_check_applicable':state=='after_removal','deleted_batch0_absent':removed_absent,
        'prefix_errors':errors,'fresh_survivor_prefix_errors':fresh_errors,'max_logprob_error':maximum,
        'heldout_probe_rows':len(frame),'fresh_process':True,'loaded_training_dataset':False,
        'heldout_probe_only':True,'passed':passed}


def _valid_sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def canonical_class_counts(counts, *, n_classes, n_rows):
    """Treat omitted known classes as zero without accepting malformed counts.

    Original shard manifests list present classes only; the paired runner lists
    the full fixed calibration vocabulary. Validate both representations before
    expanding them to the same vocabulary. Even an unknown zero-count class is
    rejected, and the complete counts must sum to the recorded shard size.
    """
    if (not isinstance(n_classes,int) or isinstance(n_classes,bool) or n_classes<2
            or not isinstance(n_rows,int) or isinstance(n_rows,bool) or n_rows<2
            or not isinstance(counts,dict)):
        raise ValueError('Malformed class-count vocabulary, row count, or mapping')
    vocabulary={str(c) for c in range(n_classes)}
    if any(not isinstance(key,str) or key not in vocabulary for key in counts):
        raise ValueError('Class counts contain unknown or noncanonical class identities')
    if any(not isinstance(value,int) or isinstance(value,bool) or value<0 for value in counts.values()):
        raise ValueError('Class counts must contain nonnegative integer values')
    if sum(counts.values())!=n_rows:
        raise ValueError('Class counts do not sum to the recorded shard size')
    return tuple(counts.get(str(c),0) for c in range(n_classes))


def _audit_fit_records(record, ordinary, mapped, original, protocol, n_classes):
    fits=record['fit_records']
    if len(fits)!=4 or {r['leaf_id'] for r in fits}!=set(LEAF_IDS):
        raise ValueError('The paired fit ledger is incomplete or duplicated')
    matched=('encoded_pool_sha256','initial_tokens_sha256','initial_labels_sha256',
             'teacher_fold_output_sha256','first_context_sha256','initial_indices_sha256',
             'oof_half_sha256','minibatch_prefix_sha256')
    originals={r['leaf_id']:r for r in original['leaves']}
    for fit in fits:
        key=fit['leaf_id'];index=int(key.rsplit('-',1)[1]);leaf=ordinary[key]
        if (fit['compile_seed']!=record['seed']*10000+index or fit['compile_seed']!=leaf.compile_seed
                or fit['n_rows']!=leaf.rows_compiled or fit['n_rows']!=originals[key]['n_rows']
                or fit['split_sha256']!=originals[key]['split_sha256']
                or canonical_class_counts(fit['class_counts'],n_classes=n_classes,n_rows=fit['n_rows'])
                    !=canonical_class_counts(originals[key]['class_counts'],n_classes=n_classes,n_rows=originals[key]['n_rows'])):
            raise ValueError('Fresh paired fit no longer matches its own original shard')
        paired=fit['paired_audit']
        if (paired.get('all_paired_inputs_exact') is not True
                or set(paired['matched_fields'])!=set(matched) or len(paired['matched_fields'])!=len(matched)):
            raise ValueError('Paired teacher/initialization/input audit is missing')
        for field in matched:
            a,b=paired['ordinary'][field],paired['mapped'][field]
            values=a if isinstance(a,list) else [a]
            if a!=b or not values or not all(_valid_sha(v) for v in values):
                raise ValueError('Actual ordinary/mapped input or teacher hashes differ')
        n=leaf.rows_compiled;seed=leaf.compile_seed
        halves=np.array_split(np.random.default_rng(seed+1234).permutation(n),2)
        if paired['ordinary']['oof_half_sha256']!=[_array_sha(v) for v in halves]:
            raise ValueError('Recorded OOF folds differ from the declared local RNG')
        generator=torch.Generator(device='cpu').manual_seed(seed);draws=hashlib.sha256()
        for _ in range(protocol['steps']):
            sample=torch.randint(n,(min(512,n),),generator=generator)
            prefix=LEVELS[int(torch.randint(len(LEVELS),(1,),generator=generator))]
            draws.update(sample.numpy().tobytes());draws.update(np.asarray([prefix],dtype=np.int64).tobytes())
        if paired['ordinary']['minibatch_prefix_sha256']!=draws.hexdigest():
            raise ValueError('Recorded minibatches/prefixes differ from declared local RNG')
        # The selected raw labels are integer class identities; the deployment
        # stores an equivalent float32 vector with no learnable labels.
        if paired['ordinary']['initial_labels_sha256']!=_array_sha(leaf.labels.cpu().numpy().astype(np.int64)):
            raise ValueError('Paired initial-label audit differs from exported fixed labels')
        for kind in ['ordinary','mapped']:
            audit=paired[kind]
            if audit.get('actual_local_inputs_match_plan') is not True or audit.get('initial_context_exact') is not True:
                raise ValueError('Actual local fitting did not preserve paired initialization/inputs')
            for gradient in ['context','variables']:
                summary=audit['gradient_checks'][gradient]
                if (summary['count']!=protocol['steps'] or summary['all_finite'] is not True
                        or not 0<summary['nonzero_count']<=protocol['steps']
                        or not np.isfinite([summary['norm_min'],summary['norm_max']]).all()
                        or not 0<=summary['norm_min']<=summary['norm_max']):
                    raise ValueError('Local finite-gradient audit is incomplete')
            stats=fit[kind+'_compile']
            for field in ['encoding_seconds','teacher_seconds','optimize_seconds','compile_seconds']:
                if not np.isfinite(stats[field]) or stats[field]<0:
                    raise ValueError('Invalid complete local compilation accounting')
            if stats['n_shard_rows']!=n or stats['unique_init_rows']!=min(512,n):
                raise ValueError('Compiled local row/initialization counts differ')
        stats=fit['mapped_compile']
        if (stats['composition_beta']!=protocol['beta'] or stats['initial_output_exact'] is not True
                or stats['compiler_forward_calls']!=protocol['steps']+1
                or stats['shared_compiler_frozen'] is not True or stats['anchor_stored'] is not False
                or stats['stored_slot_values']!=mapped[key].tokens.numel()
                or stats['trainable_slot_values']!=mapped[key].tokens.numel()):
            raise ValueError('Mapped leaf anchor/materialization/storage contract is not satisfied')
        if (fit.get('same_fixed_labels') is not True or fit.get('rows_compiled')!=n
                or fit.get('ordinary_fingerprint')!=ordinary[key].fingerprint()):
            raise ValueError('Ordinary pair fingerprint differs from stored leaf')
        if fit.get('mapped_fingerprint')!=mapped[key].fingerprint():
            raise ValueError('Mapped pair fingerprint differs from stored leaf')


def audit_inputs(directory):
    """Strict CPU-only provenance and grid validation before runtime creation."""
    directory=resolve(directory);protocol_path=directory/'protocol.json'
    protocol=json.loads(protocol_path.read_text());pid=protocol['protocol_id']
    content={k:v for k,v in protocol.items() if k!='protocol_id'}
    if hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()[:16]!=pid:
        raise ValueError('Composition protocol identity is invalid')
    smoke=protocol.get('smoke');names=protocol['datasets'];seeds=protocol['seeds'];orders=protocol['orders']
    expected_count=1 if smoke is True else 16
    # Keep this diagnostic's initial cohort distinct from any later extension.
    if (protocol['version']!='paired_anchored_leaf_factorial_v1' or smoke not in [True,False]
            or (smoke and names!=['APSFailure'])
            or (not smoke and (set(names)!=DATASETS or len(names)!=8))
            or seeds!=[41] or orders!=(['iid'] if smoke else ['iid','classsorted'])
            or protocol['states']!=list(STATES) or protocol['arms']!=list(ARMS)
            or protocol['expected_conditions']!=expected_count or protocol['expected_rows']!=expected_count*16
            or protocol['expected_exports']!=expected_count*2 or protocol['expected_source_leaves']!=expected_count*8
            or protocol['levels']!=list(LEVELS) or protocol['steps']!=100 or protocol['lr']!=.03
            or protocol['kl_weight']!=1 or protocol['calibration_rows']!=512 or protocol['calibration_seed']!=2027
            or protocol['shards']!=4 or protocol['test_cap']!=2000 or protocol['beta']!=.25
            or protocol['merger_precision']!=MERGER_PRECISION or protocol['timing_repeats']<3):
        raise ValueError('Composition cohort, objective, precision, or budget differs from the locked initial grid')
    for name,expected in protocol['source_sha256'].items():
        if sha(resolve(name))!=expected:raise ValueError('Composition execution source changed: '+name)
    required_sources={'benchmark_composition_leaf_revision.py','compile_composition_leaf_revision.py',
                      'learned_deployment_memory_bf16_revision.py','learned_deployment_memory_revision.py'}
    if not required_sources<=set(protocol['source_sha256']):
        raise ValueError('Composition execution sources are incompletely bound')
    locked=resolve(protocol['locked_protocol_path'])
    if sha(locked)!=protocol['locked_protocol_sha256'] or locked.read_text()!=protocol['locked_protocol_text']:
        raise ValueError('The predeclared composition protocol document changed')
    for path_field,hash_field in [('checkpoint','checkpoint_sha256'),('selection','selection_sha256')]:
        if sha(resolve(protocol[path_field]))!=protocol[hash_field]:raise ValueError('Shared checkpoint/selection identity mismatch')
    selection_path=resolve(protocol['selection']);selection=json.loads(selection_path.read_text())
    training_path=selection_path.parent/'training_protocol.json';completion_path=selection_path.parent/'training_completion.json'
    training=json.loads(training_path.read_text());training_complete=json.loads(completion_path.read_text())
    if (selection!=protocol['selection_record'] or selection['step']!=900 or selection['beta']!=.25
            or selection['identity_selected'] is not False or selection['checkpoint_sha256']!=protocol['checkpoint_sha256']
            or training['protocol_id']!=selection['protocol_id'] or training['config']['smoke'] is not False
            or training_complete['complete'] is not True
            or training_complete['selected_checkpoint_sha256']!=protocol['checkpoint_sha256']
            or sha(training_path)!=protocol['training_protocol_sha256']
            or sha(completion_path)!=protocol['training_completion_sha256']):
        raise ValueError('Composition synthetic selection/training provenance is invalid')
    for name,expected in training['source_sha256'].items():
        if sha(resolve(name))!=expected:raise ValueError('Frozen synthetic training source changed: '+name)
    manifest_path=resolve(protocol['checkpoint_manifest_path'])
    if sha(manifest_path)!=protocol['checkpoint_manifest_sha256']:
        raise ValueError('Frozen inference manifest changed')
    manifest=json.loads(manifest_path.read_text())
    candidates=[r for r in manifest['checkpoints'] if Path(r['workspace_path']).name=='tabdpt1_2.safetensors']
    if (len(candidates)!=1 or candidates[0]['sha256']!=protocol['backbone_sha256']
            or sha(resolve(candidates[0]['workspace_path']))!=protocol['backbone_sha256']):
        raise ValueError('Frozen prediction-backbone identity mismatch')
    for name,expected in manifest['library_sources'].items():
        if sha(resolve(name))!=expected:raise ValueError('Frozen inference library changed: '+name)
    cohort=list(itertools.product(names,seeds,orders));identities={condition_key(*c):c for c in cohort}
    source_directory=resolve(protocol['source_directory'])
    if resolve(protocol['original_split_source_directory']).resolve()!=source_directory.resolve():
        raise ValueError('Mixed original source directories')
    if set(protocol['original_evidence_sha256'])!={'protocol.json','summary.json','fresh_process_verification.jsonl'}:
        raise ValueError('Original source evidence bindings are incomplete')
    for name,expected in protocol['original_evidence_sha256'].items():
        if sha(source_directory/name)!=expected:raise ValueError('Original source certificate changed: '+name)
    original_protocol=json.loads((source_directory/'protocol.json').read_text())
    original_summary=json.loads((source_directory/'summary.json').read_text())
    original_checks=[json.loads(line) for line in (source_directory/'fresh_process_verification.jsonl').read_text().splitlines() if line.strip()]
    original_expected={condition_key(d,s,o) for d,s,o in itertools.product(DATASETS,[41,42,43],['iid','classsorted'])}
    if (set(original_protocol['datasets'])!=DATASETS or len(original_protocol['datasets'])!=8
            or original_protocol['seeds']!=[41,42,43] or set(original_protocol['orders'])!={'iid','classsorted'}
            or original_protocol['smoke'] is not False or original_summary['protocol_id']!=original_protocol['protocol_id']
            or original_summary.get('protocol_complete') is not True
            or original_summary.get('fresh_process_verification_complete') is not True
            or original_summary['observed_conditions']!=48 or original_summary['observed_rows']!=240
            or len(original_checks)!=48 or {r['condition_key'] for r in original_checks}!=original_expected
            or any(r['protocol_id']!=original_protocol['protocol_id'] or r.get('passed') is not True for r in original_checks)):
        raise ValueError('Original source lacks its complete48-condition verification certificate')
    if set(protocol['original_split_manifests'])!=set(identities):
        raise ValueError('Original paired split manifest grid is incomplete')
    expected={(key,state,arm) for key in identities for state in STATES for arm in ARMS}
    grid=json.loads((directory/'expected_grid.json').read_text())
    grid_cells=[(r['condition_key'],r['state'],r['arm']) for r in grid['cells']]
    if (grid['protocol_id']!=pid or len(grid['conditions'])!=expected_count or set(grid['conditions'])!=set(identities)
            or len(grid_cells)!=len(expected) or set(grid_cells)!=expected):
        raise ValueError('Expected composition ledger is incomplete or duplicated')
    completion=json.loads((directory/'completion.json').read_text());rows=pd.read_csv(directory/'results.csv')
    for name in ['protocol','expected_grid','run_manifest','runtime_manifest']:
        if completion[name+'_sha256']!=sha(directory/(name+'.json')):
            raise ValueError('Composition completion manifest binding is stale: '+name)
    run=json.loads((directory/'run_manifest.json').read_text())
    runtime=json.loads((directory/'runtime_manifest.json').read_text())
    if (run['protocol_id']!=pid or run['protocol_sha256']!=sha(protocol_path)
            or run['expected_grid_sha256']!=sha(directory/'expected_grid.json')
            or run['checkpoint_sha256']!=protocol['checkpoint_sha256'] or run['source_sha256']!=protocol['source_sha256']
            or run['expected_conditions']!=expected_count or run['expected_rows']!=len(expected)
            or run['stage']!='initial_seed41' or runtime['protocol_id']!=pid
            or runtime['backbone_sha256']!=protocol['backbone_sha256']
            or resolve(runtime['backbone_path']).resolve()!=resolve(candidates[0]['workspace_path']).resolve()):
        raise ValueError('Composition run/runtime identity differs')
    actual=[(condition_key(r.dataset,int(r.seed),r.order),r.state,r.arm) for r in rows.itertuples()]
    if (completion.get('status')!='complete' or completion.get('complete') is not True or completion['protocol_id']!=pid
            or completion['conditions']!=expected_count or completion['rows']!=len(expected) or completion['errors']!=0
            or completion['results_sha256']!=sha(directory/'results.csv') or len(actual)!=len(expected) or set(actual)!=expected
            or set(rows.protocol_id)!={pid} or not (rows.fold==0).all()
            or not np.isfinite(rows[['auc','accuracy','log_loss','batch1_seconds','batch1000_seconds']].to_numpy()).all()
            or not rows.auc.between(0,1).all() or not rows.accuracy.between(0,1).all()
            or (rows[['log_loss','batch1_seconds','batch1000_seconds']]<0).any().any()):
        raise ValueError('Composition results are incomplete, duplicated, nonfinite or stale')
    paths={p.stem:p for p in (directory/'conditions').glob('*.json')}
    source_paths={p.stem:p for p in (directory/'sources').glob('*.pkl')}
    probability_paths={p.stem:p for p in (directory/'probabilities').glob('*.npz')}
    artifacts={p.stem:p for p in (directory/'artifacts').glob('*.pkl') if not p.name.endswith('.probe.pkl')}
    probes={p.name.removesuffix('.probe.pkl') for p in (directory/'artifacts').glob('*.probe.pkl')}
    state_keys={key+'--'+state for key in identities for state in STATES}
    if (set(paths)!=set(identities) or set(source_paths)!=set(identities) or set(probability_paths)!=set(identities)
            or set(artifacts)!=state_keys or probes!=state_keys):
        raise ValueError('Composition condition/source/artifact/probe files are incomplete or unexpected')
    records=[]
    for key,identity in sorted(identities.items()):
        record=json.loads(paths[key].read_text())
        if (record.get('complete') is not True or record['condition_key']!=key or record['protocol_id']!=pid
                or (record['dataset'],record['seed'],record['order'])!=identity or len(record['rows'])!=16
                or len(record['checks'])!=2 or {c['state'] for c in record['checks']}!=set(STATES)
                or any(record.get(k) is not True for k in ['all_paired_inputs_exact','shared_weights_unchanged','source_leaves_unchanged'])
                or record['shared_state_before']!=record['shared_state_after']
                or record['shared_state_before']['backbone']!=runtime['model_state_sha256']):
            raise ValueError('Composition condition identity, pairing or frozen-state check failed')
        row_keys=['dataset','seed','order','state','arm']
        selected=rows[(rows.dataset==identity[0])&(rows.seed==identity[1])&(rows.order==identity[2])]
        pd.testing.assert_frame_equal(selected.set_index(row_keys).sort_index(),
            pd.DataFrame(record['rows']).set_index(row_keys).sort_index(),check_dtype=False,atol=1e-12,rtol=0)
        source_path=source_paths[key]
        if resolve(record['source_artifact']).resolve()!=source_path.resolve() or sha(source_path)!=record['source_sha256']:
            raise ValueError('Paired source artifact identity mismatch')
        original_path=source_directory/'conditions'/f'{key}.json'
        if sha(original_path)!=protocol['original_split_manifests'][key]:raise ValueError('Original shard manifest changed')
        original=json.loads(original_path.read_text())
        if (original['condition_key']!=key or original['protocol_id']!=original_protocol['protocol_id']
                or original['condition_complete'] is not True
                or record['calibration_sha256']!=original['rows'][0]['calibration_sha256']):
            raise ValueError('Original split/calibration identity is invalid')
        source=_read_pickle(source_path)
        allowed={'format','condition_key','protocol_id','encoder','n_classes','levels','merge_seed',
                 'ordinary_leaves','mapped_leaves','leaf_fingerprints','calibration_sha256',
                 'compiler_checkpoint_sha256','backbone_sha256','beta','guarantee','merger_precision'}
        if (set(source)!=allowed or source['format']!='paired-ordinary-anchored-leaves-v1'
                or source['condition_key']!=key or source['protocol_id']!=pid or source['merge_seed']!=identity[1]
                or tuple(source['levels'])!=LEVELS or source['merger_precision']!=MERGER_PRECISION
                or source['compiler_checkpoint_sha256']!=protocol['checkpoint_sha256']
                or source['backbone_sha256']!=protocol['backbone_sha256'] or source['beta']!=protocol['beta']
                or source['calibration_sha256']!=record['calibration_sha256']):
            raise ValueError('Paired source payload contains unexpected state or mismatched provenance')
        ordinary,mapped=validate_paired_leaves(source['ordinary_leaves'],source['mapped_leaves'],source['n_classes'])
        fingerprints={kind:{k:l.fingerprint() for k,l in family.items()}
                      for kind,family in [('ordinary',ordinary),('mapped',mapped)]}
        if not (fingerprints==source['leaf_fingerprints']==record['source_leaf_fingerprints_before']==record['source_leaf_fingerprints_after']):
            raise ValueError('Paired source leaf fingerprints differ')
        _audit_fit_records(record,ordinary,mapped,original,protocol,source['n_classes'])
        probability_path=probability_paths[key]
        if (resolve(record['probability_artifact']).resolve()!=probability_path.resolve()
                or sha(probability_path)!=record['probability_sha256']):
            raise ValueError('Composition probability artifact identity mismatch')
        with np.load(probability_path,allow_pickle=False) as archive:
            if set(archive.files)!={'y_test'}|{f'{s}__{a}' for s in STATES for a in ARMS}:
                raise ValueError('Composition probability artifact grid differs')
            labels=archive['y_test']
            if labels.ndim!=1 or not np.isfinite(labels).all() or (labels<0).any() or (labels>=source['n_classes']).any():
                raise ValueError('Saved test labels are invalid')
            for row in record['rows']:
                prediction=archive[f"{row['state']}__{row['arm']}"]
                n_leaves=4 if row['state']=='fourth_arrival' else 3
                if (prediction.shape!=(len(labels),source['n_classes']) or not np.isfinite(prediction).all()
                        or (prediction<0).any() or (prediction>1).any()
                        or not np.allclose(prediction.sum(1),1,atol=1e-6,rtol=0)
                        or row['n_test']!=len(labels) or row['n_classes']!=source['n_classes']
                        or row['n_leaves']!=n_leaves
                        or row['k']!=(512*n_leaves if row['arm'].endswith('_union') else 512)):
                    raise ValueError('Stored probability metrics have invalid shapes, values, or budget identities')
        for check in record['checks']:
            state=check['state'];artifact=artifacts[key+'--'+state];probe=artifact.with_suffix('.probe.pkl')
            ids=list(LEAF_IDS if state=='fourth_arrival' else LEAF_IDS[1:])
            if (resolve(check['artifact']).resolve()!=artifact.resolve() or sha(artifact)!=check['artifact_sha256']
                    or resolve(check['probe']).resolve()!=probe.resolve() or sha(probe)!=check['probe_sha256']
                    or check['expected_leaf_ids']!=ids
                    or check['leaf_fingerprints']!={kind:{k:values[k] for k in ids} for kind,values in fingerprints.items()}
                    or any(check.get(field) is not True for field in ['fresh_survivor_reconstruction_exact','prefix_slices_exact','removed_leaf_absent_from_lineage'])
                    or set(check['reload_errors'])!={str(k) for k in LEVELS}
                    or any(not np.isfinite(v) or v>1e-6 or v<0 for v in check['reload_errors'].values())):
                raise ValueError('A11 export/checkpoint/prefix/source validation failed')
        record['_condition_manifest_path']=str(paths[key].resolve())
        records.append(record)
    return {'directory':directory,'protocol':protocol,'conditions':records,
        'source_directory':source_directory.resolve(),'backbone_path':resolve(candidates[0]['workspace_path']),
        'experiment_protocol_sha256':sha(protocol_path),'results_sha256':sha(directory/'results.csv'),
        'expected_grid_sha256':sha(directory/'expected_grid.json')}


def verification_protocol(audited):
    protocol=audited['protocol']
    sources=['verify_composition_variant_revision.py','verify_learned_merge_revision.py',
             'learned_deployment_memory_bf16_revision.py','learned_deployment_memory_revision.py',
             'deployment_memory_revision.py']
    return {'version':VERSION,'protocol_id':protocol['protocol_id'],
        'experiment_protocol_id':protocol['protocol_id'],'source_directory':str(audited['source_directory']),
        'paired_source_directory':str((audited['directory']/'sources').resolve()),
        'smoke':protocol['smoke'],'datasets':protocol['datasets'],'seeds':protocol['seeds'],
        'orders':protocol['orders'],'states':list(STATES),'expected_conditions':protocol['expected_conditions'],
        'expected_artifacts':protocol['expected_exports'],'expected_source_leaves':protocol['expected_source_leaves'],
        'prefixes':list(LEVELS),'tolerance':1e-6,'merger_precision':MERGER_PRECISION,
        'checkpoint_sha256':protocol['checkpoint_sha256'],'backbone_sha256':protocol['backbone_sha256'],
        'experiment_protocol_sha256':audited['experiment_protocol_sha256'],'results_sha256':audited['results_sha256'],
        'expected_grid_sha256':audited['expected_grid_sha256'],
        'source_sha256':{name:sha(ROOT/name) for name in sources},
        'loaded_training_dataset':False,'heldout_probe_only':True,
        'scope':'Saved paired ordinary/mapped leaf artifacts, fitted fixed calibration, immutable manifests, shared weights and held-out probes only; no leaf optimizer or training dataset access.'}


def write_completion(directory, records, verification):
    directory=Path(directory)
    expected={(condition_key(d,s,o),state) for d,s,o in itertools.product(
        verification['datasets'],verification['seeds'],verification['orders']) for state in STATES}
    observed=[(r['condition_key'],r['state']) for r in records]
    exact=len(observed)==len(expected) and set(observed)==expected
    required=('paired_source_labels_rows_seeds_exact','source_leaf_fingerprints_match',
              'calibration_encoder_identity_exact','serialized_root_exact','reverse_survivor_reconstruction_exact',
              'blend_zero_identity_exact','paired_source_leaves_unchanged','leaves_unchanged','merger_unchanged',
              'ephemeral_leaf_state_absent','fresh_process','heldout_probe_only')
    passed=bool(exact and verification['merger_precision']==MERGER_PRECISION and all(
        r.get('passed') is True and r['protocol_id']==verification['protocol_id']
        and r['merger_precision']==MERGER_PRECISION and r['loaded_training_dataset'] is False
        and all(r.get(key) is True for key in required)
        and (r['state']!='after_removal' or r.get('deleted_batch0_absent') is True)
        and np.isfinite(r['max_logprob_error']) and 0<=r['max_logprob_error']<=1e-6
        and set(r['prefix_errors'])=={str(k) for k in LEVELS}
        and set(r['fresh_survivor_prefix_errors'])=={str(k) for k in LEVELS}
        and all(np.isfinite(v) and 0<=v<=1e-6 for group in ['prefix_errors','fresh_survivor_prefix_errors'] for v in r[group].values())
        for r in records))
    ledger=directory/'fresh_process_verification.jsonl';temporary=ledger.with_suffix('.jsonl.tmp')
    temporary.write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in records));temporary.replace(ledger)
    complete={'status':'complete' if passed else 'failed','protocol_id':verification['protocol_id'],
        'merger_precision':MERGER_PRECISION,'expected_conditions':len(expected)//2,
        'expected_artifacts':len(expected),'verified_artifacts':len(records),
        'exact_condition_state_grid':exact,'all_passed':passed,'smoke':verification['smoke'],
        'max_logprob_error':max((r['max_logprob_error'] for r in records),default=None),'tolerance':1e-6,
        'checks_jsonl_sha256':sha(ledger),'verification_protocol_sha256':sha(directory/'fresh_process_protocol.json'),
        'experiment_protocol_sha256':verification['experiment_protocol_sha256'],
        'expected_grid_sha256':verification['expected_grid_sha256'],'results_sha256':verification['results_sha256'],
        'loaded_training_dataset':False,'heldout_probe_only':True,
        'scope':verification['scope']}
    atomic_json(complete,directory/'fresh_process_completion.json')
    return complete


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    args=parser.parse_args()
    block_dataset_loaders()
    audited=audit_inputs(args.directory);protocol=audited['protocol']
    verification=verification_protocol(audited)
    atomic_json(verification,audited['directory']/'fresh_process_protocol.json')
    runtime=create_runtime(audited['backbone_path'],args.device)
    records=[]
    for condition in audited['conditions']:
        for state in STATES:
            check=next(c for c in condition['checks'] if c['state']==state)
            result=verify_artifact(condition,check,protocol,runtime)
            records.append(result);print(json.dumps(result),flush=True)
            gc.collect()
            if str(runtime.device).startswith('cuda'):torch.cuda.empty_cache()
    completion=write_completion(audited['directory'],records,verification)
    print(json.dumps(completion,indent=2),flush=True)
    return 0 if completion['all_passed'] else 1


if __name__=='__main__':raise SystemExit(main())
