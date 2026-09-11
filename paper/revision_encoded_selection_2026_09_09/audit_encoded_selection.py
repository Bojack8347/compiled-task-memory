#!/usr/bin/env python3
"""Independent CPU audit of the encoded-selection comparison.

Does not import the benchmark/adapter, its score function, or its root builder.
Only trusted local caches/artifacts are unpickled. No checkpoint is instantiated.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CACHE = ROOT/'results/review_revision/cache/tabarena_classification/train_only_frames_v1_b38ad8a85e6be606'
ORIGINAL = ('APSFailure','Amazon_employee_access','Bank_Customer_Churn','Diabetes130US',
            'E-CommereShippingData','GiveMeSomeCredit','HR_Analytics_Job_Change_of_Data_Scientis','NATICUSdroid')
NATURAL = ('SDSS17','churn','online_shoppers_intention','students_dropout_and_academic_success')
MANIFEST = ROOT/'results/review_revision/learned_merge_confirmation_candidates.json'
MANIFEST_SHA = 'b646bf549d3f6a6ce83184e4ac3a65cdeceae994f10f97c2d056711e9952ff87'
OBJECTIVES = ('encoded_selected','compiled_kl')
LEVELS = (128,256,512)
ROOT_FIELDS = {'format','encoder','n_classes','levels','merge_seed','leaves','root_tokens','root_labels','root_lineage','guarantee'}
UNION_FIELDS = {'format','encoder','n_classes','tokens','labels','shards','provenance'}
LEAF_FIELDS = {'leaf_id','tokens','labels','rows_compiled','compile_seed'}
ENCODER_FIELDS = {'frame_transformer','scaler_mean','scaler_scale','first_lower','first_upper',
                  'norm_mean','norm_scale','last_lower','last_upper','max_features'}


def require(ok, message):
    if not bool(ok):
        raise ValueError(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def resolved(value, directory=ROOT):
    p=Path(value)
    return p if p.is_absolute() else directory/p


def checked(value, digest, directory=ROOT):
    p=resolved(value,directory)
    require(p.is_file() and sha(p)==digest, 'Missing or changed file: '+str(p))
    return p


def array_sha(value):
    if torch.is_tensor(value): value=value.detach().cpu().numpy()
    a=np.ascontiguousarray(value)
    h=hashlib.sha256(str((a.dtype.str,a.shape)).encode());h.update(a.tobytes())
    return h.hexdigest()


def position_sha(value):
    return hashlib.sha256(np.asarray(value,dtype='<i8').tobytes()).hexdigest()


def ordered_indices(y,k,seed):
    """Independent class-deficit selector, including deterministic ties."""
    y=np.asarray(y,dtype=np.int64);rng=np.random.default_rng(seed)
    classes,counts=np.unique(y,return_counts=True)
    bags=[list(rng.permutation(np.flatnonzero(y==c))) for c in classes]
    used=np.zeros(len(classes),dtype=np.int64);out=[]
    for slot in range(min(k,len(y))):
        if slot<len(classes): selected=slot
        else:
            deficit=(slot+1)*counts/counts.sum()-used
            deficit[used>=counts]=-np.inf
            selected=int(np.argmax(deficit))
        out.append(bags[selected][used[selected]]);used[selected]+=1
    return np.resize(np.asarray(out,dtype=np.int64),k)


def recreate_partitions(bundle,cohort,seed,order):
    y=np.asarray(bundle.y_train)
    if cohort=='original':
        require(bundle.name in ORIGINAL and order in ('iid','classsorted'),'Invalid original cohort')
        cal,pool=train_test_split(np.arange(len(y)),train_size=512,stratify=y,random_state=2027)
        cal=np.sort(cal);rng=np.random.default_rng(seed)
        arrival=(rng.permutation(pool) if order=='iid' else
                 pool[np.argsort(y[pool]+rng.uniform(0,.5,len(pool)))])
        return cal,np.array_split(arrival,4),np.array([],dtype=np.int64)
    require(cohort=='natural' and bundle.name in NATURAL and order in ('grouped','groupediid'),'Invalid natural cohort')
    require(sha(MANIFEST)==MANIFEST_SHA,'Locked natural manifest changed')
    record=next(r for r in json.loads(MANIFEST.read_text())['candidate_records'] if r['dataset']==bundle.name)
    require(sha(resolved(record['cache_path']))==record['cache_sha256'],'Natural cache differs from lock')
    values=bundle.raw_X_train[record['group_field']].astype(str).to_numpy()
    candidates=np.flatnonzero(np.isin(values,record['calibration_groups']))
    cal=np.sort(np.random.default_rng(2027).choice(candidates,512,replace=False))
    require(np.array_equal(cal,record['calibration_positions']),'Natural calibration differs')
    quarantine=np.setdiff1d(candidates,cal)
    blocks=[np.flatnonzero(np.isin(values,groups)) for groups in record['leaf_groups']]
    require([len(b) for b in blocks]==record['leaf_rows'],'Natural block sizes differ')
    require([position_sha(b) for b in blocks]==record['leaf_position_sha256'],'Natural positions differ')
    rng=np.random.default_rng(seed);order_ids=rng.permutation(4)
    sizes=[len(blocks[i]) for i in order_ids]
    if order=='grouped': result=[blocks[i] for i in order_ids]
    else: result=np.split(rng.permutation(np.sort(np.concatenate(blocks))),np.cumsum(sizes)[:-1])
    return cal,result,quarantine


def test_positions(y,cap):
    if len(y)<=cap:return np.arange(len(y))
    idx,_=train_test_split(np.arange(len(y)),train_size=cap,stratify=y,random_state=4040)
    return np.sort(idx)


def binary_auc(y,score):
    """Mann–Whitney rank AUC with half credit for exact ties; no sklearn metrics."""
    y=np.asarray(y,dtype=bool);n_pos=int(y.sum());n_neg=len(y)-n_pos
    if n_pos==0 or n_neg==0:return None
    ix=np.argsort(score,kind='mergesort');sorted_score=np.asarray(score)[ix]
    starts=np.r_[0,np.flatnonzero(sorted_score[1:]!=sorted_score[:-1])+1]
    stops=np.r_[starts[1:],len(y)];rank_sum=0.
    for start,stop in zip(starts,stops):
        rank_sum+=(start+1+stop)*.5*int(y[ix[start:stop]].sum())
    return (rank_sum-n_pos*(n_pos+1)/2)/(n_pos*n_neg)


def metrics(log_probs,y,n_classes):
    lp=np.asarray(log_probs);y=np.asarray(y)
    require(lp.dtype==np.float32 and lp.shape==(len(y),n_classes) and np.isfinite(lp).all(),'Invalid saved log probabilities')
    require(np.issubdtype(y.dtype,np.integer) and ((y>=0)&(y<n_classes)).all(),'Invalid metric labels')
    # Preserve the declared float32 exponential/renormalization before independent ranking.
    p=torch.from_numpy(lp.copy()).exp().numpy();p=p/p.sum(axis=1,keepdims=True)
    require(np.isfinite(p).all(),'Nonfinite probabilities')
    aucs=[v for c in range(n_classes) if (v:=binary_auc(y==c,p[:,c])) is not None]
    eps=np.finfo(p.dtype).eps
    loss=-np.log(np.clip(p,eps,1-eps).astype(np.float64)[np.arange(len(y)),y]).mean()
    return {'auc':float(np.mean(aucs)) if aucs else float('nan'),
            'accuracy':float(np.mean(p.argmax(axis=1)==y)), 'log_loss':float(loss),
            'auc_classes_evaluable':len(aucs)}


def compact_tensor(tensor,shape=None):
    require(torch.is_tensor(tensor) and tensor.device.type=='cpu' and tensor.dtype==torch.float32,'Serving tensor dtype/device differs')
    require(not tensor.requires_grad and tensor.is_contiguous() and tensor.storage_offset()==0,'Serving tensor is a view or requires gradients')
    require(tensor.untyped_storage().nbytes()==tensor.numel()*tensor.element_size(),'Serving tensor retains oversized backing storage')
    require(torch.isfinite(tensor).all(),'Nonfinite serving state')
    if shape is not None: require(tuple(tensor.shape)==tuple(shape),'Serving tensor shape mismatch')
    return tensor.numel()*tensor.element_size()


def fingerprint(leaf_id,tokens,labels):
    h=hashlib.sha256(leaf_id.encode())
    for t in (tokens,labels):h.update(t.numpy().tobytes())
    return h.hexdigest()


def check_leaf(leaf,n_classes):
    require(set(vars(leaf))==LEAF_FIELDS,'Unexpected leaf attributes: possible retained preparation state')
    nbytes=compact_tensor(leaf.tokens)+compact_tensor(leaf.labels,(512,))
    require(leaf.tokens.ndim==2 and len(leaf.tokens)==512,'Leaf does not have512slots')
    y=leaf.labels.numpy();require(np.equal(y,np.floor(y)).all() and ((y>=0)&(y<n_classes)).all(),'Invalid fixed slot labels')
    return nbytes


def encoder_hash(encoder):
    require(set(vars(encoder))==ENCODER_FIELDS,'Unexpected encoder fields')
    require(not any(isinstance(v,(pd.DataFrame,pd.Series,torch.nn.Module)) for v in vars(encoder).values()),'Encoder retains data/model')
    return hashlib.sha256(pickle.dumps(encoder,protocol=5)).hexdigest()


def reconstruct_root(leaves,seed):
    keys=sorted(leaves);tokens=torch.cat([leaves[k].tokens for k in keys]);labels=torch.cat([leaves[k].labels for k in keys])
    lineage=[(k,j) for k in keys for j in range(512)]
    idx=np.arange(512) if len(keys)==1 else ordered_indices(labels.numpy(),512,seed)
    return tokens[idx].clone(),labels[idx].clone(),[lineage[j] for j in idx]


def audit_root_payload(payload,source_leaves,live,seed,n_classes,encoder_digest):
    require(set(payload)==ROOT_FIELDS and payload['format']=='tabdpt-calibration-kl-nested-shards-v1','Unexpected root payload fields/format')
    require(payload['n_classes']==n_classes and tuple(payload['levels'])==LEVELS and payload['merge_seed']==seed,'Root metadata differs')
    require(payload['guarantee']=='structural shard removal conditional on fixed nondeletable calibration','Unexpected root annotation')
    require(encoder_hash(payload['encoder'])==encoder_digest,'Root calibration encoder changed')
    require(len(payload['leaves'])==len(live),'Wrong retained leaf count')
    leaves={l.leaf_id:l for l in payload['leaves']};require(set(leaves)==set(live),'Wrong retained leaf identities')
    leaf_bytes=0;storages=[]
    for k,l in leaves.items():
        leaf_bytes+=check_leaf(l,n_classes);ref=source_leaves[k]
        require(l.rows_compiled==ref.rows_compiled and l.compile_seed==ref.compile_seed,'Leaf scalar provenance changed')
        require(torch.equal(l.tokens,ref.tokens) and torch.equal(l.labels,ref.labels),'Leaf changed across events/removal')
        storages.extend([l.tokens.untyped_storage().data_ptr(),l.labels.untyped_storage().data_ptr()])
    expected_tokens,expected_labels,lineage=reconstruct_root(leaves,seed)
    root_bytes=compact_tensor(payload['root_tokens'],expected_tokens.shape)+compact_tensor(payload['root_labels'],(512,))
    require(torch.equal(payload['root_tokens'],expected_tokens) and torch.equal(payload['root_labels'],expected_labels),'Independent root token/label reconstruction differs')
    require(payload['root_lineage']==lineage,'Root lineage differs')
    reverse=dict(reversed(list(leaves.items())))
    rt,rl,rr=reconstruct_root(reverse,seed)
    require(torch.equal(rt,expected_tokens) and torch.equal(rl,expected_labels) and rr==lineage,'Insertion order affects reconstruction')
    storages.extend([payload['root_tokens'].untyped_storage().data_ptr(),payload['root_labels'].untyped_storage().data_ptr()])
    require(len(storages)==len(set(storages)),'Root/leaf tensors share backing storage')
    return leaf_bytes,root_bytes,len(pickle.dumps(payload['encoder'],protocol=5)),lineage


def audit_union_payload(payload,source_leaves,live,n_classes,encoder_digest):
    require(set(payload)==UNION_FIELDS and payload['format']=='tabdpt-contiguous-leaf-union-v1','Unexpected union payload fields/format')
    require(payload['n_classes']==n_classes and encoder_hash(payload['encoder'])==encoder_digest,'Union calibration/class metadata differs')
    require(isinstance(payload['provenance'],dict) and set(payload['provenance'])=={'protocol_id','objective','condition_key'},'Union provenance has unexpected retained fields')
    def scalar_tree(x):
        if isinstance(x,dict):return all(isinstance(k,str) and scalar_tree(v) for k,v in x.items())
        if isinstance(x,(list,tuple)):return all(scalar_tree(v) for v in x)
        return x is None or isinstance(x,(str,int,float,bool))
    require(scalar_tree(payload['provenance']),'Union provenance contains retained tensors/objects')
    expected_tokens=torch.cat([source_leaves[k].tokens for k in sorted(live)])
    expected_labels=torch.cat([source_leaves[k].labels for k in sorted(live)])
    nbytes=compact_tensor(payload['tokens'],expected_tokens.shape)+compact_tensor(payload['labels'],expected_labels.shape)
    require(torch.equal(payload['tokens'],expected_tokens) and torch.equal(payload['labels'],expected_labels),'Union tokens/labels differ from surviving leaves')
    expected=[{'leaf_id':k,'start':j*512,'stop':(j+1)*512,'rows_compiled':source_leaves[k].rows_compiled,'compile_seed':source_leaves[k].compile_seed} for j,k in enumerate(sorted(live))]
    require(payload['shards']==expected,'Union shard metadata differs or retains removed shard')
    require(payload['tokens'].untyped_storage().data_ptr()!=payload['labels'].untyped_storage().data_ptr(),'Union arrays share storage')
    return nbytes,0,len(pickle.dumps(payload['encoder'],protocol=5))


def self_test():
    """Focused correctness/rejection fixtures; no model construction or data download."""
    from types import SimpleNamespace
    def rejected(fn):
        try: fn()
        except ValueError: return
        raise AssertionError('Invalid fixture was accepted')
    y=np.array([0,0,1,1]);p=np.array([[.8,.2],[.5,.5],[.5,.5],[.2,.8]],dtype=np.float32)
    m=metrics(np.log(p),y,2)
    require(abs(m['auc']-.875)<1e-15 and m['accuracy']==.75,'Independent metric tie fixture failed')
    require(binary_auc(np.array([1,1]),np.array([.1,.2])) is None,'Missing-class AUC fixture failed')
    idx=ordered_indices(np.array([2]*600),512,410000)
    require(len(np.unique(idx))==512,'Missing-class selection repeats rows')
    rejected(lambda:compact_tensor(torch.zeros(1024,4)[:512]))
    encoder=SimpleNamespace(**{k:None for k in ENCODER_FIELDS});eh=encoder_hash(encoder)
    leaves={}
    for j in range(3):
        leaves[f'batch-{j}']=SimpleNamespace(leaf_id=f'batch-{j}',tokens=torch.arange(1024,dtype=torch.float32).reshape(512,2).clone()+j,
            labels=torch.tensor(([j%2]*512),dtype=torch.float32),rows_compiled=600,compile_seed=410000+j)
    live=['batch-1','batch-2'];t,l,lineage=reconstruct_root({k:leaves[k] for k in live},41)
    payload={'format':'tabdpt-calibration-kl-nested-shards-v1','encoder':encoder,'n_classes':2,'levels':LEVELS,
        'merge_seed':41,'leaves':[leaves[k] for k in live],'root_tokens':t,'root_labels':l,'root_lineage':lineage,
        'guarantee':'structural shard removal conditional on fixed nondeletable calibration'}
    audit_root_payload(payload,leaves,live,41,2,eh)
    bad={**payload,'root_labels':1-l};rejected(lambda:audit_root_payload(bad,leaves,live,41,2,eh))
    rejected(lambda:audit_root_payload({**payload,'raw_train':np.zeros((600,2))},leaves,live,41,2,eh))
    rejected(lambda:audit_root_payload(payload,leaves,['batch-0','batch-2'],41,2,eh))
    print('CPU self-tests passed: tied binary AUC, missing-class AUC/selection, compact storage, label reconstruction, forbidden fields, removal identities.')


def frame_fingerprint(frame):
    schema=[]
    for column in frame.columns:
        series=frame[column];item={'name':str(column),'dtype':str(series.dtype)}
        if isinstance(series.dtype,pd.CategoricalDtype):
            item.update(categories=list(map(str,series.cat.categories)),ordered=series.cat.ordered)
        schema.append(item)
    h=hashlib.sha256(json.dumps(schema,sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(frame,index=True).to_numpy(dtype=np.uint64).tobytes())
    h.update(str(frame.shape).encode())
    return h.hexdigest()


def check_record_file(record,field,directory):
    return checked(record[field+'_file'],record[field+'_sha256'],directory)


def expected_grid(smoke):
    if smoke:return {('original','APSFailure',41,'classsorted'),('natural','students_dropout_and_academic_success',41,'grouped')}
    return {(cohort,name,seed,order) for cohort,names,orders in
        [('original',ORIGINAL,('iid','classsorted')),('natural',NATURAL,('grouped','groupediid'))]
        for name,seed,order in itertools.product(names,(41,42,43),orders)}


def validate_protocol(run):
    protocol=json.loads((run/'protocol.json').read_text());smoke=protocol['smoke']
    require(isinstance(smoke,bool),'Smoke marker must be boolean')
    body={k:v for k,v in protocol.items() if k!='protocol_id'}
    require(hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()[:16]==protocol['protocol_id'],'Protocol identity mismatch')
    expected=expected_grid(smoke)
    identities=[tuple(r[k] for k in ('cohort','dataset','seed','order')) for r in protocol['conditions']]
    require(len(identities)==len(expected) and set(identities)==expected,'Protocol cohort/grid is incomplete, duplicated or changed')
    require(protocol['expected_conditions']==len(expected) and protocol['expected_leaves']==4*len(expected) and protocol['expected_quality_rows']==40*len(expected),'Expected counts differ')
    require(protocol['steps']==(3 if smoke else 100) and protocol['test_cap']==(128 if smoke else 2000),'Wrong optimization/test scope')
    require(tuple(protocol['levels'])==LEVELS and tuple(protocol['objectives'])==OBJECTIVES and protocol['learning_rate']==.03 and protocol['kl_weight']==1,'Recipe differs')
    for file,digest in protocol['source_sha256'].items():
        checked(file,digest);checked(file,digest,run/'source_snapshot')
    for file,digest in protocol['original_source_files'].items(): checked(file,digest)
    checked(protocol['locked_protocol_file'],protocol['locked_protocol_sha256'])
    checkpoint=protocol['checkpoint'];checked(checkpoint['path'],checkpoint['sha256'])
    require(checkpoint['sha256']=='06680220fd66c4524051706b98c1c659a674d19d3a766cd0bb276505e99faccd','Wrong frozen backbone')
    return protocol


def audit_preparation(run,record,protocol):
    key=record['condition_key'];seed=record['seed'];name=record['dataset']
    require(key==f'{name}--s{seed}--{record["order"]}','Condition name differs')
    source=checked(record['source_cache'],record['source_cache_sha256'])
    require(source.resolve()==(CACHE/(name+'.pkl')).resolve(),'Unexpected raw source cache path')
    bundle=pickle.loads(source.read_bytes());n_classes=len(np.unique(bundle.y_train))
    require(bundle.name==name and record['n_classes']==n_classes,'Dataset/classes differ')
    cal,blocks,quarantine=recreate_partitions(bundle,record['cohort'],seed,record['order'])
    y=np.asarray(bundle.y_train);require(np.array_equal(np.unique(y[cal]),np.arange(n_classes)),'Calibration vocabulary differs')
    require(np.array_equal(np.sort(np.concatenate([cal,quarantine,*blocks])),np.arange(len(y))),'Partition coverage or disjointness differs')
    test=test_positions(bundle.y_test,protocol['test_cap'])
    expected={'calibration':cal,'quarantine':quarantine,'test':test}
    for j,block in enumerate(blocks):
        initial=ordered_indices(y[block],512,seed*10000+j)
        expected.update({f'shard_{j}':block,f'initial_{j}':initial,f'initial_global_{j}':block[initial]})
    with np.load(check_record_file(record,'preparation',run),allow_pickle=False) as data:
        require(set(data.files)==set(expected),'Unexpected preparation arrays')
        for k,v in expected.items(): require(data[k].dtype==np.int64 and np.array_equal(data[k],v),'Preparation positions differ: '+k)
    meta=json.loads(check_record_file(record,'preparation_metadata',run).read_text())
    for k in ('condition_key','cohort','dataset','seed','order','source_cache','source_cache_sha256'):
        require(meta[k]==record[k],'Preparation identity differs: '+k)
    require(meta['array_sha256']=={k:array_sha(v) for k,v in expected.items()},'Preparation array hashes differ')
    require(meta['training_labels_sha256']==array_sha(bundle.y_train) and meta['test_labels_sha256']==array_sha(bundle.y_test),'Preparation label hash differs')
    require(meta['raw_train_fingerprint']==frame_fingerprint(bundle.raw_X_train) and meta['raw_test_fingerprint']==frame_fingerprint(bundle.raw_X_test),'Raw frame identity differs')
    fixture=pickle.loads(check_record_file(record,'fixture',run).read_bytes())
    require(set(fixture)=={'raw_test_frame','y_test'},'Held-out fixture contains training data or unexpected fields')
    require(fixture['raw_test_frame'].equals(bundle.raw_X_test.iloc[test]) and np.array_equal(fixture['y_test'],np.asarray(bundle.y_test)[test]),'Held-out test fixture differs')
    require(record['n_test']==len(test),'Evaluated test count differs')
    prequential=pickle.loads(check_record_file(record,'prequential',run).read_bytes())
    require(set(prequential)=={0,1,2},'Prequential grid differs')
    for j,entry in prequential.items():
        require(set(entry)=={'raw_frame','y'},'Unexpected prequential fixture fields')
        require(entry['raw_frame'].equals(bundle.raw_X_train.iloc[blocks[j+1]]) and np.array_equal(entry['y'],y[blocks[j+1]]),'Prequential next-shard fixture differs')
    original=pickle.loads(checked(record['original_artifact'],record['original_artifact_sha256']).read_bytes())
    expected_path=ROOT/'results/review_revision'/('deployment_combined' if record['cohort']=='original' else 'deployment_natural_groups')/'artifacts'/f'{name}-{record["order"]}-{seed}.pkl'
    require(resolved(record['original_artifact']).resolve()==expected_path.resolve(),'Wrong historical source artifact')
    for leaf in original['leaves']:
        j=int(leaf.leaf_id.split('-')[-1]);require(j in (1,2,3),'Original source has unexpected leaves')
        require(np.array_equal(leaf.labels.numpy(),y[expected[f'initial_global_{j}']].astype(np.float32)),'Historical initialization labels differ')
    return bundle,expected,fixture,prequential,encoder_hash(original['encoder'])


def compare_metric(actual,expected,label):
    if not np.isfinite(expected):
        require(actual is None or (isinstance(actual,(float,np.floating)) and not np.isfinite(actual)),label+' should be unavailable')
        return 0.
    require(actual is not None and np.isfinite(actual),label+' is nonfinite')
    difference=abs(float(actual)-float(expected));tol=2e-7 if label.endswith('log_loss') else 1e-10
    require(difference<=tol,f'{label} differs: saved={actual}, independently recomputed={expected}')
    return difference


def row_key(row):
    return tuple(row[k] for k in ('condition_key','event','step','objective','representation','k'))


def audit_condition(run,record,protocol,prepared):
    bundle,arrays,fixture,prequential,encoder_digest=prepared
    key=record['condition_key'];n_classes=record['n_classes'];seed=record['seed']
    path=run/'conditions'/(key+'.json');condition=json.loads(path.read_text())
    for k,v in record.items(): require(condition[k]==v,'Completed condition preparation binding differs: '+k)
    require(condition['condition_complete'] is True and condition['protocol_id']==protocol['protocol_id'],'Condition is incomplete or differently identified')
    require(len(condition['leaf_records'])==4,'Condition leaf grid incomplete')
    require(condition['calibration_matches_original_encoder'] is True,'Calibration check did not pass')
    require(condition['calibration_state_source']=='original_saved_encoder' and condition['calibration_encoder_source']==record['original_artifact'] and condition['calibration_encoder_sha256']==encoder_digest,'Shared calibration state is not the bound original encoder')
    require(condition['calibration_refit_normalized_calibration_exact'] is True and condition['calibration_refit_used_for_scientific_state'] is False and condition['calibration_refit_excluded_from_update_cost'] is True,'Calibration reference/state scope differs')
    require(isinstance(condition['calibration_refit_serialization_equal'],bool) and np.isfinite(condition['calibration_refit_reference_seconds']) and condition['calibration_refit_reference_seconds']>=0,'Invalid calibration reference diagnostics')
    leaves={arm:{} for arm in OBJECTIVES}
    for j,lr in enumerate(condition['leaf_records']):
        lid=f'batch-{j}';require(lr['leaf_id']==lid and lr['leaf_index']==j,'Leaf event order differs')
        with np.load(check_record_file(lr,'initial',run),allow_pickle=False) as saved:
            require(set(saved.files)=={'local_positions','global_positions','tokens','labels'},'Initial fixture has unexpected fields')
            initial={k:saved[k].copy() for k in saved.files}
        require(np.array_equal(initial['local_positions'],arrays[f'initial_{j}']) and np.array_equal(initial['global_positions'],arrays[f'initial_global_{j}']),'Saved leaf initialization positions differ')
        require(initial['tokens'].dtype==np.float32 and np.isfinite(initial['tokens']).all() and initial['labels'].dtype==np.float32,'Invalid initialization values')
        expected_labels=np.asarray(bundle.y_train)[arrays[f'initial_global_{j}']].astype(np.float32)
        require(np.array_equal(initial['labels'],expected_labels),'Saved initialization labels differ from raw source')
        for arm,field in [('encoded_selected','selected_leaf'),('compiled_kl','compiled_leaf')]:
            leaf=pickle.loads(check_record_file(lr,field,run).read_bytes());check_leaf(leaf,n_classes)
            require(leaf.leaf_id==lid and leaf.compile_seed==seed*10000+j and leaf.rows_compiled==len(arrays[f'shard_{j}']),'Saved leaf provenance differs')
            require(np.array_equal(leaf.labels.numpy(),expected_labels),'Leaf fixed labels changed')
            leaves[arm][lid]=leaf
        selected=leaves['encoded_selected'][lid];compiled=leaves['compiled_kl'][lid]
        require(np.array_equal(selected.tokens.numpy(),initial['tokens']),'Encoded leaf differs from saved initial tokens')
        provenance=lr['provenance']
        expected_prov={'leaf_id':lid,'leaf_seed':seed*10000+j,'source_rows':len(arrays[f'shard_{j}']),
            'budget':512,'levels':list(LEVELS),'steps':protocol['steps'],'learning_rate':.03,'kl_weight':1.,
            'initial_indices_sha256':array_sha(arrays[f'initial_{j}']),
            'initial_tokens_sha256':array_sha(initial['tokens']),'actual_compiled_initial_tokens_sha256':array_sha(initial['tokens']),
            'initial_labels_sha256':array_sha(initial['labels']),
            'selected_fingerprint':fingerprint(lid,selected.tokens,selected.labels),'compiled_fingerprint':fingerprint(lid,compiled.tokens,compiled.labels),
            'encoder_calls_observed_in_compile':1,'same_labels_exact':True,'independent_encoded_initialization_exact':True,
            'compiled_observer_pool_released':True,'source_row_values_retained_in_serving_state':False}
        for k,v in expected_prov.items():require(provenance[k]==v,'Paired initialization provenance differs: '+k)
        stats=lr['construction']['encoded_selected']
        require(stats['teacher_seconds']==stats['optimize_seconds']==0 and stats['optimized'] is False and stats['shares_encoded_pool_with_compiled_arm'] is False,'Encoded baseline contains teacher/optimizer/shared work')
        require(abs(stats['construction_seconds']-stats['encoding_seconds']-stats['selection_and_copy_seconds'])<=1e-9,'Encoded construction times do not add up')
        for arm in OBJECTIVES:
            require(all(np.isfinite(v) and v>=0 for k,v in lr['construction'][arm].items() if k.endswith('_seconds')),'Nonfinite/negative leaf timings')
    expected_states=[f'arrival_{j}' for j in range(4)]+['delete_batch0']
    require([s['state_key'] for s in condition['states']]==expected_states,'State grid/order differs')
    report={'condition_key':key,'cohort':record['cohort'],'dataset':record['dataset'],'seed':seed,'order':record['order'],
        'condition_sha256':sha(path),'paired_leaves':4,'serving_artifacts':20,'quality_rows':40,'metric_scalars_checked':0,
        'max_auc_error':0.,'max_accuracy_error':0.,'max_log_loss_error':0.,'passed':True}
    allrows=[]
    for step,state in enumerate(condition['states']):
        event='arrival' if step<4 else 'delete_batch0';live=[f'batch-{j}' for j in (range(step+1) if step<4 else range(1,4))]
        require(state['step']==step and state['event']==event and state['live_leaf_ids']==live,'State event/live identities differ')
        require(set(state['artifacts'])==set(OBJECTIVES),'State objectives differ')
        with np.load(check_record_file(state,'prediction',run),allow_pickle=False) as saved:pred={k:saved[k].copy() for k in saved.files}
        with np.load(check_record_file(state,'probe',run),allow_pickle=False) as saved:probes={k:saved[k].copy() for k in saved.files}
        require(np.array_equal(pred['y_test'],fixture['y_test']),'Prediction label identity differs')
        if step<3:require(np.array_equal(pred['y_prequential'],prequential[step]['y']),'Prequential prediction labels differ')
        contexts=[('root',k,f'root{k}') for k in LEVELS]+[('full_union',512*len(live),'full_union')]
        expected_pred={'y_test'}|({ 'y_prequential'} if step<3 else set())
        expected_probes=set();rows=state['rows'];require(len(rows)==8,'State metric grid incomplete')
        rows_map={row_key(r):r for r in rows};require(len(rows_map)==8,'Duplicate state metric cells')
        lineages=[];paired_root_labels=[]
        for arm in OBJECTIVES:
            files=state['artifacts'][arm]
            root_path=check_record_file(files,'root',run);union_path=check_record_file(files,'union',run)
            root=pickle.loads(root_path.read_bytes());union=pickle.loads(union_path.read_bytes())
            require(union['provenance']=={'protocol_id':protocol['protocol_id'],'objective':arm,'condition_key':key},'Union condition/objective binding differs')
            rb=audit_root_payload(root,leaves[arm],live,seed,n_classes,encoder_digest)
            ub=audit_union_payload(union,leaves[arm],live,n_classes,encoder_digest)
            lineages.append(rb[3]);paired_root_labels.append(root['root_labels'])
            for representation,k,stem in contexts:
                full_stem=arm+'_'+stem;expected_probes.add(full_stem);expected_pred.add(full_stem+'_test_log_probs')
                require(full_stem in probes and probes[full_stem].shape==(min(32,len(fixture['y_test'])),n_classes) and np.isfinite(probes[full_stem]).all(),'Invalid held-out probe predictions')
                key_tuple=(key,event,step,arm,representation,k);require(key_tuple in rows_map,'Missing expected quality cell')
                row=rows_map[key_tuple]
                for name in ('protocol_id','condition_key','cohort','dataset','seed','order'):
                    expected_value=protocol['protocol_id'] if name=='protocol_id' else record[name]
                    require(row[name]==expected_value,'Quality row identity differs: '+name)
                require(row['state_key']==state['state_key'] and row['n_classes']==n_classes and row['n_test']==len(fixture['y_test']) and row['n_calibration']==512,'Row data scope differs')
                for prefix,labels in [('',fixture['y_test'])]+([('prequential_',prequential[step]['y'])] if step<3 else []):
                    suffix='prequential_log_probs' if prefix else 'test_log_probs';npkey=full_stem+'_'+suffix
                    expected_pred.add(npkey);computed=metrics(pred[npkey],labels,n_classes)
                    for metric,value in computed.items():
                        error=compare_metric(row[prefix+metric],value,prefix+metric);report['metric_scalars_checked']+=1
                        if metric in ('auc','accuracy','log_loss'):report['max_'+metric+'_error']=max(report['max_'+metric+'_error'],error)
                counts=rb[:3] if representation=='root' else ub
                for field,value in zip(('leaf_tensor_bytes','root_tensor_bytes','preprocessing_bytes'),counts):require(row[field]==value,'Retained state accounting differs: '+field)
                require(row['total_task_state_bytes']==sum(counts) and row['retained_raw_bytes']==0 and row['retained_source_positions_bytes']==0,'Total or raw retained state differs')
                artifact_path=root_path if representation=='root' else union_path
                require(row['serialized_artifact_bytes']==artifact_path.stat().st_size,'Serialized artifact accounting differs')
                token_dim=root['root_tokens'].shape[1]
                require(row['serving_context_rows']==k and row['serving_context_bytes']==k*(token_dim+1)*4,'Served context budget accounting differs')
                require(row['leaf_construction_seconds']==(condition['leaf_records'][step]['construction'][arm]['construction_seconds'] if step<4 else 0),'Wrong leaf cost attributed to event')
                require(np.isfinite(row['assembly_seconds']) and row['assembly_seconds']>=0 and abs(row['update_seconds']-row['leaf_construction_seconds']-row['assembly_seconds'])<1e-9,'Incomplete update cost identity')
            if step==0:require(np.array_equal(probes[arm+'_root512'],probes[arm+'_full_union']),'Single-leaf root/union probe identity differs')
        require(lineages[0]==lineages[1] and torch.equal(*paired_root_labels),'Paired root labels/lineages differ')
        require(state['layout_audit']['root_lineage']==[list(item) for item in lineages[0]] and state['layout_audit']['live_leaf_ids']==live,'Recorded layout lineage differs')
        require(set(pred)==expected_pred and set(probes)==expected_probes,'Unexpected/missing prediction arrays')
        allrows.extend(rows)
    require(condition['rows']==allrows,'Condition flattened ledger differs from state rows')
    return report,allrows


def run_audit(run,preparation_only=False):
    require(not torch.cuda.is_initialized(),'This auditor must remain CPU-only')
    protocol=validate_protocol(run);reports=[];allrows=[]
    if not preparation_only:
        completion=json.loads((run/'completion.json').read_text())
        require(completion['complete'] is True and completion['protocol_id']==protocol['protocol_id'],'Campaign completion is invalid')
        require(completion['conditions']==protocol['expected_conditions'] and completion['compiled_leaves']==protocol['expected_leaves'] and completion['quality_rows']==protocol['expected_quality_rows'],'Campaign completion counts differ')
        require(completion['results_sha256']==sha(run/'results.csv'),'Completed CSV hash changed')
        expected_files={r['condition_key']+'.json' for r in protocol['conditions']}
        require({p.name for p in (run/'conditions').glob('*.json')}==expected_files,'Unexpected/missing completed condition files')
        require(set(completion['conditions_sha256'])=={r['condition_key'] for r in protocol['conditions']},'Completion condition hash grid differs')
    for record in protocol['conditions']:
        prepared=audit_preparation(run,record,protocol)
        if preparation_only:
            reports.append({'condition_key':record['condition_key'],'passed':True,'source_cache_sha256':record['source_cache_sha256']})
        else:
            require(sha(run/'conditions'/(record['condition_key']+'.json'))==completion['conditions_sha256'][record['condition_key']],'Completed condition hash changed')
            report,rows=audit_condition(run,record,protocol,prepared)
            reports.append(report);allrows.extend(rows)
        print('AUDITED',len(reports),'/',protocol['expected_conditions'],record['condition_key'],flush=True)
        del prepared
    report={'version':'independent-encoded-selection-cpu-audit-v1','protocol_id':protocol['protocol_id'],
        'protocol_sha256':sha(run/'protocol.json'),'auditor_sha256':sha(__file__),'smoke':protocol['smoke'],
        'scope':'preparation_only' if preparation_only else 'complete_saved_artifacts_and_scores',
        'conditions':len(reports),'passed':True,'gpu_initialized':torch.cuda.is_initialized(),'records':reports,
        'independence':'No runner/adapter scoring or root construction imported; independent NumPy rank AUC, accuracy, log loss, class-deficit selector and partition reconstruction. CPU torch is used only for saved tensor checks and the declared FP32 exponential primitive.',
        'limitations':'Saved initial values/provenance are audited; actual encoder forward identity was observed by the fit runner. Fresh-process prediction parity and repeated serving/removal costs are a separate GPU audit.'}
    if not preparation_only:
        require(len(allrows)==protocol['expected_quality_rows'],'Audited quality count differs')
        expected={row_key(r):r for r in allrows};require(len(expected)==len(allrows),'Duplicate expected quality cells')
        ledger=pd.read_csv(run/'results.csv');require(len(ledger)==len(expected),'CSV quality count differs')
        observed=ledger.to_dict('records');require(len({row_key(r) for r in observed})==len(expected),'CSV contains duplicate cells')
        require({row_key(r) for r in observed}==set(expected),'CSV grid differs from condition records')
        max_csv_error=0.
        for row in observed:
            reference=expected[row_key(row)]
            for key,value in reference.items():
                actual=row[key]
                if value is None: require(pd.isna(actual),'CSV unexpectedly populates unavailable field')
                elif isinstance(value,(int,float)) and not isinstance(value,bool):
                    require(np.isfinite(actual) and abs(float(actual)-float(value))<=1e-10*max(1.,abs(value)),'CSV value differs: '+key)
                    max_csv_error=max(max_csv_error,abs(float(actual)-float(value)))
                else:require(actual==value,'CSV string/identity value differs: '+key)
        report.update(paired_leaves=4*len(reports),serving_artifacts=20*len(reports),quality_rows=len(allrows),
            metric_scalars_checked=sum(r['metric_scalars_checked'] for r in reports),
            max_auc_error=max(r['max_auc_error'] for r in reports),max_accuracy_error=max(r['max_accuracy_error'] for r in reports),
            max_log_loss_error=max(r['max_log_loss_error'] for r in reports),max_csv_roundtrip_error=max_csv_error,
            results_sha256=sha(run/'results.csv'),completion_sha256=sha(run/'completion.json'))
    require(not report['gpu_initialized'],'CPU audit initialized CUDA')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--preparation-only',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.self_test:self_test()
    if args.run_dir is None:
        require(args.self_test,'--run-dir is required unless only running --self-test')
        return
    run=args.run_dir.resolve()
    output=args.output or run/('independent_preparation_audit.json' if args.preparation_only else 'independent_cpu_audit.json')
    try:report=run_audit(run,args.preparation_only)
    except Exception as exc:
        failure={'passed':False,'error':str(exc),'auditor_sha256':sha(__file__),'gpu_initialized':torch.cuda.is_initialized()}
        failure_path=output.with_name(output.stem+'_failure.json')
        failure_path.write_text(json.dumps(failure,indent=2)+'\n')
        raise
    temporary=output.with_suffix(output.suffix+'.tmp');temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');temporary.replace(output)
    print('PASS',output)


if __name__=='__main__':main()
