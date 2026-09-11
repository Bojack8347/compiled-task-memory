"""CPU-only partitions for the four field-locked learned-merger candidates.

No fitting, dataset fetching, or test-label access occurs here. Natural-group
blocks are constructed partitions of real groups, not inferred client IDs or
chronological timestamps. Confirmation remains contingent on the frozen pilot.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT/'results/review_revision/learned_merge_confirmation_candidates.json'
LOCKED_MANIFEST_SHA256 = 'b646bf549d3f6a6ce83184e4ac3a65cdeceae994f10f97c2d056711e9952ff87'
DATASETS = ('SDSS17','churn','students_dropout_and_academic_success','online_shoppers_intention')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT/path


def position_sha256(indices):
    return sha_bytes(np.asarray(indices,dtype='<i8').tobytes())


def raw_frame_fingerprint(frame):
    """Exact cached-frame identity, including row index and categorical schema."""
    require(isinstance(frame,pd.DataFrame),'Aligned raw pandas DataFrames are required')
    schema=[]
    for column in frame.columns:
        series=frame[column]
        item={'name':str(column),'dtype':str(series.dtype)}
        if isinstance(series.dtype,pd.CategoricalDtype):
            item.update(categories=list(map(str,series.cat.categories)),ordered=series.cat.ordered)
        schema.append(item)
    h=hashlib.sha256(json.dumps(schema,sort_keys=True).encode())
    h.update(pd.util.hash_pandas_object(frame,index=True).to_numpy(dtype=np.uint64).tobytes())
    h.update(str(frame.shape).encode())
    return h.hexdigest()


def load_locked_candidates(manifest_path=MANIFEST):
    """Return the complete immutable candidate manifest after verifying its hash."""
    path=resolve(manifest_path);blob=path.read_bytes()
    require(sha_bytes(blob)==LOCKED_MANIFEST_SHA256,'Candidate manifest changed; do not silently revise the locked cohort')
    manifest=json.loads(blob)
    require(manifest['version']=='learned_merge_confirmation_candidates_v1','Unexpected candidate manifest version')
    require(tuple(manifest['candidate_order'])==DATASETS,'Locked candidate order differs')
    require(tuple(r['dataset'] for r in manifest['candidate_records'])==DATASETS,'Candidate records differ from locked order')
    return manifest


def _field_metadata(record):
    features=resolve(record['features_path']);description=resolve(record['description_path'])
    tree=ET.fromstring(features.read_bytes());found=[]
    for element in tree.iter():
        if element.tag.split('}')[-1]!='feature':
            continue
        fields={child.tag.split('}')[-1]:child.text for child in element}
        if fields.get('name')==record['group_field']:
            found.append(fields)
    require(len(found)==1,'Grouping field missing or duplicated in cached feature metadata')
    return {'field':record['group_field'],'openml_dataset_id':record['openml_dataset_id'],
        'features_path':str(features),'features_sha256':sha_bytes(features.read_bytes()),
        'description_path':str(description),'description_sha256':sha_bytes(description.read_bytes()),
        'feature_record':found[0],
        'interpretation':'Retained natural group field; block aggregation does not create actual clients or chronology.'}


def partition_for_dataset(bundle, record, seed, order):
    """Return (calibration_indices, blocks, quarantine_indices, provenance).

    Indices address the exact cached raw training frame. A seed first permutes
    the four locked block IDs. Grouped order uses those blocks intact. IID order
    then permutes the sorted identical retained pool using the same generator,
    and splits it at the correspondingly ordered grouped block sizes.
    """
    require(order in ('grouped','iid'),'order must be grouped or iid')
    require(isinstance(seed,(int,np.integer)) and not isinstance(seed,bool) and seed>=0,
            'seed must be a nonnegative integer')
    manifest=load_locked_candidates()
    locked=next((r for r in manifest['candidate_records'] if r['dataset']==record.get('dataset')),None)
    require(locked is not None and record==locked,'Record must equal the exact locked candidate record')
    source_path=resolve(record['cache_path']);blob=source_path.read_bytes()
    require(sha_bytes(blob)==record['cache_sha256'],'Pinned raw-frame cache changed')
    # Trusted local experiment cache, hash-checked before unpickling.
    reference=pickle.loads(blob)
    require(bundle.name==record['dataset'] and bundle.source==record['task_source'],'Bundle identity differs from candidate')
    fingerprints={}
    for attribute in ('raw_X_train','raw_X_test'):
        actual=raw_frame_fingerprint(getattr(bundle,attribute))
        expected=raw_frame_fingerprint(getattr(reference,attribute))
        require(actual==expected,'Raw frame or row alignment differs from pinned cache: '+attribute)
        fingerprints[attribute]=actual
    labels=np.asarray(bundle.y_train);reference_labels=np.asarray(reference.y_train)
    require(labels.dtype==reference_labels.dtype and np.array_equal(labels,reference_labels),
            'Training labels or their alignment differ from pinned cache')
    fingerprints['y_train']=sha_bytes(str(labels.dtype).encode()+labels.tobytes())
    n=len(bundle.raw_X_train)
    require(n==record['n_train'] and len(labels)==n and len(bundle.raw_X_test)==record['n_test'],
            'Cached train/test row count mismatch')
    vocabulary=np.unique(labels)
    require(len(vocabulary)==record['n_classes'] and 2<=len(vocabulary)<=10
            and np.array_equal(vocabulary,np.arange(len(vocabulary))), 'Global training class vocabulary differs')
    field=record['group_field']
    require(field in bundle.raw_X_train and field in bundle.raw_X_test,'Raw grouping field is absent')
    require(not bundle.raw_X_train[field].isna().any(),'The locked group field unexpectedly contains missing values')
    group_values=bundle.raw_X_train[field].astype(str).to_numpy()
    calibration_groups=set(record['calibration_groups'])
    reference_groups=[set(groups) for groups in record['leaf_groups']]
    all_groups=[calibration_groups]+reference_groups
    require(all(all_groups[i].isdisjoint(all_groups[j]) for i in range(5) for j in range(i)),
            'Natural group identities overlap calibration or different leaves')
    require(set().union(*all_groups)==set(group_values),'Natural group coverage differs from the manifest')
    calibration_candidates=np.flatnonzero(np.isin(group_values,list(calibration_groups)))
    require(len(calibration_candidates)==record['calibration_group_rows'],'Calibration group counts changed')
    calibration=np.sort(np.random.default_rng(2027).choice(calibration_candidates,512,replace=False))
    require(np.array_equal(calibration,np.asarray(record['calibration_positions'],dtype=np.int64))
            and position_sha256(calibration)==record['calibration_position_sha256'],
            'Calibration positions do not match the locked record')
    quarantine=np.setdiff1d(calibration_candidates,calibration)
    require(len(quarantine)==record['quarantined_calibration_group_rows'],'Calibration excess count changed')
    grouped=[np.flatnonzero(np.isin(group_values,list(groups))) for groups in reference_groups]
    require([len(block) for block in grouped]==record['leaf_rows'] and min(map(len,grouped))>=512,
            'Learning-block sizes changed or fall below512')
    require([position_sha256(block) for block in grouped]==record['leaf_position_sha256'],
            'Learning-block positions do not match locked hashes')
    coverage=[{str(c):int(count) for c,count in zip(*np.unique(labels[idx],return_counts=True))}
              for idx in [calibration]+grouped]
    require(coverage==record['class_counts_calibration_then_leaves'],'Training class feasibility changed')
    require(np.array_equal(np.unique(labels[calibration]),vocabulary),'Calibration no longer covers the global vocabulary')
    universe=np.concatenate([calibration,quarantine]+grouped)
    require(len(universe)==n and np.array_equal(np.sort(universe),np.arange(n)),
            'Partitions overlap or fail to cover the exact training rows')
    rng=np.random.default_rng(int(seed));block_order=rng.permutation(4)
    sizes=[len(grouped[i]) for i in block_order]
    pool=np.sort(np.concatenate(grouped))
    if order=='grouped':
        blocks=[grouped[i].copy() for i in block_order]
    else:
        shuffled=rng.permutation(pool)
        blocks=list(np.split(shuffled,np.cumsum(sizes)[:-1]))
    require([len(block) for block in blocks]==sizes and np.array_equal(np.sort(np.concatenate(blocks)),pool),
            'Output order changed the matched pool or block sizes')
    if order=='grouped':
        groups=[set(group_values[block]) for block in blocks]
        require(all(groups[i].isdisjoint(groups[j]) for i in range(4) for j in range(i)),
                'Grouped output divides a natural group between leaves')
    provenance={'version':'locked_natural_group_partition_v1','dataset':record['dataset'],
        'seed':int(seed),'order':order,'manifest_path':str(MANIFEST),'manifest_sha256':LOCKED_MANIFEST_SHA256,
        'source_cache_path':str(source_path),'source_cache_sha256':record['cache_sha256'],
        'raw_fingerprints':fingerprints,'field_metadata':_field_metadata(record),
        'class_vocabulary':vocabulary.tolist(),'calibration_positions_sha256':position_sha256(calibration),
        'calibration_rows':len(calibration),'quarantine_rows':len(quarantine),
        'quarantine_positions_sha256':position_sha256(quarantine),'retained_pool_positions_sha256':position_sha256(pool),
        'reference_block_order':block_order.tolist(),'reference_block_sizes':record['leaf_rows'],
        'block_sizes':sizes,'block_position_sha256':[position_sha256(block) for block in blocks],
        'grouped_reference_position_sha256':[record['leaf_position_sha256'][i] for i in block_order],
        'groups_intact_across_blocks':order=='grouped','test_labels_accessed':False,
        'test_rows_used_for_fitting':False,'fit_or_model_inference_performed':False,
        'test_scope':'Only raw test-frame identity is checked. No test labels are read and no train/test data are fitted.',
        'workload_scope':'Constructed arrival blocks of real groups; historical static exposure; no unseen-client or chronology claim.',
        'rng_rule':'default_rng(seed): first permutation(4); IID then permutation(sorted retained positions); split at grouped block sizes.'}
    return calibration,blocks,quarantine,provenance
