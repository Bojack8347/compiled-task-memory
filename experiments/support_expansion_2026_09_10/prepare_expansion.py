#!/usr/bin/env python3
"""Metadata selection and CPU fixtures for expanding the existing support study.

Reads official cached Parquet/XML/ARFF only. Does not read pickle or run models.
Existing eight-task sources, fixtures and fitted results are never modified.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time,xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'experiments/revision_mechanism_2026_09_09'))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from deployment_memory_revision import CalibrationEncoder,ordered_stratified_indices
from prepare_confirmation import export_encoder
from tabarena_suite import TABARENA_V01_TASK_IDS
BASE=ROOT/'results/review_revision/support_expansion'
META=ROOT/'results/review_revision/matched_context/da511c696d054bb4/protocol.json'
OLD=ROOT/'results/review_revision/failure_mechanism/prepared'
ENCODED=ROOT/'results/review_revision/encoded_selection/primary/protocol.json'
NS={'o':'http://openml.org/openml'}
SEEDS=[41,42,43]
ARMS={'original':(0.,'same'),'enrich01_sameinit':(.01,'same'),
      'enrich05_sameinit':(.05,'same'),'enrich05_newinit':(.05,'class_aware')}
EXPECTED_NEW=['bank-marketing','churn','coil2000_insurance_policies','credit_card_clients_default',
 'customer_satisfaction_in_airline','heloc','in_vehicle_coupon_recommendation','jm1',
 'kddcup09_appetency','online_shoppers_intention','polish_companies_bankruptcy','taiwanese_bankruptcy_prediction']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):
 a=np.ascontiguousarray(a)
 return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def save(p,**arrays):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 assert all(np.asarray(v).dtype.kind!='O' for v in arrays.values())
 tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,p)
def rel(p):return str(Path(p).relative_to(ROOT))
def sources():
 return [Path(__file__),ROOT/'deployment_memory_revision.py',ROOT/'frame_preprocessing.py',
  ROOT/'tabarena_suite.py',ROOT/'experiments/revision_mechanism_2026_09_09/prepare_confirmation.py',
  ROOT/'.venv/lib/python3.12/site-packages/tabdpt/utils.py']

def discover():
 names=json.loads(META.read_text())['datasets'];assert len(names)==35
 prior={r['dataset'] for r in json.loads(ENCODED.read_text())['conditions'] if r['cohort']=='original'}
 records=[]
 for task_id in TABARENA_V01_TASK_IDS:
  taskpath=ROOT/f'.cache/openml/org/openml/www/tasks/{task_id}/task.xml'
  task=ET.parse(taskpath).getroot();did=int(task.find('.//o:data_set_id',NS).text)
  directory=ROOT/f'.cache/openml/org/openml/www/datasets/{did}'
  descpath=directory/'description.xml';desc=ET.parse(descpath).getroot()
  name=desc.find('o:name',NS).text[:40].replace('/','_')
  if name not in names:continue
  target=task.find('.//o:target_feature',NS).text
  paths={'parquet':directory/f'dataset_{did}.pq','description':descpath,
         'features':directory/'features.xml','task':taskpath,'splits':taskpath.parent/'datasplits.arff'}
  records.append({'dataset':name,'dataset_id':did,'task_id':task_id,'target':target,
   'previous_eight':name in prior,'source_paths':{k:rel(p) for k,p in paths.items()},
   'source_sha256':{k:sha(p) for k,p in paths.items()}})
 assert len(records)==35 and set(r['dataset'] for r in records)==set(names)
 return sorted(records,key=lambda r:r['dataset'])

def raw_split(record,features=False):
 for key,path in record['source_paths'].items():assert sha(ROOT/path)==record['source_sha256'][key]
 target=record['target'];path=ROOT/record['source_paths']['parquet']
 table=pd.read_parquet(path,columns=None if features else [target])
 keep=table[target].notna().to_numpy();raw_positions=np.flatnonzero(keep)
 labels,classes=pd.factorize(table[target][keep]);labels=labels.astype(np.int64)
 position=np.full(len(keep),-1,dtype=np.int64);position[raw_positions]=np.arange(len(raw_positions))
 train_original=[];test_original=[]
 with (ROOT/record['source_paths']['splits']).open() as f:
  for line in f:
   if line.lower().startswith('@data'):break
  for row in csv.reader(f):
   if len(row)==4 and row[2]=='0' and row[3]=='0':
    (train_original if row[0]=='TRAIN' else test_original).append(int(row[1]))
 train_original=np.asarray(train_original,np.int64);test_original=np.asarray(test_original,np.int64)
 train=position[train_original];train=train[train>=0];test=position[test_original];test=test[test>=0]
 train_cap=np.arange(len(train),dtype=np.int64)
 if len(train)>16000:
  train_cap,_=train_test_split(train_cap,train_size=16000,stratify=labels[train],random_state=2027)
  train=train[train_cap]
 y=labels[train];test_y=labels[test]
 cal,pool=train_test_split(np.arange(len(train)),train_size=512,stratify=y,random_state=2027);cal=np.sort(cal)
 selected_test=np.arange(len(test),dtype=np.int64)
 if len(test)>2000:
  selected_test,_=train_test_split(selected_test,train_size=2000,stratify=test_y,random_state=4040)
  selected_test=np.sort(selected_test)
 result={'labels':y,'test_labels':test_y,'calibration':cal,'pool':pool,'selected_test':selected_test,
  'train_global_positions':raw_positions[train],'test_global_positions':raw_positions[test],
  'train_cap_indices':train_cap,'train_official_global_positions':train_original,
  'test_official_global_positions':test_original,'label_vocabulary':[str(v) for v in classes],
  'n_classes':len(classes),'raw_target_missing':int((~keep).sum())}
 if features:
  feature_tree=ET.parse(ROOT/record['source_paths']['features']).getroot()
  ignored=[]
  for node in feature_tree.findall('o:feature',NS):
   if any(node.find(f'o:{flag}',NS) is not None and node.find(f'o:{flag}',NS).text=='true'
          for flag in ['is_ignore','is_row_identifier']):ignored.append(node.find('o:name',NS).text)
  frame=table.drop(columns=[target,*ignored]).iloc[raw_positions].reset_index(drop=True)
  result.update(train_frame=frame.iloc[train].reset_index(drop=True),test_frame=frame.iloc[test].reset_index(drop=True),
                ignored_features=ignored,feature_names=list(frame.columns))
 return result

def partition(split,seed):
 y=split['labels'];pool=split['pool']
 arrival=pool[np.argsort(y[pool]+np.random.default_rng(seed).uniform(0,.5,len(pool)))]
 return np.array_split(arrival,4)

def inventory():
 records=discover()
 for record in records:
  split=raw_split(record);y=split['labels'];conditions=[]
  for seed in SEEDS:
   parts=partition(split,seed);counts=[np.bincount(y[p],minlength=split['n_classes']).tolist() for p in parts]
   sizes=[len(p) for p in parts];pure0=bool(np.all(y[parts[0]]==0))
   outgoing=max(0,sizes[0]-512) if pure0 else 0
   donors=int(np.sum(y[np.concatenate(parts[1:])]==1))
   wanted={str(frac):max(1,int(round(frac*sizes[0]))) for frac in [.01,.05]}
   actual={frac:min(n,outgoing,donors) for frac,n in wanted.items()}
   conditions.append({'seed':seed,'shard_sizes':sizes,'shard_class_counts':counts,'first_pure_zero':pure0,
    'mixed_leaves':sum(int(np.count_nonzero(c)>1) for c in counts),'eligible_outgoing':outgoing,
    'class_one_donors':donors,'requested_doses':wanted,'available_doses':actual})
  if split['n_classes']!=2:reason='multiclass_target'
  elif min(conditions[0]['shard_sizes'])<512:reason='insufficient_rows_for_four_distinct_512_slot_shards'
  elif not all(c['first_pure_zero'] for c in conditions):reason='first_shard_not_pure_class_zero'
  elif not all(c['available_doses']==c['requested_doses'] for c in conditions):reason='insufficient_outgoing_rows_or_donors_for_full_doses'
  else:reason='eligible'
  record.update(n_classes=split['n_classes'],n_train=len(y),n_test=len(split['test_labels']),
   n_evaluated_test=len(split['selected_test']),training_class_counts=np.bincount(y,minlength=split['n_classes']).tolist(),
   label_vocabulary=split['label_vocabulary'],eligible=reason=='eligible',reason=reason,conditions=conditions,
   train_global_positions_sha256=ah(split['train_global_positions']),test_selected_positions_sha256=ah(split['selected_test']),
   calibration_positions_sha256=ah(split['calibration']))
 new=[r['dataset'] for r in records if r['eligible'] and not r['previous_eight']]
 assert new==EXPECTED_NEW,new
 manifest={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'selection_basis':'source metadata, official training labels and fixed partition structure only; no model outcomes',
  'scope':'extension on benchmark-seen datasets; prospective six-task cohort remains separate',
  'main_35_protocol':rel(META),'main_35_protocol_sha256':sha(META),'old_8_protocol':rel(ENCODED),'old_8_protocol_sha256':sha(ENCODED),
  'total_datasets':35,'eligible_datasets':20,'additional_datasets':new,'previous_eight_count':8,'excluded_count':15,
  'records':records,'selection_rule':'Binary; each of four postcalibration shards >=512; pure class0 first shard; complete rounded1% and5% doses available outside512initializer. Original label orientation and official fold0 split unchanged.',
  'fixed_rules':{'train_cap':16000,'train_cap_seed':2027,'calibration':512,'calibration_seed':2027,'arrival_seeds':SEEDS,
   'test_cap':2000,'test_selection_seed':4040,'fold':0,'label_rule':'pd.factorize in complete nonmissing source order'},
  'source_sha256':{rel(p):sha(p) for p in sources()}}
 path=BASE/'eligibility_manifest.json'
 if path.exists():
  old=json.loads(path.read_text());assert {k:v for k,v in old.items() if k!='created_utc'}=={k:v for k,v in manifest.items() if k!='created_utc'}
  return old
 dump(path,manifest);return manifest

def source_fixture(record,split,seed,encoder):
 key=f"{record['dataset']}--s{seed}--classsorted";y=split['labels'];parts=partition(split,seed)
 normalized_calibration=encoder.normalized(split['train_frame'].iloc[split['calibration']])
 test_selected=split['selected_test'];test_features=encoder.normalized(split['test_frame'].iloc[test_selected])
 arrays={'normalized_test_features':test_features,'test_labels':split['test_labels'][test_selected],
  'test_positions':test_selected,'calibration_positions':split['calibration'],'calibration_labels':y[split['calibration']],
  'normalized_calibration_features':normalized_calibration,
  'calibration_global_positions':split['train_global_positions'][split['calibration']],
  'test_global_positions':split['test_global_positions'][test_selected],
  'train_global_positions':split['train_global_positions'],'train_cap_indices':split['train_cap_indices']}
 for i,p in enumerate(parts):
  idx=ordered_stratified_indices(y[p],512,seed*10000+i)
  arrays.update({f'shard_{i}_features':encoder.normalized(split['train_frame'].iloc[p]),f'shard_{i}_labels':y[p],f'shard_{i}_positions':p,
   f'shard_{i}_global_positions':split['train_global_positions'][p],f'initial_{i}_indices':idx})
 assert len(np.unique(np.concatenate([arrays[f'shard_{i}_positions'] for i in range(4)])))==len(y)-512
 assert not np.intersect1d(np.concatenate([arrays[f'shard_{i}_global_positions'] for i in range(4)]),arrays['test_global_positions']).size
 assert not np.intersect1d(np.concatenate([arrays[f'shard_{i}_positions'] for i in range(4)]),arrays['calibration_positions']).size
 return key,arrays

def arms_for(record,seed,key,f):
 dest=BASE/'prepared'/key;save(dest/'source.npz',**f)
 n=len(f['shard_0_labels']);compile_seed=seed*10000;initial=f['initial_0_indices']
 assert len(np.unique(initial))==512 and np.all(f['shard_0_labels']==0)
 rng=np.random.default_rng(compile_seed+23001)
 outgoing=rng.permutation(np.setdiff1d(np.arange(n),initial))
 donors=np.asarray([(i,int(j)) for i in range(1,4) for j in np.flatnonzero(f[f'shard_{i}_labels']==1)],np.int64)
 donors=donors[rng.permutation(len(donors))]
 oldpos=np.concatenate([f[f'shard_{i}_positions'] for i in range(4)])
 oldx=np.concatenate([f[f'shard_{i}_features'] for i in range(4)])
 oldy=np.concatenate([f[f'shard_{i}_labels'] for i in range(4)])
 meta={}
 for tag,(fraction,policy) in ARMS.items():
  q=0 if fraction==0 else min(max(1,int(round(fraction*n))),len(outgoing),len(donors))
  assert q==(0 if fraction==0 else max(1,int(round(fraction*n))))
  replace=outgoing[:q];taken=donors[:q];features=[f[f'shard_{i}_features'].copy() for i in range(4)]
  labels=[f[f'shard_{i}_labels'].copy() for i in range(4)];positions=[f[f'shard_{i}_positions'].copy() for i in range(4)]
  for j,(i,k) in zip(replace,taken):
   for arrays in [features,labels,positions]:arrays[0][j],arrays[i][k]=arrays[i][k].copy(),arrays[0][j].copy()
  after=np.concatenate(positions)
  assert np.array_equal(np.sort(after),np.sort(oldpos))
  assert np.array_equal(np.concatenate(features)[np.argsort(after)],oldx[np.argsort(oldpos)])
  assert np.array_equal(np.concatenate(labels)[np.argsort(after)],oldy[np.argsort(oldpos)])
  assert np.array_equal(features[0][initial],f['shard_0_features'][initial])
  assert np.array_equal(labels[0][initial],f['shard_0_labels'][initial])
  assert np.array_equal(positions[0][initial],f['shard_0_positions'][initial])
  idx=initial.copy() if policy=='same' else ordered_stratified_indices(labels[0],512,compile_seed)
  a={'features':features[0],'labels':labels[0],'positions':positions[0],'initial_indices':idx,
   'initial_labels':labels[0][idx].astype(np.float32),'original_initial_indices':initial,
   'original_initial_labels':f['shard_0_labels'][initial].astype(np.float32),
   'replaced_first_positions':replace,'donor_shard_and_local_positions':taken.reshape(-1,2),
   'outgoing_global_positions':f['shard_0_positions'][replace],
   'incoming_global_positions':positions[0][replace],
   'outgoing_raw_global_positions':f['train_global_positions'][f['shard_0_positions'][replace]],
   'incoming_raw_global_positions':f['train_global_positions'][positions[0][replace]],
   'outgoing_features':f['shard_0_features'][replace],'outgoing_labels':f['shard_0_labels'][replace]}
  for i in range(1,4):a[f'counterfactual_shard_{i}_positions']=positions[i]
  save(dest/(tag+'.npz'),**a)
  with np.load(dest/(tag+'.npz'),allow_pickle=False) as z:assert all(np.array_equal(z[k],v) for k,v in a.items())
  meta[tag]={'file':tag+'.npz','sha256':sha(dest/(tag+'.npz')),'fraction_requested':fraction,'swapped_rows':q,
   'fraction_actual':q/n,'initialization':policy,'class_counts':np.bincount(labels[0],minlength=2).tolist(),
   'initial_class_counts':np.bincount(a['initial_labels'].astype(int),minlength=2).tolist(),
   'pool_features_sha256':ah(features[0]),'pool_labels_sha256':ah(labels[0]),
   'original_initializer_unchanged':True,'full_records_preserved':True}
 assert meta['enrich05_sameinit']['pool_features_sha256']==meta['enrich05_newinit']['pool_features_sha256']
 with np.load(dest/'enrich01_sameinit.npz',allow_pickle=False) as x,np.load(dest/'enrich05_sameinit.npz',allow_pickle=False) as y:
  for field in ['replaced_first_positions','donor_shard_and_local_positions']:
   assert np.array_equal(x[field],y[field][:len(x[field])])
 result={'dataset':record['dataset'],'seed':seed,'condition_key':key,'eligible':True,'class_counts':record['training_class_counts'],
  'source_metadata':record,'source_file':'source.npz','source_sha256':sha(dest/'source.npz'),
  'arms':meta,'swaps':{tag:m['swapped_rows'] for tag,m in meta.items()},
  'compile_seed':compile_seed,'swap_rng_seed':compile_seed+23001,'n_first':n,
  'calibration_state':{'json':rel(BASE/'calibration_state'/(record['dataset']+'.json')),
   'npz':rel(BASE/'calibration_state'/(record['dataset']+'.npz'))},
  'position_semantics':{'calibration_positions':'indices into capped official training table',
   'shard_positions':'indices into capped official training table','test_positions':'indices into official held-out test table',
   'outgoing_global_positions':'legacy naming: capped training-table indices','incoming_global_positions':'legacy naming: capped training-table indices',
   'raw_global_positions':'positions in original Parquet source; unambiguous across train/test'},
  'checks':{'nested_doses':True,'numeric_readback_exact':True,'original_initializer_preserved':True,
   'all_four_shard_record_multiset_preserved':True,'train_calibration_test_disjoint':True}}
 dump(dest/'preparation.json',result);print('PREPARED '+key,flush=True);return result

def compatibility(record,split,encoder):
 checks=[]
 for seed in SEEDS:
  key,arrays=source_fixture(record,split,seed,encoder);oldpath=OLD/(key+'.npz')
  with np.load(oldpath,allow_pickle=False) as old:
   fields=['normalized_test_features','test_labels','test_positions','calibration_positions']
   fields += [f'shard_{i}_{suffix}' for i in range(4) for suffix in ['features','labels','positions']]
   fields += [f'initial_{i}_indices' for i in range(4)]
   for field in fields:
    if not np.array_equal(arrays[field],old[field]):
     raise AssertionError(('old8 compatibility mismatch',key,field,arrays[field].shape,old[field].shape))
  checks.append({'condition_key':key,'old_fixture':rel(oldpath),'old_fixture_sha256':sha(oldpath),'exact_fields':fields})
 print('OLD8 COMPATIBLE '+record['dataset'],flush=True);return checks

def main():
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['inventory','prepare']);args=parser.parse_args()
 manifest=inventory()
 print('ELIGIBILITY 20/35; new12; old8; excluded15',flush=True)
 if args.stage=='inventory':return
 protocol={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  'eligibility_manifest_sha256':sha(BASE/'eligibility_manifest.json'),
  'eligibility_manifest':'results/review_revision/support_expansion/eligibility_manifest.json',
  'raw_source_sha256':{path:r['source_sha256'][kind] for r in manifest['records'] for kind,path in r['source_paths'].items()},
  'source_sha256':{rel(p):sha(p) for p in sources()},'arms':ARMS,'seeds':SEEDS,
  'scope':'Only newly eligible benchmark-seen datasets prepared; old8 compatibility checked without training.',
  'runtime_stub':{'max_features':128,'clip_sigma':8.0}}
 path=BASE/'preparation_protocol.json'
 if path.exists():
  prior=json.loads(path.read_text())
  assert {k:v for k,v in prior.items() if k!='created_utc'}==json.loads(json.dumps({k:v for k,v in protocol.items() if k!='created_utc'}))
 else:
  dump(path,protocol)
  for p in sources():
   d=BASE/'preparation_sources'/p.relative_to(ROOT);d.parent.mkdir(parents=True,exist_ok=True);d.write_bytes(p.read_bytes())
 records=[];old_checks=[];stub=SimpleNamespace(max_features=128,model=SimpleNamespace(clip_sigma=8.0))
 for record in manifest['records']:
  if not record['eligible']:continue
  split=raw_split(record,features=True)
  encoder=CalibrationEncoder.fit(split['train_frame'].iloc[split['calibration']],stub)
  if record['previous_eight']:
   old_checks.extend(compatibility(record,split,encoder));continue
  export_encoder(encoder,BASE/'calibration_state'/record['dataset'])
  save(BASE/'splits'/(record['dataset']+'.npz'),
   train_global_positions=split['train_global_positions'],test_global_positions=split['test_global_positions'],
   train_cap_indices=split['train_cap_indices'],train_official_global_positions=split['train_official_global_positions'],
   test_official_global_positions=split['test_official_global_positions'],train_labels=split['labels'],test_labels=split['test_labels'],
   selected_test=split['selected_test'],calibration=split['calibration'],pool=split['pool'])
  dump(BASE/'splits'/(record['dataset']+'.json'),{**record,'ignored_features':split['ignored_features'],
   'feature_names':split['feature_names'],'raw_target_missing':split['raw_target_missing']})
  for seed in SEEDS:
   key,arrays=source_fixture(record,split,seed,encoder);records.append(arms_for(record,seed,key,arrays))
 assert len(records)==36 and len(old_checks)==24
 for p,digest in protocol['source_sha256'].items():assert sha(ROOT/p)==digest
 dump(BASE/'old_eight_compatibility.json',{'passed':True,'conditions':24,'exact_array_comparisons':sum(len(r['exact_fields']) for r in old_checks),'records':old_checks})
 dump(BASE/'prepared/completion.json',{'complete':True,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  'records':records,'conditions':36,'datasets':EXPECTED_NEW,'arms':list(ARMS),
  'eligibility_manifest_sha256':sha(BASE/'eligibility_manifest.json'),'preparation_protocol_sha256':sha(path),
  'old_eight_compatibility_sha256':sha(BASE/'old_eight_compatibility.json'),
  'fixtures':{r['condition_key']:{'source_npz_sha256':r['source_sha256'],
   'preparation_json_sha256':sha(BASE/'prepared'/r['condition_key']/'preparation.json'),
   'arms':{tag:m['sha256'] for tag,m in r['arms'].items()}} for r in records},
  'source_sha256':protocol['source_sha256'],'model_predictions_computed':False})
 print('COMPLETE 36 conditions,144 arm fixtures; old24 exactcompatibility',flush=True)

if __name__=='__main__':main()
