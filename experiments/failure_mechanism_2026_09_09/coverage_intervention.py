#!/usr/bin/env python3
"""Controlled, training-only first-shard support swaps. Prepare is CPU/NPZ only."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
BASE=ROOT/'results/review_revision/failure_mechanism';PREP=BASE/'prepared'
OUT=BASE/'coverage_intervention';OLD=ROOT/'results/review_revision/encoded_selection/primary'
DOC=ROOT/'experiments/failure_mechanism_2026_09_09/coverage_intervention_protocol.md'
ARMS={'original':(0.,'same'),'enrich01_sameinit':(.01,'same'),
      'enrich05_sameinit':(.05,'same'),'enrich05_newinit':(.05,'class_aware')}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ah(a):
 a=np.ascontiguousarray(a);return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
def dump(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(temp,p)
def save(p,**arrays):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp.npz');np.savez_compressed(temp,**arrays);os.replace(temp,p)
def ordered_indices(y,k,seed):
 # Independent literal implementation of the locked proportional-deficit selector.
 y=np.asarray(y,dtype=np.int64);rng=np.random.default_rng(seed);cls,cnt=np.unique(y,return_counts=True)
 bags=[rng.permutation(np.flatnonzero(y==c)) for c in cls];used=np.zeros(len(cls),int);out=[]
 for j in range(min(k,len(y))):
  if j<len(cls):c=j
  else:c=int(np.argmax(np.where(used<cnt,(j+1)*cnt/cnt.sum()-used,-np.inf)))
  out.append(bags[c][used[c]]);used[c]+=1
 return np.resize(np.asarray(out,np.int64),k)
def records():
 old=json.loads((OLD/'protocol.json').read_text());r=[c for c in old['conditions'] if c['cohort']=='original' and c['order']=='classsorted'];r=sorted(r,key=lambda x:x['condition_key'])
 assert len(r)==24 and len({c['dataset'] for c in r})==8;return r

def source_paths():return [Path(__file__),DOC,ROOT/'benchmark_failure_mechanism.py',ROOT/'deployment_memory_revision.py',ROOT/'latent_context_runtime.py',ROOT/'encoded_selection_revision.py']
def prepare_condition(r):
 key=r['condition_key'];jf=PREP/(key+'.json');meta=json.loads(jf.read_text());src=PREP/meta['fixture_file'];assert sha(src)==meta['fixture_sha256']
 with np.load(src,allow_pickle=False) as z:f={k:v.copy() for k,v in z.items()}
 compile_seed=int(r['seed'])*10000;n=len(f['shard_0_labels']);idx=f['initial_0_indices'];assert len(np.unique(idx))==512 and np.all(f['shard_0_labels']==0)
 assert np.array_equal(idx,ordered_indices(f['shard_0_labels'],512,compile_seed))
 assert np.array_equal(f['shard_0_positions'][idx],f['initial_0_global_positions'])
 original_positions=np.concatenate([f[f'shard_{i}_positions'] for i in range(4)]);assert len(np.unique(original_positions))==len(original_positions)
 assert not np.intersect1d(original_positions,f['calibration_positions']).size
 # Test positions index a separate table and are deliberately never used as training indices.
 rng=np.random.default_rng(compile_seed+23001);eligible=np.setdiff1d(np.flatnonzero(f['shard_0_labels']==0),idx);eligible=rng.permutation(eligible)
 donor=np.asarray([(i,int(j)) for i in range(1,4) for j in np.flatnonzero(f[f'shard_{i}_labels']==1)],dtype=np.int64);donor=donor[rng.permutation(len(donor))]
 qs={fraction:min(max(1,int(round(fraction*n))),len(eligible),len(donor)) for fraction in [.01,.05]};assert 0<qs[.01]<qs[.05]
 dest=OUT/'prepared'/key;dest.mkdir(parents=True,exist_ok=True);arm_meta={}
 for arm,(fraction,init_policy) in ARMS.items():
  q=0 if fraction==0 else qs[fraction];replace=eligible[:q];taken=donor[:q]
  features=[f[f'shard_{i}_features'].copy() for i in range(4)];labels=[f[f'shard_{i}_labels'].copy() for i in range(4)];positions=[f[f'shard_{i}_positions'].copy() for i in range(4)]
  for outpos,(di,dj) in zip(replace,taken):
   for arrays in [features,labels,positions]:arrays[0][outpos],arrays[di][dj]=arrays[di][dj].copy(),arrays[0][outpos].copy()
  after=np.concatenate(positions);assert np.array_equal(np.sort(after),np.sort(original_positions))
  # A global-position sort checks preservation of both labels and feature vectors.
  for before,changed in [([f[f'shard_{i}_labels'] for i in range(4)],labels),([f[f'shard_{i}_features'] for i in range(4)],features)]:
   assert np.array_equal(np.concatenate(before)[np.argsort(original_positions)],np.concatenate(changed)[np.argsort(after)])
  assert [len(x) for x in positions]==[len(f[f'shard_{i}_positions']) for i in range(4)]
  assert np.array_equal(features[0][idx],f['shard_0_features'][idx]);assert np.array_equal(labels[0][idx],f['initial_0_labels'])
  assert np.array_equal(positions[0][idx],f['initial_0_global_positions'])
  init_idx=idx.copy() if init_policy=='same' else ordered_indices(labels[0],512,compile_seed)
  untouched=np.setdiff1d(np.arange(n),replace);assert np.array_equal(features[0][untouched],f['shard_0_features'][untouched])
  a={'features':features[0],'labels':labels[0],'positions':positions[0],'initial_indices':init_idx,'initial_labels':labels[0][init_idx].astype(np.float32),
     'original_initial_indices':idx,'original_initial_tokens':f['initial_0_tokens'],'original_initial_labels':f['initial_0_labels'],
     'replaced_first_positions':replace,'donor_shard_and_local_positions':taken.reshape(-1,2),
     'outgoing_global_positions':f['shard_0_positions'][replace],
     'incoming_global_positions':positions[0][replace],
     'outgoing_features':f['shard_0_features'][replace],
     'outgoing_labels':f['shard_0_labels'][replace]}
  for i in range(1,4):a[f'counterfactual_shard_{i}_positions']=positions[i]
  save(dest/(arm+'.npz'),**a)
  arm_meta[arm]={'fraction_requested':fraction,'swapped_rows':q,'fraction_actual':q/n,'initialization':init_policy,'n_first':n,
    'class_counts':np.bincount(labels[0],minlength=2).tolist(),'initial_class_counts':np.bincount(a['initial_labels'].astype(int),minlength=2).tolist(),
    'source_npz_sha256':sha(src),'array_sha256':sha(dest/(arm+'.npz')),'pool_features_sha256':ah(features[0]),'pool_labels_sha256':ah(labels[0]),
    'original_initial_members_unchanged':True,'full_training_pool_records_preserved':True,'all_shard_sizes_preserved':True,'first_pool_order_outside_swaps_unchanged':True}
 assert arm_meta['enrich05_sameinit']['pool_features_sha256']==arm_meta['enrich05_newinit']['pool_features_sha256']
 with np.load(dest/'enrich01_sameinit.npz',allow_pickle=False) as z1,np.load(dest/'enrich05_sameinit.npz',allow_pickle=False) as z5:
  for field in ['replaced_first_positions','donor_shard_and_local_positions']:
   assert np.array_equal(z1[field],z5[field][:len(z1[field])])
 result={'condition_key':key,'dataset':r['dataset'],'seed':r['seed'],'compile_seed':compile_seed,'swap_rng_seed':compile_seed+23001,
  'source_fixture_sha256':sha(src),'source_metadata_sha256':sha(jf),'available_class1':len(donor),'eligible_class0_noninitial':len(eligible),
  'nested_swaps_exact':True,'arms':arm_meta,'test_values_used_for_preparation':False}
 dump(dest/'preparation.json',result);return result

def lock(rs,prepared):
 old=json.loads((OLD/'protocol.json').read_text());p={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'conditions':rs,'arms':ARMS,'steps':100,'checkpoints':[0,25,100],
  'objective':'CE + KL(local_OOF_teacher || student), equal weights','learning_rate':.03,'prefixes':[128,256,512],'smoke':{'condition':'APSFailure--s41--classsorted','steps':3,'checkpoints':[0,1,3]},
  'source_sha256':{str(f.relative_to(ROOT)):sha(f) for f in source_paths()},'checkpoint':old['checkpoint'],'parent_protocol_sha256':sha(OLD/'protocol.json'),
  'parent_results_sha256':sha(OLD/'results.csv'),'parent_first_prediction_sha256':{r['condition_key']:sha(OLD/'predictions'/r['condition_key']/'arrival_0.npz') for r in rs},'prepared':{r['condition_key']:{'preparation_sha256':sha(OUT/'prepared'/r['condition_key']/'preparation.json'),'arms':{a:v['array_sha256'] for a,v in r['arms'].items()}} for r in prepared},
  'scope':'exploratory offline class-support intervention on inspected tasks; no test-based arm selection; not a future-access deployment policy'}
 file=OUT/'protocol.json'
 if file.exists():
  prior=json.loads(file.read_text())
  for k in p:
   if k!='created_utc':assert prior[k]==json.loads(json.dumps(p[k])),('protocol mutation',k)
  return prior
 for f in source_paths():
  to=OUT/'source_snapshot'/f.relative_to(ROOT);to.parent.mkdir(parents=True,exist_ok=True);to.write_bytes(f.read_bytes())
 dump(file,p);return p

def teacher_stats(teacher,y):
 import torch
 p=teacher.exp();t=.5*(torch.nn.functional.one_hot(y.long(),2).float()+p)
 result={'fixed_across_optimization_steps':True,'mean_correct_probability':float(p.gather(1,y.long()[:,None]).mean()),
  'mean_positive_probability':float(p[:,1].mean()),'mean_entropy':float(-(p*teacher).sum(1).mean()),'mean_mixed_target_correct_probability':float(t.gather(1,y.long()[:,None]).mean()),
  'mean_mixed_target_positive_probability':float(t[:,1].mean()),'class_counts':torch.bincount(y.long(),minlength=2).cpu().tolist()}
 for c in [0,1]:
  use=y==c;result[f'class{c}']={'n':int(use.sum()),'mean_positive_probability':float(p[use,1].mean()) if use.any() else None,'mean_correct_probability':float(p[use,c].mean()) if use.any() else None,'mean_mixed_target_positive_probability':float(t[use,1].mean()) if use.any() else None}
 return result

def fit_condition(runtime,r,protocol,run,smoke):
 import torch
 import benchmark_failure_mechanism as b
 from deployment_memory_revision import ordered_stratified_indices
 key=r['condition_key'];dest=run/'fits'/key;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'completion.json').exists():
  done=json.loads((dest/'completion.json').read_text())
  for name,digest in done['files'].items():assert sha(dest/name)==digest
  print('RESUME '+key,flush=True);return done
 steps=3 if smoke else 100;checks=[0,1,3] if smoke else [0,25,100];seed=int(r['seed'])*10000
 prep_meta=json.loads((OUT/'prepared'/key/'preparation.json').read_text());assert sha(PREP/(key+'.npz'))==prep_meta['source_fixture_sha256'];assert sha(PREP/(key+'.json'))==prep_meta['source_metadata_sha256']
 with np.load(PREP/(key+'.npz'),allow_pickle=False) as z:test_y=z['test_labels'].copy();test_features=z['normalized_test_features'].copy()
 test=runtime.encode_rows(torch.from_numpy(test_features).to(runtime.device));n=None;samples=None;prefix=None;teacher5=None;pool5=None;out=[];fresh_original=None
 with np.load(OLD/'predictions'/key/'arrival_0.npz',allow_pickle=False) as z:old_encoded=z['encoded_selected_root512_test_log_probs'].copy();old_compiled=z['compiled_kl_root512_test_log_probs'].copy()
 for arm,(fraction,init_policy) in ARMS.items():
  path=OUT/'prepared'/key/(arm+'.npz');assert sha(path)==protocol['prepared'][key]['arms'][arm]
  with np.load(path,allow_pickle=False) as z:a={k:v.copy() for k,v in z.items()}
  if n is None:n=len(a['labels']);samples,prefix=b.schedule(seed,n,steps)
  assert n==len(a['labels']);pool=runtime.encode_rows(torch.from_numpy(a['features']).to(runtime.device));y=torch.from_numpy(a['labels'].astype(np.float32)).to(runtime.device)
  original_indices=torch.from_numpy(a['original_initial_indices']).to(runtime.device)
  assert np.array_equal(pool[original_indices].cpu().numpy(),a['original_initial_tokens'])
  init_index=torch.from_numpy(a['initial_indices']).to(runtime.device);initial=pool[init_index].clone();labels=y[init_index].clone()
  assert np.array_equal(labels.cpu().numpy(),a['initial_labels'])
  if init_policy=='same':assert np.array_equal(initial.cpu().numpy(),a['original_initial_tokens']) and np.array_equal(labels.cpu().numpy(),a['original_initial_labels'])
  else:assert np.array_equal(a['initial_indices'],np.resize(ordered_stratified_indices(a['labels'],min(512,n),seed),512))
  teacher,halves=b.teacher_for(runtime,pool,y,seed);tm=teacher_stats(teacher,y)
  if arm=='enrich05_sameinit':teacher5=teacher.cpu().numpy().copy();pool5=pool.cpu().numpy().copy()
  if arm=='enrich05_newinit':assert np.array_equal(teacher.cpu().numpy(),teacher5) and np.array_equal(pool.cpu().numpy(),pool5)
  t0=runtime.forward_tokens(initial,labels,test,2).cpu().numpy();l0=runtime.forward_tokens(initial,labels,pool,2).cpu().numpy()
  initial_error=float(np.max(np.abs(t0-old_encoded))) if init_policy=='same' else None
  if init_policy=='same':assert initial_error==0,(key,arm,initial_error)
  slots=torch.nn.Parameter(initial.detach().clone().float());optimizer=torch.optim.Adam([slots],lr=.03);sched=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=.0015)
  versions=[p._version for p in runtime.model.parameters()];history=[{'step':0,'test':b.metrics(t0,test_y),'local_train':b.metrics(l0,a['labels']),'geometry':b.geom(slots,initial),'teacher':tm}];test_lps=[t0];local_lps=[l0];losses=[];start=time.perf_counter()
  for step in range(steps):
   query=torch.from_numpy(samples[step]).to(runtime.device);k=int(prefix[step]);lp=runtime.forward_tokens(slots[:k],labels[:k],pool[query],2,enable_grad=True)
   ce=torch.nn.functional.nll_loss(lp,y[query].long());t=teacher[query];kl=(t.exp()*(t-lp)).sum(-1).mean();loss=ce+kl
   optimizer.zero_grad(set_to_none=True);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_([slots],1.));lr=float(optimizer.param_groups[0]['lr']);optimizer.step();sched.step()
   losses.append({'step':step+1,'ce_before_update':float(ce.detach()),'kl_before_update':float(kl.detach()),'total_loss_before_update':float(loss.detach()),'prefix':k,'preclip_gradient_norm':gn,'learning_rate':lr})
   if step+1 in checks:
    tlp=runtime.forward_tokens(slots.detach(),labels,test,2).cpu().numpy();llp=runtime.forward_tokens(slots.detach(),labels,pool,2).cpu().numpy();test_lps.append(tlp);local_lps.append(llp)
    history.append({'step':step+1,'test':b.metrics(tlp,test_y),'local_train':b.metrics(llp,a['labels']),'geometry':b.geom(slots,initial),'teacher':tm})
  assert versions==[p._version for p in runtime.model.parameters()] and all(not p.requires_grad for p in runtime.model.parameters())
  assert np.array_equal(labels.cpu().numpy(),a['initial_labels']);assert np.array_equal(initial.cpu().numpy(),pool[init_index].cpu().numpy())
  save(dest/(arm+'.npz'),checkpoints=np.asarray(checks),test_y=test_y,local_y=a['labels'],test_lp=np.stack(test_lps),local_train_lp=np.stack(local_lps),
   initial_tokens=initial.cpu().numpy(),initial_labels=labels.cpu().numpy(),initial_indices=a['initial_indices'],final_tokens=slots.detach().cpu().numpy(),final_labels=labels.cpu().numpy(),
   teacher_lp=teacher.cpu().numpy(),teacher_half0=halves[0],teacher_half1=halves[1],sample_indices=samples,sampled_prefix=prefix,
   pool_positions=a['positions'],replaced_first_positions=a['replaced_first_positions'],donor_shard_and_local_positions=a['donor_shard_and_local_positions'])
  with np.load(dest/(arm+'.npz'),allow_pickle=False) as z:restored=runtime.forward_tokens(torch.from_numpy(z['final_tokens']).to(runtime.device),torch.from_numpy(z['final_labels']).to(runtime.device),test,2).cpu().numpy();err=float(np.max(np.abs(restored-z['test_lp'][-1])))
  assert err==0,(key,arm,err)
  if arm=='original':fresh_original=test_lps[-1].copy()
  record={'condition_key':key,'dataset':r['dataset'],'seed':r['seed'],'arm':arm,'steps':steps,'checkpoints':checks,'history':history,'loss_history':losses,
   'teacher':tm,'encoded_original_prediction_max_error':initial_error,'roundtrip_prediction_max_error':err,'frozen_parameters_unchanged':True,'fixed_labels_unchanged':True,
   'sample_sha256':ah(samples),'prefix_sha256':ah(prefix),'array_sha256':sha(dest/(arm+'.npz')),'preparation_sha256':sha(path),'elapsed_seconds':time.perf_counter()-start}
  if arm=='original':record['fresh_minus_historical_compiled_auc']=history[-1]['test']['auc']-b.metrics(old_compiled,test_y)['auc'];record['fresh_historical_prediction_max_difference']=float(np.max(np.abs(fresh_original-old_compiled)))
  dump(dest/(arm+'.json'),record);out.append(record);print(f"COVERAGE {key} {arm} AUC={history[-1]['test']['auc']:.6f} initial={history[0]['test']['auc']:.6f}",flush=True)
  del slots,optimizer,sched,pool,teacher
 done={'condition_key':key,'arms':list(ARMS),'steps':steps,'all_shared_initial_predictions_match_original_exactly':True,'five_percent_pool_and_teacher_match_exactly':True,
  'files':{f.name:sha(f) for f in dest.iterdir() if f.is_file() and f.name!='completion.json'}};dump(dest/'completion.json',done);return done

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['prepare','fit']);ap.add_argument('--smoke',action='store_true');args=ap.parse_args();rs=records()
 if args.mode=='prepare':
  assert not args.smoke;pre=[prepare_condition(r) for r in rs];p=lock(rs,pre);dump(OUT/'preparation_completion.json',{'conditions':24,'arms_per_condition':4,'passed':True,'protocol_sha256':sha(OUT/'protocol.json'),'sources':p['source_sha256']});print('PREPARED24 conditions /96 arm fixtures; no model or CUDA loaded',flush=True);return
 assert (OUT/'preparation_completion.json').exists();pre=[json.loads((OUT/'prepared'/r['condition_key']/'preparation.json').read_text()) for r in rs];protocol=lock(rs,pre)
 import torch
 import benchmark_failure_mechanism as b
 torch.set_num_threads(10);runtime=b.load_pinned_runtime(ROOT/protocol['checkpoint']['path'],protocol['checkpoint']['sha256']);runtime._deployment_n_classes=2
 run=OUT/('smoke' if args.smoke else 'primary')
 if args.smoke:rs=[r for r in rs if r['condition_key']=='APSFailure--s41--classsorted'];assert len(rs)==1
 dump(run/'runtime.json',{'checkpoint':runtime._encoded_selection_checkpoint,'torch':torch.__version__,'threads':torch.get_num_threads(),'smoke':args.smoke,'parent_protocol_sha256':sha(OUT/'protocol.json')})
 done=[fit_condition(runtime,r,protocol,run,args.smoke) for r in rs]
 dump(run/'completion.json',{'conditions':len(done),'fits':len(done)*len(ARMS),'passed':True,'condition_completion_sha256':{r['condition_key']:sha(run/'fits'/r['condition_key']/'completion.json') for r in rs},'protocol_sha256':sha(OUT/'protocol.json')})
 lock(records(),pre)
if __name__=='__main__':main()
