#!/usr/bin/env python3
"""Source-locked prospective replication; no test-based arm or mask selection."""
from __future__ import annotations
import argparse,json,hashlib,os,time
from pathlib import Path
import numpy as np
import torch
import benchmark_failure_mechanism as b
from deployment_memory_revision import DeploymentMemory,LeafMemory,ordered_stratified_indices
from encoded_selection_revision import load_pinned_runtime
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'results/review_revision/mechanism_confirmation'
PREP=BASE/'prepared'
DOC=ROOT/'experiments/revision_mechanism_2026_09_09/CONFIRMATION_PROTOCOL.md'
TAGS=['original_0','original_1','original_2','original_3','enrich05_sameinit','enrich05_newinit','original_0_replay']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def save(p,**arrays):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,p)
def arrays(p):
 with np.load(p,allow_pickle=False) as z:return {k:v.copy() for k,v in z.items()}
def lock(smoke):
 prep=json.loads((PREP/'completion.json').read_text());assert prep['complete']
 records=sorted(prep['records'],key=lambda r:(int(r.get('openml_id',r.get('dataset_id',0))),r['dataset'],int(r['seed'])))
 assert len(records)==18 and len({r['dataset'] for r in records})==6
 if smoke:records=[next(r for r in records if int(r.get('openml_id',r.get('dataset_id',0)))==24 and int(r['seed'])==41)]
 source=[Path(__file__),DOC,ROOT/'benchmark_failure_mechanism.py',ROOT/'deployment_memory_revision.py',ROOT/'encoded_selection_revision.py',ROOT/'latent_context_runtime.py',ROOT/'frame_preprocessing.py',ROOT/'experiments/revision_mechanism_2026_09_09/prepare_confirmation.py']
 # Bind the preparation protocol and every source it actually declared.
 prep_path=BASE/'preparation_protocol.json'
 assert sha(prep_path)==prep['preparation_protocol_sha256']
 prep_protocol=json.loads(prep_path.read_text())
 source.append(prep_path)
 for s,digest in prep_protocol['source_sha256'].items():
  p=ROOT/s
  assert sha(p)==digest
  if p not in source:source.append(p)
 checkpoint=json.loads((ROOT/'results/review_revision/encoded_selection/primary/protocol.json').read_text())['checkpoint']
 protocol={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'smoke':smoke,'records':records,'fit_tags':TAGS,'steps':3 if smoke else 100,'checkpoints':[0,1,3] if smoke else [0,25,100],'masks':list(range(16)),'modes':['root512','full_union'],'checkpoint':checkpoint,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source},'preparation_completion_sha256':sha(PREP/'completion.json'),'fixtures':{r['condition_key']:{'npz_sha256':sha(PREP/(r['condition_key']+'.npz')),'json_sha256':sha(PREP/(r['condition_key']+'.json'))} for r in records},'scope':'Prospective six-task replication, fixed original leaves and offline first-shard support intervention; no deployment repair claim.'}
 for key,val in protocol['fixtures'].items():
  declared=prep['fixtures'][key]
  assert all(val[k]==declared[k] for k in ('npz_sha256','json_sha256')),(key,'preparation binding')
 run=BASE/('smoke' if smoke else 'primary');path=run/'protocol.json'
 if path.exists():
  old=json.loads(path.read_text())
  for k,v in protocol.items():
   if k!='created_utc':assert old[k]==json.loads(json.dumps(v)),('protocol changed',k)
  return run,old
 for p in source:
  dest=run/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
 dump(path,protocol);return run,protocol

def teacher_stats(t,y):
 p=t.exp();target=.5*(torch.nn.functional.one_hot(y.long(),2).float()+p)
 result={'class_counts':torch.bincount(y.long(),minlength=2).cpu().tolist(),'mean_correct_probability':float(p.gather(1,y.long()[:,None]).mean()),'mean_positive_probability':float(p[:,1].mean()),'mean_target_positive_probability':float(target[:,1].mean())}
 for c in [0,1]:
  take=y==c;result[f'class{c}_correct_probability']=float(p[take,c].mean()) if take.any() else None
  result[f'class{c}_target_positive_probability']=float(target[take,1].mean()) if take.any() else None
 return result

def fit(runtime,dest,tag,pool,y,initial,labels,idx,positions,test,test_y,seed,protocol,teacher=None,halves=None):
 if teacher is None:teacher,halves=b.teacher_for(runtime,pool,y,seed)
 draws,prefix=b.schedule(seed,len(y),protocol['steps'])
 local_pos=np.random.default_rng(seed+9191).choice(len(y),size=min(512,len(y)),replace=False)
 take=torch.from_numpy(local_pos).to(runtime.device);local=pool[take];local_y=y[take].cpu().numpy().astype(np.int64)
 slots=torch.nn.Parameter(initial.detach().clone().float());optimizer=torch.optim.Adam([slots],lr=.03)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=protocol['steps'],eta_min=.0015)
 versions=[p._version for p in runtime.model.parameters()];assert all(not p.requires_grad for p in runtime.model.parameters())
 lp_test=[];lp_local=[];history=[];losses=[]
 def observe(step):
  t=runtime.forward_tokens(slots.detach(),labels,test,2).cpu().numpy();l=runtime.forward_tokens(slots.detach(),labels,local,2).cpu().numpy()
  lp_test.append(t);lp_local.append(l);history.append({'step':step,'test':b.metrics(t,test_y),'local':b.metrics(l,local_y),'geometry':b.geom(slots,initial)})
 observe(0);start=time.perf_counter()
 for step in range(protocol['steps']):
  q=torch.from_numpy(draws[step]).to(runtime.device);k=int(prefix[step]);lp=runtime.forward_tokens(slots[:k],labels[:k],pool[q],2,enable_grad=True)
  ce=torch.nn.functional.nll_loss(lp,y[q].long());t=teacher[q];kl=(t.exp()*(t-lp)).sum(-1).mean();loss=ce+kl
  optimizer.zero_grad(set_to_none=True);loss.backward();gn=float(torch.nn.utils.clip_grad_norm_([slots],1.));lr=float(optimizer.param_groups[0]['lr']);optimizer.step();scheduler.step()
  losses.append({'step':step+1,'ce':float(ce.detach()),'kl':float(kl.detach()),'loss':float(loss.detach()),'prefix':k,'gradient_norm_before_clip':gn,'learning_rate':lr})
  if step+1 in protocol['checkpoints']:observe(step+1)
 assert versions==[p._version for p in runtime.model.parameters()]
 assert np.array_equal(labels.cpu().numpy(),y[torch.from_numpy(idx).to(runtime.device)].cpu().numpy())
 path=dest/(tag+'.npz')
 save(path,checkpoints=np.asarray(protocol['checkpoints']),test_lp=np.stack(lp_test),test_y=test_y,local_lp=np.stack(lp_local),local_y=local_y,local_positions=local_pos,initial_tokens=initial.cpu().numpy(),initial_labels=labels.cpu().numpy(),initial_indices=idx,final_tokens=slots.detach().cpu().numpy(),final_labels=labels.cpu().numpy(),pool_labels=y.cpu().numpy().astype(np.int64),pool_positions=positions,teacher_lp=teacher.cpu().numpy(),teacher_half0=halves[0],teacher_half1=halves[1],sample_indices=draws,sampled_prefix=prefix)
 saved=arrays(path);restored=runtime.forward_tokens(torch.from_numpy(saved['final_tokens']).to(runtime.device),torch.from_numpy(saved['final_labels']).to(runtime.device),test,2).cpu().numpy()
 error=float(np.max(np.abs(restored-saved['test_lp'][-1])));assert error==0,(tag,error)
 meta={'tag':tag,'seed':seed,'steps':protocol['steps'],'history':history,'loss_history':losses,'teacher':teacher_stats(teacher,y),'array_sha256':sha(path),'roundtrip_prediction_max_error':error,'fixed_labels_unchanged':True,'frozen_parameters_unchanged':True,'sample_sha256':b.ah(draws),'prefix_sha256':b.ah(prefix),'elapsed_seconds':time.perf_counter()-start}
 dump(dest/(tag+'.json'),meta)
 print(f"FIT {dest.name} {tag} auc={history[-1]['test']['margin_auc']:.6f} initial={history[0]['test']['margin_auc']:.6f}",flush=True)
 return saved,meta

def condition(runtime,r,run,protocol):
 key=r['condition_key'];dest=run/'conditions'/key;dest.mkdir(parents=True,exist_ok=True)
 if (dest/'completion.json').exists():
  done=json.loads((dest/'completion.json').read_text());assert done['protocol_sha256']==sha(run/'protocol.json')
  for n,d in done['files'].items():assert sha(dest/n)==d
  print('RESUME '+key,flush=True);return done
 f=arrays(PREP/(key+'.npz'));test=runtime.encode_rows(torch.from_numpy(f['normalized_test_features']).to(runtime.device));test_y=f['test_labels'];seed=int(r['seed'])*10000
 originals=[];fit_meta=[];pools=[];ys=[];teachers=[];folds=[]
 for i in range(4):
  pool=runtime.encode_rows(torch.from_numpy(f[f'shard_{i}_features']).to(runtime.device));y=torch.from_numpy(f[f'shard_{i}_labels'].astype(np.float32)).to(runtime.device);idx=f[f'initial_{i}_indices'];expected=ordered_stratified_indices(f[f'shard_{i}_labels'],512,seed+i)
  assert np.array_equal(idx,expected);take=torch.from_numpy(idx).to(runtime.device);initial=pool[take].clone();labels=y[take].clone()
  teacher,halves=b.teacher_for(runtime,pool,y,seed+i)
  saved,meta=fit(runtime,dest,f'original_{i}',pool,y,initial,labels,idx,f[f'shard_{i}_positions'],test,test_y,seed+i,protocol,teacher,halves)
  originals.append(saved);fit_meta.append(meta);pools.append(pool);ys.append(y);teachers.append(teacher);folds.append(halves)
 assert np.all(f['shard_0_labels']==0)
 # Encode equal-size altered pools; every protected initializer value must match exactly.
 epool=runtime.encode_rows(torch.from_numpy(f['enriched_features']).to(runtime.device));ey=torch.from_numpy(f['enriched_labels'].astype(np.float32)).to(runtime.device)
 assert len(ey)==len(ys[0]);oldidx=f['initial_0_indices'];take=torch.from_numpy(oldidx).to(runtime.device)
 assert torch.equal(epool[take],pools[0][take]) and torch.equal(ey[take],ys[0][take])
 et,eh=b.teacher_for(runtime,epool,ey,seed);enriched=[]
 for tag,idx in [('enrich05_sameinit',oldidx),('enrich05_newinit',f['enriched_initial_indices'])]:
  if tag.endswith('newinit'):assert np.array_equal(idx,ordered_stratified_indices(f['enriched_labels'],512,seed))
  take=torch.from_numpy(idx).to(runtime.device);saved,meta=fit(runtime,dest,tag,epool,ey,epool[take].clone(),ey[take].clone(),idx,f['enriched_positions'],test,test_y,seed,protocol,et,eh)
  enriched.append(saved);fit_meta.append(meta)
 assert np.array_equal(enriched[0]['initial_tokens'],originals[0]['initial_tokens']) and np.array_equal(enriched[0]['initial_labels'],originals[0]['initial_labels'])
 assert np.array_equal(enriched[0]['test_lp'][0],originals[0]['test_lp'][0])
 for field in ['teacher_lp','sample_indices','sampled_prefix','pool_labels','pool_positions']:assert np.array_equal(enriched[0][field],enriched[1][field])
 for field in ['sample_indices','sampled_prefix']:assert np.array_equal(enriched[0][field],originals[0][field])
 take=torch.from_numpy(oldidx).to(runtime.device)
 replay,replay_meta=fit(runtime,dest,'original_0_replay',pools[0],ys[0],pools[0][take].clone(),ys[0][take].clone(),oldidx,f['shard_0_positions'],test,test_y,seed,protocol,teachers[0],folds[0]);fit_meta.append(replay_meta)
 for field in ['initial_tokens','initial_labels','sample_indices','sampled_prefix','teacher_lp']:assert np.array_equal(replay[field],originals[0][field])
 replay_auc=b.metrics(replay['test_lp'][-1],test_y)['margin_auc']-b.metrics(originals[0]['test_lp'][-1],test_y)['margin_auc']
 # All original encoded/compiled leaf combinations; labels and root indices never change.
 lps=[];context_metrics=[];root_lineage=None;root_labels=None;union_labels=None
 for mask in range(16):
  mem=DeploymentMemory(None,2,merge_seed=int(r['seed']));leaves=[]
  for i,z in enumerate(originals):
   tokens=torch.from_numpy(z['final_tokens'] if mask&(1<<i) else z['initial_tokens']).to(runtime.device);labels=torch.from_numpy(z['initial_labels']).to(runtime.device)
   leaf=LeafMemory(f'batch-{i}',tokens,labels,len(f[f'shard_{i}_labels']),seed+i);leaves.append(leaf);mem.leaves[leaf.leaf_id]=leaf
  mem.rebuild();lineage=np.asarray([[int(j.split('-')[-1]),k] for j,k in mem.root_lineage],np.int64)
  if root_lineage is None:root_lineage=lineage.copy();root_labels=mem.root_labels.cpu().numpy().copy()
  assert np.array_equal(root_lineage,lineage) and np.array_equal(root_labels,mem.root_labels.cpu().numpy())
  ut=torch.cat([x.tokens for x in leaves]);uy=torch.cat([x.labels for x in leaves])
  if union_labels is None:union_labels=uy.cpu().numpy().copy()
  assert np.array_equal(union_labels,uy.cpu().numpy())
  pair=[]
  for mode,tokens,labels in [('root512',mem.root_tokens,mem.root_labels),('full_union',ut,uy)]:
   lp=runtime.forward_tokens(tokens,labels,test,2).cpu().numpy();pair.append(lp);context_metrics.append({'mask':mask,'mode':mode,**b.metrics(lp,test_y)})
  lps.append(np.stack(pair))
 standalone=np.stack([np.stack([z['test_lp'][0],z['test_lp'][-1]]) for z in originals]);standalone_metrics=[]
 for i,z in enumerate(originals):
  for optimized in [0,1]:
   tokens=torch.from_numpy(z['final_tokens'] if optimized else z['initial_tokens']).to(runtime.device);labels=torch.from_numpy(z['initial_labels']).to(runtime.device)
   check=runtime.forward_tokens(tokens,labels,test,2).cpu().numpy();assert np.array_equal(check,standalone[i,optimized])
   standalone_metrics.append({'leaf':i,'optimized':optimized,**b.metrics(check,test_y)})
 complete=np.asarray([len(np.unique(f[f'shard_{i}_labels']))==2 for i in range(4)]);assert complete.sum()==1
 save(dest/'contexts.npz',test_y=test_y,coalition_lp=np.stack(lps),standalone_lp=standalone,root_lineage=root_lineage,root_labels=root_labels,union_labels=union_labels,class_complete=complete,masks=np.arange(16),leaf_labels=np.stack([z['initial_labels'] for z in originals]))
 dump(dest/'contexts.json',{'metrics':context_metrics,'standalone_metrics':standalone_metrics,'array_sha256':sha(dest/'contexts.npz'),'root_labels_and_lineage_identical':True,'standalone_predictions_exactly_reproduced':True,'class_complete':complete.tolist()})
 done={'condition_key':key,'dataset':r['dataset'],'seed':r['seed'],'fits':len(fit_meta),'prediction_cells':40,'protocol_sha256':sha(run/'protocol.json'),'original_first_replay_margin_auc_difference':replay_auc,'preserved_initializer_exact':True,'same_enriched_teacher_exact':True,'files':{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='completion.json'}}
 dump(dest/'completion.json',done);print('COMPLETE '+key+' 7 fits;40 context cells',flush=True);return done

def main():
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['lock','run']);parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
 run,protocol=lock(args.smoke)
 if args.mode=='lock':print('LOCKED',run,'no GPU loaded');return
 torch.set_num_threads(10);cp=protocol['checkpoint'];runtime=load_pinned_runtime(ROOT/cp['path'],cp['sha256']);runtime._deployment_n_classes=2
 dump(run/'runtime.json',{'checkpoint':runtime._encoded_selection_checkpoint,'torch':torch.__version__,'threads':torch.get_num_threads(),'smoke':args.smoke})
 done=[condition(runtime,r,run,protocol) for r in protocol['records']]
 lock(args.smoke)
 dump(run/'completion.json',{'complete':True,'conditions':len(done),'fits':7*len(done),'context_prediction_cells':40*len(done),'protocol_sha256':sha(run/'protocol.json'),'condition_completion_sha256':{r['condition_key']:sha(run/'conditions'/r['condition_key']/'completion.json') for r in protocol['records']}})
 print('COMPLETE RUN',run,flush=True)
if __name__=='__main__':main()
