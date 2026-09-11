#!/usr/bin/env python3
"""Exploratory, source-locked local-fit interventions. Old sources are immutable."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, log_loss
from deployment_memory_revision import DeploymentMemory, LeafMemory, synchronize
from encoded_selection_revision import load_pinned_runtime

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/review_revision/failure_mechanism'
PREP=OUT/'prepared'
OLD=ROOT/'results/review_revision/encoded_selection/primary'
DOC=ROOT/'experiments/failure_mechanism_2026_09_09/PROTOCOL.md'
ARMS={'kl_nested':('kl',True,.03),'ce2_nested':('ce2',True,.03),
      'kl_fixed512':('kl',False,.03),'ce2_fixed512':('ce2',False,.03),
      'kl_nested_lr003':('kl',True,.003),'kl_nested_replay':('kl',True,.03)}
CHECKPOINTS=[0,1,5,10,25,50,100]
COALITIONS=['encoded','compiled','coverage_gate','incomplete_only']

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def ah(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype.str,a.shape)).encode()+a.tobytes()).hexdigest()
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def save(path,**arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
def metrics(lp,y):
    lp=np.asarray(lp,dtype=np.float32);y=np.asarray(y,dtype=np.int64)
    p=torch.from_numpy(lp).exp().numpy();p=p/p.sum(axis=1,keepdims=True)
    margin=lp[:,1].astype(float)-lp[:,0].astype(float)
    both=len(np.unique(y))==2
    return {'auc':float(np.mean([roc_auc_score(y==c,p[:,c]) for c in range(2)])) if both else None,
        'margin_auc':float(roc_auc_score(y,margin)) if both else None,
        'accuracy':float(np.mean(p.argmax(1)==y)),
        'log_loss':float(log_loss(y,p,labels=[0,1])),
        'nll_lp':float(-lp[np.arange(len(y)),y].astype(float).mean()),
        'class0_nll_lp':float(-lp[y==0,0].astype(float).mean()) if np.any(y==0) else None,
        'class1_nll_lp':float(-lp[y==1,1].astype(float).mean()) if np.any(y==1) else None,
        'positive_probability':float(p[:,1].mean()),'confidence':float(p.max(1).mean()),
        'margin_mean':float(margin.mean()),'margin_std':float(margin.std()),
        'margin_unique_fraction':float(len(np.unique(margin))/len(margin)),
        'p0_one_fraction':float(np.mean(p[:,0]==1)), 'p1_zero_fraction':float(np.mean(p[:,1]==0))}
def geom(tokens,initial):
    x=tokens.detach().cpu().numpy().astype(float);z=initial.detach().cpu().numpy().astype(float)
    return {'rms_displacement':float(np.sqrt(np.mean((x-z)**2))),
        'mean_token_norm':float(np.linalg.norm(x,axis=1).mean()),
        'initial_mean_token_norm':float(np.linalg.norm(z,axis=1).mean()),
        'mean_cosine_initial':float(np.mean(np.sum(x*z,axis=1)/(np.linalg.norm(x,axis=1)*np.linalg.norm(z,axis=1)+1e-30))),
        'prefix_group_rms':[float(np.sqrt(np.mean((x[a:b]-z[a:b])**2))) for a,b in [(0,128),(128,256),(256,512)]]}
def load_fixture(record):
    path=PREP/(record['condition_key']+'.npz')
    side=PREP/(record['condition_key']+'.json')
    return {k:v.copy() for k,v in np.load(path,allow_pickle=False).items()}, {'file':str(path.relative_to(ROOT)),'sha256':sha(path),'metadata_sha256':sha(side)}
def tensors(f,runtime):
    return runtime.encode_rows(torch.from_numpy(f['normalized_test_features']).to(runtime.device))
def resolve(f,*names):
    for name in names:
        if name in f:return f[name]
    raise KeyError(names)

def lock(run,records,smoke):
    source_paths=[Path(__file__),DOC,ROOT/'deployment_memory_revision.py',ROOT/'latent_context_runtime.py',ROOT/'encoded_selection_revision.py']
    prep_sources=[ROOT/'experiments/failure_mechanism_2026_09_09/prepare_fixtures.py',ROOT/'experiments/failure_mechanism_2026_09_09/safe_legacy_loader.py']
    source_paths += [p for p in prep_sources if p.exists()]
    old=json.loads((OLD/'protocol.json').read_text())
    protocol={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'smoke':smoke,'records':records,'arms':ARMS,'steps':3 if smoke else 100,
        'checkpoints':[0,1,3] if smoke else CHECKPOINTS,'coalitions':COALITIONS,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths},
        'old_protocol_sha256':sha(OLD/'protocol.json'),'old_results_sha256':sha(OLD/'results.csv'),'checkpoint':old['checkpoint'],
        'fixtures':{r['condition_key']:{'npz':sha(PREP/(r['condition_key']+'.npz')),'json':sha(PREP/(r['condition_key']+'.json'))} for r in records},
        'scope':'exploratory interventions on inspected original eight tasks, not unseen-task confirmation'}
    path=run/'protocol.json'
    if path.exists():
        existing=json.loads(path.read_text())
        for k in protocol:
            if k!='created_utc':assert existing[k]==json.loads(json.dumps(protocol[k])),k
        return existing
    for p in source_paths:
        dest=run/'source_snapshot'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    dump(path,protocol);return protocol

def teacher_for(runtime,pool,labels,seed):
    halves=np.array_split(np.random.default_rng(seed+1234).permutation(len(labels)),2)
    teacher=torch.empty(len(labels),2,device=runtime.device)
    for j,query in enumerate(halves):
        ctx=torch.as_tensor(halves[1-j],device=runtime.device);q=torch.as_tensor(query,device=runtime.device)
        teacher[q]=runtime.forward_tokens(pool[ctx],labels[ctx],pool[q],2)
    return teacher,halves

def schedule(seed,n,steps):
    gen=torch.Generator(device='cpu').manual_seed(seed);samples=[];prefix=[]
    for _ in range(steps):
        samples.append(torch.randint(n,(min(512,n),),generator=gen).numpy())
        prefix.append((128,256,512)[int(torch.randint(3,(1,),generator=gen))])
    return np.stack(samples),np.asarray(prefix,dtype=np.int64)

def fresh_condition(runtime,r,protocol,run):
    key=r['condition_key'];dest=run/'fits'/key
    if (dest/'completion.json').exists():
        done=json.loads((dest/'completion.json').read_text())
        for name,digest in done['files'].items():assert sha(dest/name)==digest
        print('RESUME fits '+key,flush=True);return done
    f,identity=load_fixture(r);dest.mkdir(parents=True,exist_ok=True)
    pool=runtime.encode_rows(torch.from_numpy(f['shard_0_features']).to(runtime.device))
    y=torch.from_numpy(f['shard_0_labels'].astype(np.float32)).to(runtime.device)
    initial=torch.from_numpy(f['initial_0_tokens']).to(runtime.device)
    labels=torch.from_numpy(f['initial_0_labels']).to(runtime.device)
    idx=resolve(f,'initial_0_indices','initial_0_local_positions','initial_0_local')
    assert torch.equal(pool[torch.from_numpy(idx).to(runtime.device)],initial)
    assert torch.equal(y[torch.from_numpy(idx).to(runtime.device)],labels)
    test=tensors(f,runtime);test_y=f['test_labels'];seed=int(r['seed'])*10000
    teacher,halves=teacher_for(runtime,pool,y,seed)
    samples,prefix=schedule(seed,len(y),protocol['steps'])
    local_pos=np.random.default_rng(seed+9191).choice(len(y),size=min(512,len(y)),replace=False)
    local=pool[torch.from_numpy(local_pos).to(runtime.device)];local_y=y[torch.from_numpy(local_pos).to(runtime.device)].cpu().numpy().astype(np.int64)
    initial_test=runtime.forward_tokens(initial,labels,test,2).cpu().numpy()
    initial_local=runtime.forward_tokens(initial,labels,local,2).cpu().numpy()
    old_npz=OLD/'predictions'/key/'arrival_0.npz'
    with np.load(old_npz,allow_pickle=False) as p:
        old_initial=p['encoded_selected_root512_test_log_probs']
    initial_error=float(np.max(np.abs(old_initial-initial_test)))
    assert initial_error==0,('initial inference mismatch',key,initial_error)
    inp={'initial_tokens':initial.cpu().numpy(),'labels':labels.cpu().numpy(),'test_y':test_y,'local_y':local_y,'local_positions':local_pos,
        'teacher_lp':teacher.cpu().numpy(),'shard_y':y.cpu().numpy().astype(np.int64),'teacher_half0':halves[0],'teacher_half1':halves[1],
        'sample_indices':samples,'sampled_prefix':prefix,'initial_test_lp':initial_test,'initial_local_lp':initial_local}
    save(dest/'inputs.npz',**inp)
    target=.5*(torch.nn.functional.one_hot(y.long(),2).float()+teacher.exp())
    teacher_meta={'mean_correct_probability':float(teacher.exp().gather(1,y.long()[:,None]).mean()),
        'entropy':float(-(teacher.exp()*teacher).sum(1).mean()),'mean_mixed_target_correct_probability':float(target.gather(1,y.long()[:,None]).mean()),
        'shard_n_classes_present':len(np.unique(f['shard_0_labels'])),'local_panel_n_classes_present':len(np.unique(local_y)),'shard_class_counts':np.bincount(y.cpu().numpy().astype(int),minlength=2).tolist(),
        'local_initialization_overlap':int(np.isin(local_pos,idx).sum()),'sample_sha256':ah(samples),'sampled_prefix_sha256':ah(prefix)}
    done_arms=[];frozen_versions=[p._version for p in runtime.model.parameters()]
    for arm,(objective,nested,lr) in ARMS.items():
        start=time.perf_counter();slots=torch.nn.Parameter(initial.detach().clone().float())
        opt=torch.optim.Adam([slots],lr=lr)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=protocol['steps'],eta_min=lr*.05)
        test_lps=[initial_test.copy()];local_lps=[initial_local.copy()]
        history=[{'step':0,'test':metrics(initial_test,test_y),'local':metrics(initial_local,local_y),'geometry':geom(slots,initial)}]
        loss_history=[];gradient_diagnostic=None
        for step in range(protocol['steps']):
            sample=torch.from_numpy(samples[step]).to(runtime.device);k=int(prefix[step]) if nested else 512
            lp=runtime.forward_tokens(slots[:k],labels[:k],pool[sample],2,enable_grad=True)
            ce=torch.nn.functional.nll_loss(lp,y[sample].long());t=teacher[sample]
            kl=(t.exp()*(t-lp)).sum(-1).mean()
            if step==0 and arm in ['kl_nested','kl_nested_replay']:
                gc=torch.autograd.grad(ce,slots,retain_graph=True)[0];gk=torch.autograd.grad(kl,slots,retain_graph=True)[0]
                gradient_diagnostic={'ce_norm':float(gc.norm()),'kl_norm':float(gk.norm()),'ce_kl_cosine':float(torch.sum(gc*gk)/(gc.norm()*gk.norm()+1e-30))}
            loss=ce+kl if objective=='kl' else 2*ce
            opt.zero_grad(set_to_none=True);loss.backward();preclip_norm=float(torch.nn.utils.clip_grad_norm_([slots],1.));used_lr=float(opt.param_groups[0]['lr']);opt.step();sched.step()
            loss_history.append({'step':step+1,'ce_before_update':float(ce.detach()),'kl_before_update':float(kl.detach()),'loss_before_update':float(loss.detach()),'active_prefix':k,'preclip_gradient_norm':preclip_norm,'gradient_clipped':preclip_norm>1.,'used_learning_rate':used_lr})
            if step+1 in protocol['checkpoints']:
                tlp=runtime.forward_tokens(slots.detach(),labels,test,2).cpu().numpy();llp=runtime.forward_tokens(slots.detach(),labels,local,2).cpu().numpy()
                test_lps.append(tlp);local_lps.append(llp)
                history.append({'step':step+1,'test':metrics(tlp,test_y),'local':metrics(llp,local_y),'geometry':geom(slots,initial)})
        assert frozen_versions==[p._version for p in runtime.model.parameters()]
        assert all(not p.requires_grad for p in runtime.model.parameters())
        # Reloadable plain arrays; saved final predictions must agree with final slots.
        save(dest/(arm+'.npz'),checkpoints=np.asarray(protocol['checkpoints']),test_lp=np.stack(test_lps),local_lp=np.stack(local_lps),final_tokens=slots.detach().cpu().numpy(),labels=labels.cpu().numpy(),active_prefix=prefix if nested else np.full(len(prefix),512,dtype=np.int64))
        with np.load(dest/(arm+'.npz'),allow_pickle=False) as exported:
            restored=torch.from_numpy(exported['final_tokens']).to(runtime.device)
            restored_labels=torch.from_numpy(exported['labels']).to(runtime.device)
            restored_lp=runtime.forward_tokens(restored,restored_labels,test,2).cpu().numpy()
            roundtrip_error=float(np.max(np.abs(restored_lp-exported['test_lp'][-1])))
            assert roundtrip_error==0,(key,arm,roundtrip_error)
        record={'roundtrip_prediction_max_error':roundtrip_error,'arm':arm,'objective':objective,'nested':nested,'learning_rate':lr,'steps':protocol['steps'],'history':history,'loss_history':loss_history,
            'first_step_gradient':gradient_diagnostic,'elapsed_seconds':time.perf_counter()-start,'sample_sha256':ah(samples),'sampled_prefix_sha256':ah(prefix),'array_sha256':sha(dest/(arm+'.npz')),'frozen_parameters_unchanged':True,'fixed_labels_unchanged':True}
        dump(dest/(arm+'.json'),record);done_arms.append(record)
        print(f'FIT {key} {arm} AUC={history[-1]["test"]["auc"]:.6f} initial={history[0]["test"]["auc"]:.6f} sec={record["elapsed_seconds"]:.1f}',flush=True)
        del slots,opt,sched
    immutable_smoke=None
    if protocol['smoke']:
        from deployment_memory_revision import compile_leaf
        class PoolEncoder:
            def encode(self,raw,runtime):return pool
        reference,_=compile_leaf(runtime,PoolEncoder(),None,f['shard_0_labels'],leaf_id='batch-0',seed=seed,steps=protocol['steps'])
        with np.load(dest/'kl_nested.npz',allow_pickle=False) as saved:
            token_error=float(np.max(np.abs(reference.tokens.cpu().numpy()-saved['final_tokens'])))
            reference_lp=runtime.forward_tokens(reference.tokens,reference.labels,test,2).cpu().numpy()
            pred_error=float(np.max(np.abs(reference_lp-saved['test_lp'][-1])))
        immutable_smoke={'max_token_error':token_error,'max_prediction_error':pred_error,'scope':'same encoded pool and immutable original compile_leaf; BF16 training replay need not be bitwise'}
        print('IMMUTABLE SMOKE '+key+' '+str(immutable_smoke),flush=True)
    completion={'immutable_smoke':immutable_smoke,'condition_key':key,'dataset':r['dataset'],'order':r['order'],'seed':r['seed'],'fixture':identity,'teacher':teacher_meta,'initial_prediction_max_error':initial_error,'arms':list(ARMS),'files':{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='completion.json'}}
    dump(dest/'completion.json',completion);return completion

def hybrid_condition(runtime,r,protocol,run):
    key=r['condition_key'];dest=run/'coalitions'/key
    if (dest/'completion.json').exists():
        done=json.loads((dest/'completion.json').read_text())
        for name,digest in done['files'].items():assert sha(dest/name)==digest
        print('RESUME coalitions '+key,flush=True);return done
    f,identity=load_fixture(r);test=tensors(f,runtime);test_y=f['test_labels']
    complete=[len(np.unique(f[f'shard_{i}_labels']))==2 for i in range(4)]
    arrays={'test_y':test_y,'class_complete':np.asarray(complete)};rows=[];max_error=0.
    masks={'encoded':[False]*4,'compiled':[True]*4,'coverage_gate':complete,'incomplete_only':[not c for c in complete]}
    reference_lineage={};removal_checks=[]
    for coalition,mask in masks.items():
        memory=DeploymentMemory(None,2,merge_seed=int(r['seed']))
        for i in range(4):
            which='compiled' if mask[i] else 'initial'
            tokens=torch.from_numpy(f[f'{which}_{i}_tokens']).to(runtime.device)
            labels=torch.from_numpy(f[f'{which}_{i}_labels']).to(runtime.device)
            assert np.array_equal(f[f'compiled_{i}_labels'],f[f'initial_{i}_labels'])
            memory.add(LeafMemory(f'batch-{i}',tokens,labels,len(f[f'shard_{i}_labels']),int(r['seed'])*10000+i))
        fingerprints={k:v.fingerprint() for k,v in memory.leaves.items()}
        for state in ['arrival_3','delete_batch0']:
            if state=='delete_batch0':
                memory.delete('batch-0');assert {k:v.fingerprint() for k,v in memory.leaves.items()}=={k:v for k,v in fingerprints.items() if k!='batch-0'}
                assert not any(k=='batch-0' for k,_ in memory.root_lineage)
            if state not in reference_lineage:reference_lineage[state]=memory.root_lineage
            assert memory.root_lineage==reference_lineage[state]
            live=[memory.leaves[k] for k in sorted(memory.leaves)]
            contexts={'root512':memory.context(512),'full_union':(torch.cat([v.tokens for v in live]),torch.cat([v.labels for v in live]))}
            for mode,(tokens,labels) in contexts.items():
                lp=runtime.forward_tokens(tokens,labels,test,2).cpu().numpy()
                arrays[f'{coalition}__{state}__{mode}']=lp
                if coalition in ['encoded','compiled']:
                    oldkey=('encoded_selected' if coalition=='encoded' else 'compiled_kl')+'_'+mode+'_test_log_probs'
                    with np.load(OLD/'predictions'/key/(state+'.npz'),allow_pickle=False) as old:err=float(np.max(np.abs(lp-old[oldkey])))
                    max_error=max(max_error,err);assert err==0,(key,coalition,state,mode,err)
                rows.append({'condition_key':key,'dataset':r['dataset'],'order':r['order'],'seed':r['seed'],'coalition':coalition,'state':state,'mode':mode,'compile_mask':mask,'n_compiled_live':sum(mask[i] for i in range(4) if state=='arrival_3' or i!=0),'context_rows':len(tokens),'metrics':metrics(lp,test_y)})
        removal_checks.append({'coalition':coalition,'survivors_unchanged':True,'root_lineage_shared':True})
    save(dest/'predictions.npz',**arrays);dump(dest/'results.json',rows)
    completion={'condition_key':key,'fixture':identity,'source_prediction_max_error':max_error,'class_complete':complete,'compile_masks':masks,'removal_checks':removal_checks,'root_lineage':reference_lineage,'files':{p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='completion.json'}}
    dump(dest/'completion.json',completion);print('COALITIONS '+key+' complete='+str(complete),flush=True);return completion

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['coalitions','fits','all']);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    torch.set_num_threads(10)
    old=json.loads((OLD/'protocol.json').read_text());records=[r for r in old['conditions'] if r['cohort']=='original']
    if args.smoke:records=[r for r in records if r['dataset']=='APSFailure' and r['seed']==41]
    run=OUT/('smoke' if args.smoke else 'primary');protocol=lock(run,records,args.smoke)
    runtime=load_pinned_runtime(ROOT/old['checkpoint']['path'],old['checkpoint']['sha256']);runtime._deployment_n_classes=2
    dump(run/'runtime.json',{'actual_checkpoint':runtime._encoded_selection_checkpoint,'torch':torch.__version__,'threads':torch.get_num_threads()})
    for mode in (['coalitions','fits'] if args.mode=='all' else [args.mode]):
        completed=[]
        for r in records:
            completed.append((hybrid_condition if mode=='coalitions' else fresh_condition)(runtime,r,protocol,run))
        dump(run/(mode+'_completion.json'),{'conditions':len(completed),'passed':True,'condition_completion_sha256':{c['condition_key']:sha(run/mode/c['condition_key']/'completion.json') for c in completed},'protocol_sha256':sha(run/'protocol.json')})
    # Verify source and fixture immutability after all results.
    lock(run,records,args.smoke)
if __name__=='__main__':main()
