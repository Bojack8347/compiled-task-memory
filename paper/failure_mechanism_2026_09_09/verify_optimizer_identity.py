"""Compare instrumented loop and immutable loop under both FP32 and BF16."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import benchmark_failure_mechanism as b
from deployment_memory_revision import compile_leaf
from encoded_selection_revision import load_pinned_runtime

class Proxy:
    def __init__(self,runtime,precision):self.runtime=runtime;self.precision=precision;self.trace=[]
    def __getattr__(self,n):return getattr(self.runtime,n)
    def forward_tokens(self,ctx,labels,query,n_classes,**kw):
        kw['precision']=self.precision
        out=self.runtime.forward_tokens(ctx,labels,query,n_classes,**kw)
        self.trace.append({'grad':bool(kw.get('enable_grad',False)),'context_rows':len(ctx),'labels_sha':b.ah(labels.cpu().numpy()),'query_sha':b.ah(query.detach().cpu().numpy()),'lp':out.detach().cpu().numpy()})
        return out
class Pool:
    def __init__(self,x):self.x=x
    def encode(self,*args):return self.x

def custom(r,pool,y,initial,labels,seed,diag=False):
    teacher,_=b.teacher_for(r,pool,y,seed);samples,prefix=b.schedule(seed,len(y),3)
    slots=torch.nn.Parameter(initial.detach().clone().float());opt=torch.optim.Adam([slots],lr=.03)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3,eta_min=.0015)
    for step in range(3):
        sample=torch.from_numpy(samples[step]).to(r.device);k=int(prefix[step]);lp=r.forward_tokens(slots[:k],labels[:k],pool[sample],2,enable_grad=True)
        ce=torch.nn.functional.nll_loss(lp,y[sample].long());t=teacher[sample];kl=(t.exp()*(t-lp)).sum(-1).mean()
        if step==0 and diag:
            gc=torch.autograd.grad(ce,slots,retain_graph=True)[0];gk=torch.autograd.grad(kl,slots,retain_graph=True)[0]
        loss=ce+kl;opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_([slots],1.);opt.step();sched.step()
    return slots.detach()

def main():
    torch.set_num_threads(10)
    protocol=json.loads((b.OLD/'protocol.json').read_text());r=load_pinned_runtime(ROOT/protocol['checkpoint']['path'],protocol['checkpoint']['sha256']);r._deployment_n_classes=2
    results=[]
    for order in ['iid','classsorted']:
        f=np.load(b.PREP/f'APSFailure--s41--{order}.npz',allow_pickle=False);pool=r.encode_rows(torch.from_numpy(f['shard_0_features']).cuda());y=torch.from_numpy(f['shard_0_labels'].astype(np.float32)).cuda();initial=torch.from_numpy(f['initial_0_tokens']).cuda();labels=torch.from_numpy(f['initial_0_labels']).cuda()
        assert torch.equal(pool[torch.from_numpy(f['initial_0_indices']).cuda()],initial)
        for precision in ['fp32_eager','bf16_flash']:
            variants={};traces={}
            for name in ['immutable_a','immutable_b','custom','custom_diag']:
                proxy=Proxy(r,precision)
                if name.startswith('immutable'):
                    leaf,_=compile_leaf(proxy,Pool(pool),None,f['shard_0_labels'],leaf_id='batch-0',seed=410000,steps=3);value=leaf.tokens
                else:value=custom(proxy,pool,y,initial,labels,410000,diag=name=='custom_diag')
                variants[name]=value.cpu().numpy();traces[name]=proxy.trace
            for name in ['immutable_b','custom','custom_diag']:
                a,c=traces['immutable_a'],traces[name]
                assert len(a)==len(c)==5
                metadata_equal=all(all(x[k]==z[k] for k in ['grad','context_rows','labels_sha','query_sha']) for x,z in zip(a,c))
                result={'order':order,'precision':precision,'comparison':'immutable_a vs '+name,'all_batches_labels_prefixes_equal':metadata_equal,'teacher_max_error':max(float(np.max(np.abs(a[i]['lp']-c[i]['lp']))) for i in [0,1]),'first_train_forward_max_error':float(np.max(np.abs(a[2]['lp']-c[2]['lp']))),'last_train_forward_max_error':float(np.max(np.abs(a[-1]['lp']-c[-1]['lp']))),'final_tokens_max_error':float(np.max(np.abs(variants['immutable_a']-variants[name]))),'final_tokens_rms_error':float(np.sqrt(np.mean((variants['immutable_a'].astype(float)-variants[name])**2)))}
                assert metadata_equal
                print(json.dumps(result),flush=True);results.append(result)
    b.dump(b.OUT/'optimizer_identity.json',{'source_sha256':b.sha(Path(__file__)),'runner_sha256':b.sha(ROOT/'benchmark_failure_mechanism.py'),'results':results})
if __name__=='__main__':main()
