"""Fixed causal memory and matched decoder training. Run from its sealed directory."""
import math,os,sys,time,json,hashlib
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F
from decoder import Decoder,Block,digest

QUERIES=('dot','silu')
TRAINS=('N','C','J','R','F')
READS=('B','C','L','M','R','S')
AGES=(0,32,128,256,512)

def cfg():
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False

def turn(q):
    z=F.silu(q)
    original=t.linalg.vector_norm(q,dim=-1,keepdim=True)
    norm=t.linalg.vector_norm(z,dim=-1,keepdim=True)
    return t.where(norm>0,z*(original/t.where(norm>0,norm,t.ones_like(norm))),q)

def nonlinear(self,x):
    B,L,d=x.shape
    q,k,v=self.qkv(self.norm(x)).reshape(B,L,3,3,d//3).permute(2,0,3,1,4).unbind(0)
    q=turn(q)
    z=(q@k.transpose(-1,-2))/math.sqrt(d//3)
    a=z.masked_fill(self.future[:L,:L],-t.inf).softmax(-1)
    h=x+self.out((a@v).transpose(1,2).reshape(B,L,d))
    return h+self.ff(h)

def build(seed,q,dev):
    t.manual_seed(seed)
    model=Decoder()
    if q=='silu':
        for x in model.body:
            if isinstance(x,Block):
                x.forward=nonlinear.__get__(x,Block)
    else:assert q=='dot'
    assert sum(x.numel() for x in model.parameters())==631038
    return model.to(dev)

def laws(z):
    c,l,r,s,b=z.unbind(-1)
    a=.08*(b==1).to(z.dtype)+.30*(b>=2).to(z.dtype)
    return a,t.stack((c,l,(c+l)/2,(c+r)/2,s),dim=-1)

def nll(net,row):
    y,_=net(row[:,:-1])
    return F.cross_entropy(y.flatten(0,1),row[:,1:].flatten(),reduction='none').reshape(len(row),-1)

def criterion(loss,aux,arm):
    if arm=='N':return loss.mean()
    old,add=aux
    k={'C':0,'J':2,'R':3,'F':2}[arm]
    logp=old-loss
    logq=t.logaddexp(logp,add[...,k])
    if arm=='F':
        r=(logp.detach()-logq.detach()).exp().clamp_min(.5)
        return (r*loss).mean()
    return -logq.mean()

def tables(cache):
    a,m=laws(cache)
    return t.log1p(-a), (a.unsqueeze(-1)*m).log()

def panel(key):
    seq=np.load(('held' if key=='held' else 'joss')+'.npy',allow_pickle=False)
    memory=np.load('cache_'+key+'.npy',allow_pickle=False)
    groups=np.arange(len(seq))//4 if key=='held' else np.load('groups.npy')
    assert len(seq)==len(groups) and len(groups)==len(memory)
    assert np.array_equal(np.unique(groups),np.arange(384 if key=='held' else 227))
    return seq,memory,groups

def represent(arrays,dev):
    x,z,g=arrays
    return t.tensor(x,device=dev,dtype=t.long),t.tensor(z,device=dev),g

def moments(x):
    return x.sum((0,1)).cpu().numpy()

@t.no_grad()
def eval_panel(net,panel):
    net.eval()
    x,z,g=panel
    loss=t.cat([nll(net,b)[:,64:] for b in x.split(64)]).double()
    a,m=laws(z[:,64:].double())
    lp=t.log1p(-a)-loss
    lq=t.logaddexp(lp[:,:,None],(a[:,:,None]*m).log())
    scores=t.cat([loss[:,:,None],-lq],dim=2)
    r=(lp-lq[...,2]).exp()
    active=m[...,2]>0
    assert bool(t.isfinite(scores).all())
    assert t.allclose(r[~active],t.ones_like(r[~active]),rtol=0,atol=1e-14)
    sums=scores.sum(1).cpu().numpy()
    group=np.stack([np.bincount(g,weights=v) for v in sums.T])
    # Non-overlap of M hits and misses. Last four subsets are descriptive.
    selections=[active,~active,m[...,1]>m[...,0],m[...,1]<m[...,0],
                m[...,2]!=m[...,3],(m[...,2]==0)&(a>0)]
    detail=[]
    for mask in selections:
        v=mask.double()
        detail.append(t.cat([v.sum().view(1), (v*r).sum().view(1),
                             (v[:,:,None]*scores).sum((0,1))]))
    detail=t.stack(detail,0).cpu().numpy()
    np.testing.assert_allclose(detail[:2,2:].sum(0),group.sum(1),rtol=1e-12)
    return group,detail

def state_hash(net,opt):
    return [digest(net.parameters()),digest([v for p in net.parameters() for v in opt.state[p].values() if t.is_tensor(v)])]

def run(i,dev):
    assert 0<=i<=8 and dev=='cuda'
    seed=8301+i%8
    order=np.random.default_rng(seed).permutation(16384)
    x=np.load('fit.npy')[order]; z=np.load('cache_fit.npy')[order]
    x=t.tensor(x,device=dev,dtype=t.long); z=t.tensor(z,device=dev)
    old,add=tables(z)
    panels={key:represent(panel(key),dev) for key in ('held','joss')}
    output={}
    for key,(u,_,g) in panels.items():
        output[key]=np.zeros((2,5,5,6,len(np.unique(g))),np.float64)
        output['n_'+key]=np.bincount(g)*64
        output['detail_'+key]=np.zeros((2,5,5,6,8),np.float64)
    meta=dict(seed=seed,cell=i,job=os.environ['SLURM_JOB_ID'],manifest=hashlib.sha256(Path('INPUT.sha256').read_bytes()).hexdigest(),
              gpu=t.cuda.get_device_name(),torch=str(t.__version__),cuda=t.version.cuda,
              order=hashlib.sha256(order.tobytes()).hexdigest(),ages=AGES,read=READS,query=QUERIES,train=TRAINS,
              detail_rows=['hit','miss','boosted','reduced','rotated','miss_active'],detail_cols=['count','responsibility_sum',*READS],
              init=None,hashes={},time={})
    for iq,q in enumerate(QUERIES):
        for it,arm in enumerate(TRAINS):
            name=q+'_'+arm
            model=build(seed,q,dev)
            opt=t.optim.AdamW(model.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
            h=meta['hashes'][name]=[]
            init=digest(model.parameters())
            if meta['init'] is None:meta['init']=init
            assert init==meta['init']
            costs=[]
            start=time.perf_counter()
            for step in range(513):
                if step in AGES:
                    j=AGES.index(step)
                    h.append(state_hash(model,opt))
                    for k,p in panels.items():
                        s,d=eval_panel(model,p)
                        output[k][iq,it,j]=s
                        output['detail_'+k][iq,it,j]=d
                        if j==0:np.testing.assert_array_equal(s,output[k][iq,0,0])
                    assert state_hash(model,opt)==h[-1]
                if step==512:break
                model.train()
                lr=.002*(step+1)/32 if step<32 else .0011+.0009*math.cos(math.pi*(step+1-32)/480)
                opt.param_groups[0]['lr']=lr
                idx=slice(step*32,(step+1)*32)
                opt.zero_grad(set_to_none=True)
                loss=criterion(nll(model,x[idx]),(old[idx],add[idx]),arm)
                loss.backward()
                norm=t.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
                costs.append(t.stack((loss.detach(),norm)))
            xy=t.stack(costs).cpu().numpy()
            assert np.isfinite(xy).all()
            output['training_'+name]=xy
            meta['time'][name]=time.perf_counter()-start
            print('complete',i,name,len(costs),round(meta['time'][name],3),flush=True)
    np.savez_compressed(f'cell_{i}.npz',**output)
    Path(f'log_{i}.json').write_text(json.dumps(meta,indent=2)+'\n')
if __name__=='__main__':
    cfg()
    run(int(sys.argv[1]),'cuda')
