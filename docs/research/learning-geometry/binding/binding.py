"""Score six matched prefix edits only after exact replay of a parent state."""
from run import cfg,build,AGES,QUERIES,state_hash,tables,criterion,nll
import torch as t
import sys, os, json, math, hashlib
import numpy as np
from pathlib import Path
ARMS=('N','C','J')
def panel(key,dev):
    with np.load('selected_'+key+'.npz') as z:
        return {k:t.as_tensor(z[k],device=dev,dtype=t.long) for k in ('inputs','t','V','W')}

@t.no_grad()
def probe(net,p,batch=48):
    net.eval()
    out=[]
    for lo in range(0,len(p['t']),batch):
        ix=slice(lo,lo+batch)
        u=p['inputs'][ix].flatten(0,1)
        pos=p['t'][ix].repeat_interleave(6)
        v=t.stack([p['V'][ix],p['W'][ix]],1).repeat_interleave(6,dim=0)
        row=t.arange(len(pos),device=u.device)
        h=net.body(net.embed(u)+net.pos)
        # Project only at the measured position, still normalizing over all tokens.
        z=net.vocab(h[row,pos]).double()
        target=z.gather(1,v)
        lp=target-t.logsumexp(z,dim=1,keepdim=True)
        out.append(lp.reshape(-1,6,2))
    ans=t.cat(out).cpu().numpy()
    assert np.isfinite(ans).all() and (ans<=0).all()
    return ans

def run(i,dev):
    assert 0<=i<=8 and dev=='cuda'
    seed=8301+i%8
    ref=json.loads(Path('parent.json').read_text())[i%8]
    order=np.random.default_rng(seed).permutation(16384)
    x=np.load('fit.npy')[order]; z=np.load('cache_fit.npy')[order]
    x=t.tensor(x,device=dev,dtype=t.long); z=t.tensor(z,device=dev)
    old,add=tables(z)
    panels={k:panel(k,dev) for k in ('held','joss')}
    output={k:np.empty((2,3,5,len(p['t']),6,2),np.float64) for k,p in panels.items()}
    meta=dict(seed=seed,cell=i,job=os.environ['SLURM_JOB_ID'],manifest=hashlib.sha256(Path('INPUT.sha256').read_bytes()).hexdigest(),
              gpu=t.cuda.get_device_name(),torch=str(t.__version__),cuda=t.version.cuda,
              order=hashlib.sha256(order.tobytes()).hexdigest(),ages=AGES,query=QUERIES,train=ARMS,hashes={})
    for k in ('seed','order','gpu','torch','cuda'):
        assert meta[k]==ref[k],(k,meta[k],ref[k])
    for iq,q in enumerate(QUERIES):
        for it,arm in enumerate(ARMS):
            name=q+'_'+arm
            model=build(seed,q,dev)
            opt=t.optim.AdamW(model.parameters(),lr=.002,betas=(.9,.95),weight_decay=.01,foreach=False)
            h=meta['hashes'][name]=[]
            for step in range(513):
                if step in AGES:
                    j=AGES.index(step)
                    h.append(state_hash(model,opt))
                    assert h[-1]==ref['hashes'][name][j],(name,step,h[-1],ref['hashes'][name][j])
                    for k,p in panels.items():
                        output[k][iq,it,j]=probe(model,p)
                        if j==0:np.testing.assert_array_equal(output[k][iq,it,j],output[k][iq,0,0])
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
                assert t.isfinite(norm)
            print('complete',i,name,flush=True)
    np.savez_compressed(f'cell_{i}.npz',**output)
    Path(f'log_{i}.json').write_text(json.dumps(meta,indent=2)+'\n')

if __name__=='__main__':
    cfg()
    run(int(sys.argv[1]),'cuda')
