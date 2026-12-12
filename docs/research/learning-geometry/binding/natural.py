"""Compare a vote replacement and a tie intervention on unedited rows only."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reduce import crossed

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def panel(k,seed,parent,root):
    rows=parent/(k+'.npy')
    assert sha(rows)==json.loads((parent/'ADMISSION.json').read_bytes())['inputs'][rows.name]
    f=dict(np.load(f'selected_{k}.npz'))
    orig=np.load(rows)[f['row']]
    assert orig.shape==(len(f['row']),129) and len(np.unique(f['row']))==len(orig)
    assert (f['t']<=127).all()
    assert (np.where(np.arange(128)<=f['t'][:,None],orig[:,:128],0)==f['inputs'][:,0]).all()
    y=orig[np.arange(len(orig)),f['t']+1]
    V,W=f['V'],f['W']
    assert (V!=W).all()
    slot=(np.arange(128)<f['t'][:,None])&(orig[:,:128]==f['A'][:,None])
    c=np.stack([((orig[:,1:]==v[:,None])&slot).sum(1)/slot.sum(1) for v in (V,W)],1)
    assert np.all(c>0) and np.all(c.sum(1)<=1.0000001)
    match=y==V
    foil=y==W
    space=(V==32)|(W==32)
    candidate=np.stack([match,foil],axis=-1)
    probs=np.stack([np.exp(np.load(root/f'cell_{i}.npz')[k][:,:,-1,:,:4,:]) for i in range(8)])
    n=len(orig)
    count=lambda b:dict(total=int(b.sum()),V=int((b&match).sum()),W=int((b&foil).sum()),other=int((b&~match&~foil).sum()),with_space=int((b&space).sum()))
    out=dict(n=n,groups=len(np.unique(f['group'])),labels=count(np.ones(n,bool)),by_anchor={'space':count(f['A']==32),'other':count(f['A']!=32)},seed=seed,measures={})
    terms={}
    for qi,q in enumerate(('dot','silu')):
        for ti,tr in enumerate(('N','C','J')):
            name=q+'_'+tr
            a=probs[:,qi,ti]
            base=.7*a+.15*c[:,None,:]
            allq=base+.15*np.array([[1,0],[0,1],[0,1],[1,0]])
            failed=(np.diff(allq,axis=-1)[...,0]*[1,-1,-1,1]>=0).any(-1)
            pred=allq[:,:,0]
            swapped=base[:,:,0]+[0,.15]
            changed=pred[...,1]>pred[...,0]
            assert (~changed|failed).all()
            tie=np.where(changed[...,None],pred.mean(-1,keepdims=True),pred)
            assert (tie[...,0]>=tie[...,1]).all()
            for test in (swapped,tie):
                np.testing.assert_allclose(test.sum(-1),pred.sum(-1),atol=1e-14)
            def savings(left,right):
                x=((np.log(left)-np.log(right))*candidate).sum(-1)
                assert np.all(x[:,~(match|foil)]==0)
                return x
            terms[name+'_original']=savings(pred,swapped)
            terms[name+'_tie']=savings(tie,pred)
            assert (terms[name+'_tie'][~changed]==0).all()
            assert (terms[name+'_tie'][:,match]>=0).all() and (terms[name+'_tie'][:,foil]<=0).all()
            out['measures'][name]=dict(failed_quartet=count(failed),changed_original=count(changed),
                                         unique_changed=int(changed.any(0).sum()),always_changed=int(changed.all(0).sum()))
    arrays=np.stack(list(terms.values()))
    boots=crossed(arrays,f['group'],seed,draws=10000)
    for i,(name,x) in enumerate(terms.items()):
        key,arm=name.rsplit('_',1)
        stats=dict(mean=float(x.mean()),seeds=x.mean(1).tolist(),interval=np.quantile(boots[i],[.025,.975]).tolist(),
                   V=float(x[:,match].sum()/x.size),W=float(x[:,foil].sum()/x.size))
        assert abs(stats['V']+stats['W']-stats['mean'])<1e-12
        out['measures'][key][arm]=stats
    return out

if __name__=='__main__':
    p=Path('audit/natural')
    report=dict(plan=sha(p/'PLAN.md'),draws=10000,units='nats per unedited selected row, positive favors named law')
    for k,seed in [('held',83401),('joss',83402)]:
        x=report[k]=panel(k,seed,Path(sys.argv[1]),Path(sys.argv[2]))
        m=x['measures']['dot_J']
        print(k,x['labels'],x['by_anchor'])
        print({a:b for a,b in m.items() if a not in ('original','tie')})
        for a in ('original','tie'):print(a,{k:v for k,v in m[a].items() if k!='seeds'})
    (p/'natural.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
