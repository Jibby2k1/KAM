"""Deterministic fixed Witten–Bell interpolation, five-token histories, sparse counts."""
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256
import json, os
import numpy as np

DEPTH=5
V=2046
ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent
PIN='33d4c5fc34d6d07a7be025125d82e4c6a629372d89f468c91fb43e7551461ac0'
def digest(p):return sha256(p.read_bytes()).hexdigest()

def histories(x,k,first):
    """Column j ends at x[first+j]. The next label is explicitly outside the key."""
    assert 1<=k<=DEPTH and first>=k-1 and first<x.shape[1]-1
    q=np.zeros((x.shape[0],x.shape[1]-1-first),np.int64)
    for i in reversed(range(k)):
        q<<=11
        q+=x[:,first-i:-1-i]
    return q

@dataclass
class Counts:
    ctx:np.ndarray
    total:np.ndarray
    types:np.ndarray
    pair:np.ndarray
    frequency:np.ndarray
    vocab:int

    @classmethod
    def build(cls,x,k,vocab):
        # The context alone fits into 55 bits. Re-index before appending labels.
        # Appending label bits directly to a long context would overflow int64.
        key=histories(x,k,k-1).ravel()
        ctx,idx,n=np.unique(key,return_inverse=True,return_counts=True)
        pair,c=np.unique(idx.ravel()*vocab+x[:,k:].ravel(),return_counts=True)
        kind=np.bincount(pair//vocab,minlength=len(ctx))
        assert n.sum()==c.sum()==x.shape[0]*(x.shape[1]-k)
        assert kind.sum()==len(pair) and np.all((0<kind)&(kind<=n))
        assert np.array_equal(n,np.bincount(pair//vocab,weights=c,minlength=len(ctx)))
        return cls(ctx,n,kind,pair,c,vocab)

    def mix(self,key,y,lower):
        j=np.searchsorted(self.ctx,key).clip(max=len(self.ctx)-1)
        seen=self.ctx[j]==key
        xy=j*self.vocab+y
        i=np.searchsorted(self.pair,xy).clip(max=len(self.pair)-1)
        matched=(self.pair[i]==xy)&seen
        c=np.where(matched,self.frequency[i],0)
        t=self.types[j]
        p=(c+t*lower)/(self.total[j]+t)
        return np.where(seen,p,lower),seen,matched

class Predictor:
    def __init__(self,x,vocab=V):
        assert np.issubdtype(x.dtype,np.integer) and 0<=x.min()<=x.max()<vocab<=2048
        assert x.ndim==2 and x.shape[1]>DEPTH
        self.vocab=vocab
        c=np.bincount(x[:,1:].ravel(),minlength=vocab)
        self.base=(c+.5)/(c.sum()+.5*vocab)
        assert c.sum()==x.shape[0]*(x.shape[1]-1)
        assert abs(self.base.sum()-1)<1e-12 and np.all(self.base>0)
        self.stats=[dict(k=0,contexts=1,pairs=int((c>0).sum()),transitions=int(c.sum()))]
        self.tables=[]
        for k in range(1,DEPTH+1):
            t=Counts.build(x,k,vocab)
            self.tables.append(t)
            self.stats.append(dict(k=k,contexts=len(t.ctx),pairs=len(t.pair),transitions=int(t.total.sum())))

    def score(self,x,first=64):
        assert 0<=x.min()<=x.max()<self.vocab
        labels=x[:,first+1:]
        ps=[self.base[labels]]
        matched=[];seen=[]
        for k,table in enumerate(self.tables,1):
            p,s,m=table.mix(histories(x,k,first),labels,ps[-1])
            assert np.all(np.isfinite(p)&(p>0)&(p<=1))
            ps.append(p);matched.append(m);seen.append(s)
        for a,b in zip(matched,matched[1:]):assert (a|~b).all()
        for a,b in zip(seen,seen[1:]):assert (a|~b).all()
        return np.stack(ps,axis=1),np.stack(seen,axis=1),np.stack(matched,axis=1)

def reduce_group(prob,seen,matched,group):
    assert prob.shape[1]==DEPTH+1
    loss=-np.log(prob)
    n=prob.shape[-1]
    assert len(group)==len(prob)
    labels,windows=np.unique(group,return_counts=True)
    assert np.array_equal(labels,np.arange(len(labels)))
    def pooled(arr):
        out=np.zeros((len(labels),*arr.shape[1:]),dtype=arr.dtype)
        np.add.at(out,group,arr)
        return out
    cum=pooled(loss).cumsum(axis=2)
    num=windows[:,None]*np.arange(1,n+1)
    sums=pooled(loss.sum(axis=2))
    np.testing.assert_allclose(cum[:,:,-1],sums,rtol=1e-13,atol=1e-10)
    assert num[:,-1].sum()==len(group)*n
    np.testing.assert_allclose(sums.sum(axis=0),loss.sum(axis=(0,2)),rtol=1e-12)
    return dict(nll=sums,counts=num[:,-1],cumulative_nll=cum,cumulative_counts=num,
                nll_sum=sums[:,-1],n=num[:,-1],window_nll=loss.sum(axis=2),
                window_group=group,seen=pooled(seen.sum(axis=2)),matched=pooled(matched.sum(axis=2)),
                context_lengths=np.arange(DEPTH+1))

def array(name,shape,limit,pins):
    path=DATA/(name+'.npy')
    assert digest(path)==pins[path.name]
    x=np.load(path,allow_pickle=False,mmap_mode='r')
    assert x.dtype==np.int16 and x.shape==shape and 0<=x.min()<=x.max()<limit
    return x

def run():
    assert __debug__
    os.umask(0o077)
    for file in ['PLAN.sha256','INPUT.sha256']:
        for line in (ROOT/file).read_text().splitlines():
            h,f=line.split(None,1)
            assert digest(ROOT/f)==h
    import fixture
    fixture.check()
    assert digest(DATA/'ADMISSION.json')==PIN
    admission=json.loads((DATA/'ADMISSION.json').read_text())
    pins=admission['inputs']
    assert not any(admission['overlap_32'].values())
    assert admission['articles']==227 and admission['web_hosts']==384
    assert digest(DATA/'SEAL.json')==pins['SEAL.json']
    fit=array('fit',(16384,129),V,pins)
    model=Predictor(fit)
    assert model.stats[0]['transitions']==2097152
    print('Training counts',model.stats,flush=True)
    out=dict(rule='interpolated Witten-Bell + Jeffreys unigram',depth=DEPTH,vocabulary=V,
             inputs=pins,fit=model.stats,plan_sha256=digest(ROOT/'PLAN.sha256'),numpy=np.__version__,panels={})
    for role,rows,groups in [('held',1536,384),('joss',2567,227)]:
        group=np.arange(rows)//4 if role=='held' else array('groups',(rows,),groups,pins).astype(np.int64)
        assert len(np.unique(group))==groups
        x=array(role,(rows,129),V,pins)
        p,s,m=model.score(x)
        sums=reduce_group(p,s,m,group)
        targets=rows*64
        assert sums['counts'].sum()==targets
        nll=sums['nll'].sum(axis=0)/targets
        path=ROOT/(role+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as loaded:
                assert set(loaded.files)==set(sums)
                for k in sums:np.testing.assert_array_equal(loaded[k],sums[k])
        else:np.savez_compressed(path,**sums)
        panel=dict(groups=groups,targets=targets,windows=rows,sha256=digest(path),nll=nll.tolist(),
                   perplexity=np.exp(nll).tolist(),seen_histories=s.sum(axis=(0,2)).tolist(),
                   seen_transitions=m.sum(axis=(0,2)).tolist())
        out['panels'][role]=panel
        print(role,panel,flush=True)
    assert all(digest(DATA/f)==h for f,h in pins.items())
    summary=json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+'\n'
    f=ROOT/'SUMMARY.json'
    if f.exists():assert f.read_text()==summary
    else:f.write_text(summary)

if __name__=='__main__':run()
