from pathlib import Path
import json,sys
import numpy as np
from input.model import probability,decode
src=Path('input')
out=Path(sys.argv[1])
tables=decode((src/'two1.wb').read_bytes())
assert len(tables)==3
keys,c,*_=tables[0]
assert (c==c.max()).sum()==1
common=keys[c.argmax()]
def check_votes(row):
    result=[]
    for t in range(64,128):
        prefix=row[:t+1]
        slots=[j for j,x in enumerate(prefix[:-1]) if x==prefix[-1]]
        n=len(slots)
        if not n:
            result.append([0,0,0,0])
            continue
        for length in range(4,0,-1):
            win=[i for i,j in enumerate(slots) if j+1>=length and prefix[j+1-length:j+1]==prefix[-length:]]
            if win: break
        def vote(indices):
            return sum(prefix[slots[i]+1]==row[t+1] for i in indices)/len(indices)
        result.append([vote(range(n)),vote(win),vote([(i+n//2)%n for i in win]),length])
    return result
summary={}
roster=sorted(json.loads((src/'GROUPS.json').read_text())['rows'],key=lambda z:z['group'])
assert len(roster)==len(set(z['group'] for z in roster))==len(set(z['article'] for z in roster))==227
for panel,seed,nrow in [('held',83019,1536),('joss',83020,2567)]:
    x=np.load(src/(panel+'.npy')).astype('int64')
    assert x.shape==(nrow,129) and 0<=x.min()<=x.max()<2046
    g=np.arange(nrow)//4 if panel=='held' else np.load(src/'groups.npy')
    if panel=='joss':np.testing.assert_array_equal(np.bincount(g),[z['windows'] for z in roster])
    n=np.bincount(g)*64
    y=x[:,65:]
    p=probability(tables,x[:,63:127],x[:,64:128],y)
    assert np.all((p>0)&(p<=1))
    err=abs(-np.log(p).sum(1)-np.load(src/(panel+'-windows.npz'))['two1']).max()
    assert err<1e-8
    z=np.load(src/('cache_'+panel+'.npy'))[:,64:,:][:,:,[0,1,2,4]]
    np.testing.assert_array_equal(z,np.array([check_votes(row) for row in x.tolist()],np.float32))
    C,L,R,b=z.astype(float).transpose(2,0,1)
    a=np.where(b>1,.30,.08*(b==1))
    losses={'B':-np.log(p)}
    slopes={}
    parts={}
    for k,v in zip('CMS',[C,(C+L)/2,(C+R)/2]):
        q=(1-a)*p+a*v
        assert np.all((q>0)&(q<=1))
        losses[k]=-np.log(q)
        d=slopes[k]=a*(v/p-1)
        gain=losses['B']-losses[k]
        np.testing.assert_allclose(gain,np.log1p(d),atol=1e-13,rtol=0)
        assert np.all(gain<=d+1e-13)
        masks=dict(hit=v>0,miss=(a>0)&(v==0),inactive=a==0,common=y==common,rest=y!=common)
        parts[k]={name:dict(tokens=int(m.sum()),contribution=gain[m].sum()/y.size,conditional=gain[m].mean(),slope_contribution=d[m].sum()/y.size) for name,m in masks.items()}
        for names in [('hit','miss','inactive'),('common','rest')]:
            assert np.all(sum(masks[h].astype(int) for h in names)==1)
            assert abs(sum(parts[k][h]['contribution'] for h in names)-gain.mean())<1e-13
    cols={**losses,**{'d'+k:v for k,v in slopes.items()}}
    matrix=np.stack([np.bincount(g,v.sum(1)) for v in cols.values()],1)
    np.savez(out/(panel+'.npz'),n=n,columns=list(cols),sums=matrix)
    avg=dict(zip(cols,matrix.sum(0)/n.sum()))
    rng=np.random.default_rng(seed)
    batches=[]
    for _ in range(120):
        idx=rng.integers(len(n),size=(400,len(n)))
        batches.append(matrix[idx].sum(1)/n[idx].sum(1)[:,None])
    draws=dict(zip(cols,np.vstack(batches).T))
    def interval(mu,s,cut):
        lo,hi=np.quantile(s,[.025/16,1-.025/16],method='linear')
        return dict(mean=mu,adjusted=[lo,hi],decision='positive' if lo>cut else 'negative' if hi<-cut else 'unresolved')
    contrasts={i+j:interval(avg[i]-avg[j],draws[i]-draws[j],.001) for i,j in ['BM','BC','BS','CM','SM']}
    summary[panel]=dict(tokens=y.size,groups=len(n),bare_max_error=err,scores={k:dict(nll=avg[k],ppl=np.exp(avg[k])) for k in losses},savings=contrasts,slopes={k:interval(avg['d'+k],draws['d'+k],0) for k in slopes},parts=parts)
    print(panel,summary[panel]['scores'],contrasts,summary[panel]['slopes'],flush=True)
(out/'aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
