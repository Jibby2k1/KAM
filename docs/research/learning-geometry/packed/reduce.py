import sys,json,hashlib
from pathlib import Path
import numpy as np
r=Path(sys.argv[1])
s=r/'input'
if not s.exists():s=Path('input')
def read(f):return json.loads(f.read_text())
meta=read(r/'sizes.json')
for k,m in meta.items():
    assert hashlib.sha256((r/(k+'.wb')).read_bytes()).hexdigest()==m['sha256']
roster=sorted(read(s/'GROUPS.json')['rows'],key=lambda x:x['group'])
assert len(roster)==len(set(x['article'] for x in roster))==len(set(x['group'] for x in roster))==227
agg=read(s/'AGG.json')
assert agg['seeds']==list(range(8301,8309))
result={}
for panel,seed in [('held',83019),('joss',83020)]:
    g=np.arange(1536)//4 if panel=='held' else np.load(s/'groups.npy')
    if panel=='joss':np.testing.assert_array_equal(np.bincount(g),[x['windows'] for x in roster])
    n=np.bincount(g)*64
    old=np.load(s/(panel+'.npz'))
    np.testing.assert_array_equal(g,old['window_group'])
    np.testing.assert_array_equal(n,old['counts'])
    w=np.load(r/(panel+'-windows.npz'))
    data={k:np.bincount(g,w[k]) for k in meta}
    errors=[]
    for d,k in enumerate(['zero','one','two1']):
        errors.extend([abs(w[k]-old['window_nll'][:,d]).max(),abs(data[k]-old['nll'][:,d]).max()])
    assert max(errors)<1e-8
    data['prior2']=old['nll'][:,2]
    data['prior5']=old['nll'][:,5]
    fixed=np.stack(list(data.values()),axis=1)
    cells=[]
    for i in range(8):
        with np.load(s/f'cell_{i}.npz') as z:
            np.testing.assert_array_equal(z['n_'+panel],n)
            a=z[panel]
            cells.append(np.stack([a[0,0,4,0],a[0,2,4,3]],axis=1))
    neural=np.stack(cells)
    for j,(x,y) in enumerate(['NB','JM']):
        np.testing.assert_allclose(neural[:,:,j].sum(1)/n.sum(),agg[panel]['scores']['dot'][x]['512'][y]['seed_nll'],rtol=0,atol=1e-12)
    labels=list(data)+['NB','JM']
    np.savez(r/(panel+'-groups.npz'),n=n,neural=neural,**data)
    means=np.c_[np.tile(fixed.sum(0)/n.sum(),(8,1)),neural.sum(1)/n.sum()]
    rng=np.random.default_rng(seed)
    B=24000
    si=rng.integers(8,size=(B,8))
    gi=rng.integers(len(n),size=(B,len(n)))
    draws=[]
    for i in range(0,B,400):
        idx=gi[i:i+400]
        sums=neural.transpose(1,0,2)[idx].sum(1)
        sampled=sums[np.arange(len(idx))[:,None],si[i:i+400]].mean(1)
        draws.append(np.c_[fixed[idx].sum(1),sampled]/n[idx].sum(1)[:,None])
    draws=np.vstack(draws)
    for i in (0,123,23999):
        direct=np.r_[fixed[gi[i]].sum(0),neural[si[i]][:,gi[i]].sum(1).mean(0)]/n[gi[i]].sum()
        np.testing.assert_allclose(draws[i],direct,rtol=0,atol=1e-12)
    q=labels.index('two1')
    rows={}
    for j,k in enumerate(labels):
        delta=means[:,j]-means[:,q]
        diff=draws[:,j]-draws[:,q]
        mu=means[:,j].mean()
        row=dict(nll=mu,ppl=np.exp(mu),ci=np.quantile(draws[:,j],[.025,.975]).tolist(),minus_primary=delta.mean(),paired95=np.quantile(diff,[.025,.975]).tolist())
        if k in ['NB','JM']:
            lo,hi=np.quantile(diff,[.025/4,1-.025/4])
            row.update(adjusted=[lo,hi],gate='pass' if lo>.001 and min(delta)>0 else 'loss' if hi<-.001 and max(delta)<0 else 'unresolved',positive=int(sum(delta>0)))
        rows[k]=row
        print(panel,k,round(mu,6),round(row['ppl'],4),row.get('adjusted',row['paired95']))
    result[panel]=dict(groups=len(n),tokens=int(n.sum()),max_error=max(errors),scores=rows)
(r/'aggregate.json').write_text(json.dumps(result,indent=2))
