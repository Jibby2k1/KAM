"""Chronological sensitivity using the private roster and grouped sums."""
import numpy as np
import json,sys,hashlib
from pathlib import Path
def run(roster_path,cluster_path):
    roster,rows,_,names=json.loads(Path(roster_path).read_bytes())
    x=dict(np.load(cluster_path))
    assert ''.join(x['columns'])=='BCMS'
    groups=np.array([names.index(p.split()[-1]) for p,i in rows])
    assert np.array_equal(64*np.bincount(groups),x['n'])
    assert set(p[0] for p in roster)==set(r[0] for r in rows)
    year=[min(int(r[1][:4]) for r in roster if r[0].split()[-1]==k) for k in names]
    rank=np.lexsort((names,year))
    assert len(rank)==27 and sorted(rank)==list(range(27))
    L=x['sums'][rank]
    n=x['n'][rank]
    diff=L[:,[0,1,3]]-L[:,[2]]
    def score(ix):
        return 1000*diff[ix].sum(-2)/n[ix].sum(-1)[...,None]
    group=np.arange(27)
    ans=dict(order=['bare','one-token','rotated'],unit='millinats per token saved by composite',draws=48000,
             mean=score(group).tolist(),positive_groups=(diff>0).sum(0).tolist(),
             thirds=score(group.reshape(3,9)).tolist(),deletions={},blocks={})
    for size in [1,5]:
        remain=np.array([np.delete(group,np.s_[a:a+size]) for a in range(28-size)])
        y=score(remain)
        ans['deletions'][size]=dict(low=y.min(0).tolist(),high=y.max(0).tolist())
    for size in [3,5]:
        rng=np.random.default_rng(83410+size)
        starts=rng.integers(27,size=(48000,(27+size-1)//size))
        ix=((starts[...,None]+np.arange(size))%27).reshape(48000,-1)[:,:27]
        y=score(ix)
        for j in [0,27,47999]:
            w=np.bincount(ix[j],minlength=27)
            np.testing.assert_allclose(y[j],1000*(w@diff)/(w@n),atol=1e-12)
        q=np.quantile(y,[.025/3,.025,.975,1-.025/3],axis=0)
        ans['blocks'][size]=dict(nominal=q[[1,2]].T.tolist(),adjusted=q[[0,3]].T.tolist())
    return ans
if __name__=='__main__':
    p=Path(__file__).parent
    obj=run(*sys.argv[1:])
    obj['plan']=hashlib.sha256((p/'ERA_PLAN.md').read_bytes()).hexdigest()
    print(obj['positive_groups'],np.round(obj['thirds'],2),np.round(obj['deletions'][5]['low'],2))
    for s,r in obj['blocks'].items():print(s,np.round(r['adjusted'],2))
    (p/'eras.json').write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
