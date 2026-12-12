"""Run with two directories of per-block arrays, replay and its original."""
import json,sys,hashlib
from pathlib import Path
import numpy as np
def read(p):
    with np.load(p,allow_pickle=False) as src:
        return {k:np.array(src[k]) for k in src.files}
def one(v):
    v=np.asarray(v)
    assert v.shape==(512,)
    m=v.mean(); e=v.std(ddof=1)/np.sqrt(len(v))
    return dict(mean=float(m),se=float(e),bounds=[float(m-2.60*e),float(m+2.60*e)])
def write(path,x):path.write_text(json.dumps(x,allow_nan=False,indent=1)+'\n')
def run(root,parent,dest):
    times=[0,32,128,256,512]
    scales=[1,2,4,8,16,32,64,128]
    names=['regret','coefficient','remaining','floor','replace','ratio','cap_active']
    results={}; live={}; plots={}
    checks=[]
    for opt in ('sgd','adam'):
        batches=[]
        for b in (0,1):
            f=root/f'RECT_{opt}_{b}.npz'
            name=parent/f'bind-{opt}-{b}.npz'
            if (root/f'RESULT_{opt}_{b}.sha256').is_file():
                for path,record in [(f,root/f'RESULT_{opt}_{b}.sha256'),(name,name.with_suffix('.sha256'))]:
                    assert record.read_text().split()==[hashlib.sha256(path.read_bytes()).hexdigest(),path.name]
            q=read(f)
            expected=read(name)['scores'][0]
            dif=np.max(np.abs(expected-q['original']))
            assert np.isfinite(dif) and dif<1.e-8
            assert q['err'].max()<1.e-9
            checks.append([opt,b,float(dif),float(q['err'].max())])
            batches.append(q)
        v=np.concatenate([x['metrics'] for x in batches],2)
        assert v.shape==(5,8,512,7) and np.isfinite(v).all()
        np.testing.assert_allclose(v[...,0],v[...,1]+v[...,2],atol=1e-8,rtol=2e-10)
        assert np.min(v[...,1]-v[...,3])>-1e-8
        assert v[...,:5].min()>-1e-8
        change=v[-1,2]-v[-1,0]
        delta={k:one(change[:,j]) for j,k in enumerate(names)}
        margins={k:one(change[:,j]-.5*change[:,0]) for j,k in [(1,'coefficient'),(2,'remaining')]}
        panels={t:{k:{nm:one(v[i,j,:,l]) for l,nm in enumerate(names)}
                   for j,k in enumerate(scales)} for i,t in enumerate(times)}
        results[opt]=dict(panels=panels,change=delta,margins=margins)
        path=np.mean([x['path'] for x in batches],axis=0)
        surface=np.mean([x['surface'] for x in batches],axis=0)
        for j,idx in [(0,50),(64,56),(96,64),(128,80)]:
            y=40+int(16/(2**((j-64)/32)))
            if y<81:np.testing.assert_allclose(surface[:,idx,y],path[:,0,j,0],atol=1e-9)
        assert path.shape==(5,2,129,4) and surface.shape==(5,97,81)
        plots[opt]=surface
        live[opt]=dict(surface=np.rint(surface*10000).astype('int64').tolist(),
                       path=path.round(9).tolist())
        print(opt,'change',[(k,round(w['mean'],4)) for k,w in delta.items()])
        print('margins',margins)
        for k in scales: print(k,*[round(panels[512][k][f]['mean'],4) for f in names])
    supported={k:all(r['change']['regret']['mean']>0 and r['margins'][k]['bounds'][0]>0
                  for r in results.values()) for k in ('coefficient','remaining')}
    print(checks,supported)
    write(dest/'DECOMPOSITION.json',dict(checks=checks,supported=supported,results=results))
    live.update(times=times,scale=10000)
    (dest/'surfaces.json').write_text(json.dumps(live,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
