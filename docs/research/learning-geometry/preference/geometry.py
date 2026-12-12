"""Exact best intercept-only quartet correction on frozen probability records."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

def projections(z):
    H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],float)
    assert np.array_equal(H@H.T,np.eye(4)*4)
    w=z@H.T/4
    np.testing.assert_allclose(w@H,z,atol=1e-13)
    np.testing.assert_allclose((w*w).sum(1),(z*z).mean(1),atol=1e-12)
    mu,v,c,d=w.T
    low=np.minimum(z[:,0],z[:,3])
    high=np.maximum(z[:,1],z[:,2])
    optimum=-(low+high)/2
    h=(low-high)/2
    np.testing.assert_allclose(h,d-np.maximum(abs(v),abs(c)),atol=1.e-13)
    def margin(b):
        y=(z+b[:,None])*H[3]
        m=y.min(1)
        np.testing.assert_allclose(m,h-abs(b-optimum),atol=1.e-13)
        return m
    bare=margin(np.zeros(len(z)))
    centered=margin(-mu)
    np.testing.assert_allclose(margin(optimum),h,atol=1.e-13)
    assert ((low>high)==(h>0)).all()
    assert (h>=bare-1.e-13).all() and (h>=centered-1.e-13).all()
    return dict(rows=len(z),actual=int((bare>0).sum()),centered=int((centered>0).sum()),
                oracle=[int((h>x).sum()) for x in [0,1e-5,.001,.01]],max_margin=float(h.max()),
                margin_quantiles=np.quantile(h,[.1,.5,.9,.99]).tolist(),
                rms=np.sqrt(np.mean(w*w,axis=0)).tolist(),positive_D=int((d>0).sum()))

def main():
    root=Path('../../../results/xteachbind-direct-v1')
    inputs=Path('../../xteachbind-direct-v1')
    test=projections(np.array([[2.5,-1,-1,-.5],[1,-1,-1,1],[1,1,1,1],[0,0,0,0]]))
    assert (test['actual'],test['centered'],test['oracle'][0])==(1,1,2)
    obj=dict(plan=sha256(Path("PLAN.md").read_bytes()).hexdigest(),rms_order=['common','value','cue','interaction'],
             strict_margins=[0,.00001,.001,.01],scope='post hoc, repeated seeds conditional on the observed rows')
    for i in [8411,8412]:
        digest,name=(root/f'RESULT{i}.sha256').read_text().splitlines()[0].split()
        f=root/name
        assert sha256(f.read_bytes()).hexdigest()==digest
        data=dict(np.load(f))
        rec=obj[str(i)]={}
        for loc in ('fit','held','joss'):
            label='exposed' if loc=='fit' else loc
            idx=data['idx'] if loc=='fit' else slice(None)
            if loc=='fit':assert len(np.unique(idx))==len(idx)==8192
            for q in ['dot','silu']:
                for arm in '0NST':
                    gap=data[q+arm+loc][idx,:4].astype(float)
                    z=gap[:,:,0]-gap[:,:,1]
                    rec.setdefault(label,{})[q+arm]=projections(z)
                    if loc=='held':
                        nons=np.load(inputs/'selected_held.npz')['A']!=32
                        assert nons.sum()==154
                        rec.setdefault('nonspace',{})[q+arm]=projections(z[nons])
    Path('geometry.json').write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for key in ('exposed','held','nonspace','joss'):
        for name in ('dotT','siluT'):
            rows=[obj[str(i)][key][name] for i in [8411,8412]]
            print(key,name,[r['oracle'] for r in rows],np.mean([r['rms'] for r in rows],axis=0).round(6))
if __name__=='__main__':
    main()
