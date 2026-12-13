from pathlib import Path
import csv,sys,numpy as np
sys.path.insert(0,'../xpieceblendbound-audit-v1')
from audit import load,npz,ROOT,groups,ARCH
def draws(x,g,n):
    rng=np.random.default_rng(251213)
    def w(k,m):
        ix=rng.integers(m,size=(k,m))+m*np.arange(k)[:,None]
        return np.bincount(ix.ravel(),minlength=k*m).reshape(k,m)
    a=w(n,6);b=w(n,4)
    size=np.bincount(g)
    mat=np.zeros((len(size),x.shape[0]*24))
    np.add.at(mat,g,x.reshape(-1,len(g)).T)
    out=[]
    for j in range(0,n,250):
        k=min(250,n-j)
        c=w(k,len(size))
        v=(c.astype(float)@mat).reshape(k,len(x),6,4)
        out.append(np.einsum('niso,ns,no->ni',v,a[j:j+k],b[j:j+k])/(24*(c@size[:,None])))
    if n<50:
        gen=np.random.default_rng(251213)
        si=gen.integers(6,size=(n,6));oi=gen.integers(4,size=(n,4));ci=gen.integers(len(size),size=(n,len(size)))
        for j in range(n):
            idx=np.concatenate([np.where(g==t)[0] for t in ci[j]])
            np.testing.assert_allclose(out[0][j],x[:,si[j]][:,:,oi[j]][:,:,:,idx].mean((1,2,3)),atol=1e-11)
    return np.vstack(out)
if not __debug__:raise RuntimeError
x,_=load()
rows=[]
for p in ('rfc','cordis'):
    z=np.empty((6,4,2,3,1024))
    for i in range(48):
        ij=i%6,i%24//6,i//24
        if p=='cordis':
            with npz(ROOT,i) as f:
                z[ij]=f['score'][[0,3,1],:,0]
                if '--transfer' in sys.argv:
                    with npz(ROOT.parent/'xpieceanchortransfer-v1',i) as t:
                        np.testing.assert_array_equal(f['score'],t['score'])
        else:
            with npz(ROOT.parent/'xpieceanchor-v1',i) as a,npz(ROOT.parent/'xpiececountmix-v1',i) as b:
                z[ij]=[a['score'][0,:,0],b['score'][2,:,0],a['score'][1,:,0]]
    assert (z[:,:,:,0]==z[0,0,0,0]).all()
    fx=np.take(x[p][:,:,:,1,:,:,0],[2,0],axis=3)
    assert fx.shape==(6,4,2,2,1024)
    gap=(z[:,:,:,0:1]+z[:,:,:,1:])/2-fx
    assert gap.min()>-1e-10
    effects={}
    for j,name in enumerate(ARCH):
        one=z[:,:,j,1]-z[:,:,j,2]
        two=fx[:,:,j,0]-fx[:,:,j,1]
        shift=gap[:,:,j,1]-gap[:,:,j,0]
        np.testing.assert_allclose(one/2+shift,two,atol=1e-12)
        for key,v in [('standalone',one),('gap_change',shift),('blend',two)]:
            effects[name+'_'+key]=v
        effects[name+'_fixed_minus_dev_gain']=two-(x[p][:,:,j,0,2,:,0]-x[p][:,:,j,0,0,:,0])
    effects['radial_extra_gain']=effects['radial_blend']-effects['dot_blend']
    effects['anchored_dot_minus_radial']=fx[:,:,0,1]-fx[:,:,1,1]
    data=np.stack(list(effects.values()))*1000
    assert len(data)==10
    g=groups(p)
    draws(data,g,7)
    y=draws(data,g,50000)
    for k,(key,v) in enumerate(effects.items()):
        lo,hi=np.quantile(y[:,k],[.025/20,1-.025/20])
        rows.append([p,key,1000*v.mean(),lo,hi])
        print(p,key,*[round(a,4) for a in rows[-1][2:]])
with open('effects.csv','w') as f:
    w=csv.writer(f);w.writerow(['panel','metric','millinats','lo','hi']);w.writerows(rows)
