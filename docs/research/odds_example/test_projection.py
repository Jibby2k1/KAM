"""Cross-check sparse bisection against sorting the active set."""
import numpy as np
import torch

def independent():
    """Active set solve by sorting breakpoints, separate from batched bisection."""
    from projection_core import project
    rng=np.random.default_rng(1072)
    p=rng.dirichlet(np.full(23,.7),size=1024)
    q=rng.dirichlet(np.full(23,.9),size=1024)
    S=rng.random(p.shape)<.6
    S[:,0]=True
    S[:,-1]=False
    q=np.where(S,q,p)
    q=q/q.sum(1,keepdims=True)
    z=[]
    for a,b,s in zip(p,q,S):
        order=np.argsort(b[s]/a[s])
        suba=a[s][order]
        subb=b[s][order]
        m=a[~s].sum()
        mass=b[~s].sum()
        for pi,qi in zip(suba,subb):
            if qi/pi>=mass/m:break
            m+=pi
            mass+=qi
        z.append(mass/m)
    z=np.array(z)
    mask=torch.from_numpy(S)
    i,j=mask.nonzero(as_tuple=True)
    v,u,_,_,_=project(torch.from_numpy(p),torch.from_numpy(q),mask,i,j,torch.ones(len(p),dtype=torch.bool))
    expected=np.where(S,np.maximum(q,z[:,None]*p),z[:,None]*p)
    err=max(np.max(abs(z-u.numpy())),np.max(abs(expected-v.numpy())))
    assert err<1e-11
    print('Independent active-set check on',len(z),'laws, max difference',err)
    p=torch.tensor([[.3,.2,.5]],dtype=torch.double)
    q=torch.tensor([[.585,.065,.35]],dtype=torch.double)
    s=torch.tensor([[True,True,False]])
    v,u,_,_,_=project(p,q,s,*s.nonzero(as_tuple=True),torch.tensor([True]))
    assert abs(float(u)-83/140)<1e-12 and abs(float((q-v).abs().sum())/2-3/56)<1e-12
    print('Three-token exact example matches 83/140 native retention and 3/56 TV')

if __name__=='__main__':
    torch.set_num_threads(1)
    independent()
