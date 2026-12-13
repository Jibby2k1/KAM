import csv
from pathlib import Path
import numpy as np
import torch as t
from reference import V,fit,data
def gradient(p,c,y):
    r=np.arange(p.shape[1])[None,:]==y[:,None]
    v=p-r
    u=v/(p+c)
    g=p*(u-(p*u).sum(1,keepdims=True))
    return v,g
def inverse(p,c,g):
    u=g/p
    return (p+c)*(u-((p+c)*u).sum(1,keepdims=True)/2)
def check():
    t.manual_seed(13)
    for n in [2,7,59,2046]:
        a=t.randn((17,5),dtype=t.float64)
        w=t.randn((5,n),dtype=t.float64,requires_grad=True)
        z=a@w
        prob=z.softmax(1)
        y=t.randint(n,(17,))
        for c in [t.ones_like(z)/n,t.randn_like(z).softmax(1)]:
            logm=((prob+c)/2).log()
            loss=-logm[t.arange(17),y].sum()-(c*logm).sum()
            g=t.autograd.grad(loss,z,retain_graph=True)[0].numpy()
            p=prob.detach().numpy()
            v,exact=gradient(p,c.numpy(),y.numpy())
            np.testing.assert_allclose(g,exact,rtol=1e-10,atol=1e-13)
            corrected=inverse(p,c.numpy(),g)
            np.testing.assert_allclose(corrected,v,atol=2e-13,rtol=0)
            ref=t.autograd.grad(t.nn.functional.cross_entropy(z,y,reduction='sum'),w,retain_graph=True)[0].numpy()
            np.testing.assert_allclose(a.numpy().T@corrected,ref,rtol=0,atol=2e-12)
        v,g=gradient(p,np.zeros_like(p),y.numpy())
        np.testing.assert_allclose(v,g,atol=1e-13)
    print('Autograd and linear parameter pullback passed for four vocabulary sizes and two references.')
def main():
    check()
    train=np.concatenate([data('newsfit'),data('medfit')])
    dev=data('dev')[:128]
    assert dev.shape==(128,151)
    q,token,count,ptr=fit(train)
    rows=[];worst=0
    c=1/V
    for doc in dev:
        ctx=doc[:-1].copy();ctx[1:]+=V*doc[:-2];ctx[0]+=V*V
        p=q[doc[:-1]].copy()
        for j,key in enumerate(ctx):
            if key>=V*V:continue
            lo,hi=ptr[key:key+2]
            p[j,token[lo:hi]]+=count[lo:hi]/max(1,2*(hi-lo))
        p/=p.sum(1,keepdims=True)
        y=doc[1:]
        v,g=gradient(p,c,y)
        corrected=inverse(p,c,g)
        worst=max(worst,abs(corrected-v).max())
        ix=np.arange(150),y
        def norm(z):return np.linalg.norm(z,axis=1)
        cos=(v*g).sum(1)/(norm(g)*norm(v))
        rel=norm(g/np.sqrt(p))/norm(v/np.sqrt(p))
        assert np.all((rel>0)&(rel<1))
        rows.append(np.stack([p[ix]/c,g[ix]/v[ix],cos,rel,p[ix]],1))
    a=np.concatenate(rows)
    from reference import prepare
    np.testing.assert_allclose(-np.log(a[:,4]),prepare(dev,(q,token,count,ptr))[0](1.)[0].ravel(),atol=1e-11,rtol=0)
    print(len(a),'targets. Maximum inverse error',worst)
    assert worst<1e-12
    bins=[0,.01,.1,1,10,100,V]
    results=[]
    for lo,hi in zip(bins,bins[1:]):
        b=a[(a[:,0]>=lo)&(a[:,0]<hi)]
        if not len(b):continue
        r=dict(lo=lo,hi=hi,n=len(b),target=np.median(b[:,1]),cosine=np.median(b[:,2]),weighted=np.median(b[:,3]))
        print(r)
        results.append(r)
    assert sum(r['n'] for r in results)==len(a)
    with open('geometry.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=results[0]);writer.writeheader();writer.writerows(results)
if __name__=='__main__':
    t.set_num_threads(1)
    main()
