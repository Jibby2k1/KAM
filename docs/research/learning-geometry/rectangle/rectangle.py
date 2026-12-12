"""Replay the trained query, then measure its conditional KL decomposition."""
from study import t,np,F,truth,score,init,times,panel,measure,math
import sys
scales=[1.,2.,4.,8.,16.,32.,64.,128.]
keys=['regret','coefficient','remaining','floor','replace','ratio','cap_active']
def risk(q,z):
    # Stable KL(Bern(sigmoid(z)) || Bern(sigmoid(q))) in natural units.
    return t.logaddexp(q,t.zeros_like(q))-t.logaddexp(z,t.zeros_like(z))-z.sigmoid()*(q-z)

def projection(c,m,w):
    # sigmoid(u+c)+sigmoid(u-c)=2m. Solve for exp(u) by a quadratic.
    delta=(2*m-1)*t.cosh(c)/(2*(m*(1-m)).sqrt())
    u=.5*t.logit(m)+t.asinh(delta)
    return u[...,None]+c[...,None]*w

def corners(a,b,h):
    v=a.new_tensor([1.,1.,-1.,-1.])
    u=a.new_tensor([1.,-1.,1.,-1.])
    x=t.stack([a[:,None]*v,b[:,None]*u,h[:,None].expand(-1,4)],-1)
    return x.flatten(0,1),u*v

@t.no_grad()
def audit(p,s,dev,order=12):
    g,hg=np.polynomial.legendre.leggauss(order)
    idx=np.indices((order,order,2)).reshape(3,-1)
    w=t.tensor(hg[idx[0]]*hg[idx[1]]/8,device=dev)
    a,b,h=t.tensor(np.stack(((1+.5*g[idx[0]])*s,(1+.5*g[idx[1]])/s,2.*idx[2]-1)),device=dev)
    x,parity=corners(a,b,h)
    z=truth(x,'bind').view(-1,4)
    m=z.sigmoid().mean(-1)
    q=score('query',p,x).reshape(len(p[0]),-1,4)
    c=(q*parity).mean(-1)
    r=projection(c,m,parity)
    U=p[1].abs();v=p[2].abs()
    L=(.5+1/math.e)
    cap=L*(v[:,None,:]*t.minimum(U[:,None,:,0]*a[:,None],U[:,None,:,1]*b[:,None])).sum(-1)
    oracle=a*b
    star=projection(t.minimum(cap,oracle),m,parity)
    full=risk(q,z).mean(-1)
    mixed=risk(r,z).mean(-1)
    remaining=risk(q,r).mean(-1)
    floor=risk(star,z).mean(-1)
    alternative=risk(q+parity*(oracle-c)[...,None],z).mean(-1)
    err=t.stack([(m-r.sigmoid().mean(-1)).abs().max(),
                ((r*parity).mean(-1)-c).abs().max(),
                (full-mixed-remaining).abs().max(),
                (c.abs()-cap).max().clamp_min(0),
                (floor-mixed).max().clamp_min(0),
                -t.stack([full,mixed,remaining,floor,alternative]).min().clamp_max(0)])
    assert err.max()<1e-9,err
    stats=[1000*(u@w) for u in [full,mixed,remaining,floor,alternative]]
    stats.extend([(c@(w*oracle))/(oracle.square()@w),(cap<oracle).double()@w])
    return t.stack(stats,-1),err

@t.no_grad()
def plots(p,dev):
    lin=lambda l,r,n:t.linspace(l,r,n,device=dev)
    grid=t.cartesian_prod(lin(-6,6,97),lin(-2.5,2.5,81),lin(1,1,1))
    surface=score('query',p,grid).mean(0).reshape(97,81)
    a=2**lin(-2,2,129)
    x,w=corners(a,1/a,t.ones_like(a))
    q=score('query',p,x).view(len(p[0]),-1,4)
    return surface,t.stack([q.mean(0),q.sigmoid().mean(0)],0)

def run(opt,block,d,n=256,steps=512):
    rng=np.random.default_rng([712907,0,int(block)])
    U=rng.uniform(-1/math.sqrt(3),1/math.sqrt(3),(n,8,3))
    draws=rng.random((steps,n,32,6))
    U=t.tensor(U,device=d)
    r=t.tensor(draws,device=d)
    x=(r[...,:3]>.5).double()*2-1
    x[...,:2]*=.5+r[...,3:5]
    y=(r[...,5]<truth(x,'bind').sigmoid()).double()
    p=init('query',U)
    optimizer=t.optim.SGD(p,lr=.4) if opt=='sgd' else t.optim.Adam(p,lr=.04)
    data=[];surfs=[];curves=[];check=[];errors=[]
    for i in range(steps+1):
        if i in times or i==steps:
            check.append(t.stack([measure('query',p,panel(k,d),'bind') for k in range(3)]))
            vals,err=zip(*(audit(p,s,d) for s in scales))
            data.append(t.stack(vals));errors.append(t.stack(err))
            surface,path=plots(p,d)
            surfs.append(surface);curves.append(path)
        if i==steps:break
        optimizer.zero_grad()
        F.binary_cross_entropy_with_logits(score('query',p,x[i]),y[i],reduction='none').mean(1).sum().backward()
        optimizer.step()
    out={k:t.stack(v).cpu().numpy() for k,v in dict(original=check,metrics=data,surface=surfs,path=curves,err=errors).items()}
    assert all(np.isfinite(x).all() for x in out.values())
    np.testing.assert_allclose(out['original'][:,[0,2],:,0],out['metrics'][:,[0,2],:,0],atol=1.e-5,rtol=0)
    if d=='cuda':
        np.savez(f'RECT_{opt}_{block}.npz',**out)
    return out
if __name__=='__main__':
    t.use_deterministic_algorithms(True)
    if len(sys.argv)==1:
        for opt in ('sgd','adam'):
            z=run(opt,0,'cpu',n=5,steps=8)
            assert z['err'].max()<1.e-10
            assert np.max(abs(z['metrics'][0,:,:,3]-z['metrics'][0,:,:,1]))<1.e-10
        print('CPU projection fixture passed')
    else:
        print(t.__version__,t.cuda.get_device_name())
        z=run(*sys.argv[1:],'cuda')
        print('projection residual',z['err'].max())
