import sys, math, hashlib
import torch as t
import torch.nn.functional as F
import numpy as np
t.set_default_dtype(t.float64)
t.set_num_threads(1)
models=['query','affine','dot','frozen','mlp','product']
times=[0,32,128,256,512]

def truth(x,law):
    a,b,h=x.unbind(-1)
    return (a*b if law=='bind' else a)+.6*h

def panel(k,d,order=12):
    g,w=np.polynomial.legendre.leggauss(order)
    mag=2+.4*g if k==1 else 1+.5*g
    a=t.tensor(np.r_[-mag,mag],device=d)
    x=t.cartesian_prod(a,a,t.tensor([-1.,1.],device=d))
    if k==2:x=x*t.tensor([4.,.25,1.],device=d)
    v=np.tile(w/4,2)
    return x,t.tensor(np.repeat(np.outer(v,v).flatten()/2,2),device=d)

def init(m,U):
    z=U.new_zeros
    n=len(U)
    p=[z(n,1 if m=='mlp' else 4)]
    if m not in ('dot','product'):
        u=U[:,:7] if m=='mlp' else U
        p.extend([u.clone(),z(n,u.size(1))])
        if m=='mlp':p.append(z(n,1,7))
    return [a.requires_grad_(not (m=='frozen' and i==1)) for i,a in enumerate(p)]

def score(m,p,x):
    if m=='product':
        a,b,h=x.unbind(-1)
        x=t.stack((a,a*b,h),-1)
    q=p[0][:,:1]
    if m!='mlp':q=q+(x*p[0][:,None,1:]).sum(-1)
    if len(p)>1:
        r=x@p[1].transpose(1,2)
        if m=='mlp':r=r+p[3]
        if m!='affine':r=F.silu(r)
        q=q+(r*p[2][:,None,:]).sum(-1)
    return q

@t.no_grad()
def measure(m,p,paneldata,law):
    x,w=paneldata
    z=truth(x,law)
    y=z.sigmoid()
    q=score(m,p,x)
    b=q.sigmoid()
    e=b-y
    excess=1000*((F.softplus(q)-F.softplus(z)-y*(q-z))@w)
    xy=x[:,0]*x[:,1]
    ratio=q@(xy*w)/(xy.square()@w)
    bins=(10*b).long().clamp_max(9)
    ece=sum(((e*(bins==i))@w).abs() for i in range(10))
    return t.stack([excess,ratio,ece,(e.square()@w).sqrt()],-1)

def fixture(d):
    x,w=panel(0,d,3)
    assert abs(w.sum().item()-1)<1e-12
    assert t.equal(truth(x,'bind'),truth(panel(2,d,3)[0],'bind'))
    u=t.arange(48,device=d,dtype=t.float64).reshape(2,8,3)/50
    for m in models:
        p=init(m,u)
        assert sum(a.numel() for a in p)==(8 if len(p)==1 else 72)
        assert score(m,p,x).abs().max()==0
        if m=='product':
            p[0].data[:]=u.new_tensor([0.,0.,1.,.6])
            assert (measure(m,p,(x,w),'bind')-u.new_tensor([0,1,0,0])).abs().max()<1e-10
        else:
            if len(p)>1:p[2].data.fill_(.5)
            if m in ('affine','dot'):assert measure(m,p,(x,w),'bind')[:,1].abs().max()<1e-12
            xx=x[None].repeat(2,1,1)
            xx[1]*=-1
            loss=F.binary_cross_entropy_with_logits(score(m,p,xx),truth(xx,'bind').sigmoid(),reduction='none').mean(1)
            loss[0].backward()
            assert all(a.grad[1].abs().max()==0 for a in p if a.requires_grad)
            assert p[0].grad[0].abs().max()>0
    print('fixture passed',d)

def run(law,opt,block,d,n=256,steps=512):
    seed=[712907,int(law=='linear'),int(block)]
    rng=np.random.default_rng(seed)
    U=rng.uniform(-1/math.sqrt(3),1/math.sqrt(3),(n,8,3))
    draws=rng.random((steps,n,32,6))
    print(law,opt,block,hashlib.sha256(U.tobytes()+draws.tobytes()).hexdigest())
    U=t.tensor(U,device=d)
    r=t.tensor(draws,device=d)
    x=(r[...,:3]>.5).double()*2-1
    x[...,:2]*=.5+r[...,3:5]
    y=(r[...,5]<truth(x,law).sigmoid()).double()
    panels=[panel(k,d) for k in range(3)]
    a=t.linspace(-2.5,2.5,81,device=d)
    grid=t.cartesian_prod(a,a,a.new_ones(1))
    res=[]
    surf=[]
    for m in models:
        p=init(m,U)
        optimizer=(t.optim.SGD(p,lr=.4) if opt=='sgd' else t.optim.Adam(p,lr=.04))
        data=[]
        for i in range(steps+1):
            if i in times:
                data.append(t.stack([measure(m,p,P,law) for P in panels]))
                if m=='query':
                    with t.no_grad():surf.append(score(m,p,grid).mean(0).reshape(81,81))
            if i==steps:break
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(score(m,p,x[i]),y[i],reduction='none').mean(1).sum().backward()
            optimizer.step()
        if m=='frozen':assert t.equal(p[1],U)
        res.append(t.stack(data))
    scores=t.stack(res)
    assert t.isfinite(scores).all() and scores[...,0].min()>-1e-9
    assert scores[1:3,:,:, :,1].abs().max()<1.e-10
    if d=='cuda':np.savez('-'.join((law,opt,block)),scores=scores.cpu().numpy(),surface=t.stack(surf).cpu().numpy())
if __name__=='__main__':
    if len(sys.argv)==1:
        fixture('cpu')
        run('fixture','adam','9','cpu',3,2)
        run('fixture','sgd','9','cpu',3,2)
    else:
        print(t.__version__,t.cuda.get_device_name())
        fixture('cuda')
        run(*sys.argv[1:],'cuda')
