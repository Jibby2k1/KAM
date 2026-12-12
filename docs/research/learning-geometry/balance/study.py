"""Paired continuous-law test. Run without arguments for local CPU fixtures."""
import sys, math, hashlib
from pathlib import Path
import torch as t
import torch.nn.functional as F
import numpy as np

t.set_default_dtype(t.float64)
t.set_num_threads(1)
models=['query','affine','dot','frozen','mlp','product','sufficient','orbit','quad','orbit_quad']
diagnostics=['post_query','post_quad']
active=[36,36,4,12,36,4,3,36,36,36]
times=[0,32,128,256,512]
panels=['native','outer','stretch']
laws=['bind','linear']

def truth(x,law):
    a,b,h=x.unbind(-1)
    return (a*b if law=='bind' else a)+.6*h

def balance(x):
    a,b,h=x.unbind(-1)
    mag=(a*b).abs().sqrt()
    return t.stack((a.sign()*mag,b.sign()*mag,h),-1)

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
    p=[z(n,1 if m=='mlp' else 3 if m=='sufficient' else 4)]
    if m not in ('dot','product','sufficient'):
        u=U[:,:7] if m=='mlp' else U
        p.extend([u.clone(),z(n,u.size(1))])
        if m=='mlp':p.append(z(n,1,7))
    return [a.requires_grad_(not (m=='frozen' and i==1)) for i,a in enumerate(p)]

def score(m,p,x):
    if m in ('orbit','orbit_quad','post_query','post_quad'):x=balance(x)
    if m in ('product','sufficient'):
        a,b,h=x.unbind(-1)
        x=t.stack((a,a*b,h) if m=='product' else (a*b,h),-1)
    q=p[0][:,:1]
    if m!='mlp':q=q+(x*p[0][:,None,1:]).sum(-1)
    if len(p)>1:
        r=x@p[1].transpose(1,2)
        if m=='mlp':r=r+p[3]
        if m in ('quad','orbit_quad','post_quad'):r=r.square()/4
        elif m!='affine':r=F.silu(r)
        q=q+(r*p[2][:,None,:]).sum(-1)
    return q

def quadratic(p):
    # Coefficient order: 1,x,y,h,x²,y²,h²,xy,xh,yh before combining the constant and h².
    M=p[1].transpose(1,2)@(p[1]*p[2][:,:,None])/4
    return t.cat((p[0],M.diagonal(dim1=1,dim2=2),2*M[:,[0,0,1],[1,2,2]]),1)

def qdesign(x):
    a,b,h=x.unbind(-1)
    return t.stack((t.ones_like(a),a,b,h,a*a,b*b,h*h,a*b,a*h,b*h),-1)

def measure(m,p,point,law):
    x,w=point
    z=truth(x,law)
    y=z.sigmoid()
    q=score(m,p,x)
    b=q.sigmoid()
    e=b-y
    excess=1000*((t.logaddexp(q,t.zeros_like(q))-F.softplus(z)-y*(q-z))@w)
    xy=x[:,0]*x[:,1]
    ratio=q@(xy*w)/(xy.square()@w)
    bins=(10*b).long().clamp_max(9)
    ece=sum(((e*(bins==i))@w).abs() for i in range(10))
    return t.stack([excess,ratio,ece,(e.square()@w).sqrt()],-1),q

def fixture(d):
    x,w=panel(0,d,3)
    stretch=panel(2,d,3)[0]
    assert abs(w.sum().item()-1)<1e-12
    assert t.equal(truth(x,'bind'),truth(stretch,'bind'))
    assert not t.equal(truth(x,'linear'),truth(stretch,'linear'))
    assert t.equal(balance(x),balance(stretch))
    t.testing.assert_close(truth(balance(x),'bind'),truth(x,'bind'))
    t.testing.assert_close(balance(balance(x)),balance(x))
    zero=x.new_tensor([[0,3,1],[2,0,-1],[0,0,1]])
    assert balance(zero)[:,:2].abs().max()==0
    u=t.arange(48,device=d,dtype=t.float64).reshape(2,8,3)/50-.4
    for m,k in zip(models,active):
        p=init(m,u)
        assert sum(a.numel() for a in p if a.requires_grad)==2*k
        assert score(m,p,x).abs().max()==0
        if m in ('product','sufficient'):
            p[0].data[:]=x.new_tensor([0.,0.,1.,.6] if m=='product' else [0.,1.,.6])
            assert measure(m,p,(x,w),'bind')[0][:,0].abs().max()<1e-10
        elif len(p)>1:p[2].data.fill_(.3)
        if m in ('affine','dot'):assert measure(m,p,(x,w),'bind')[0][:,1].abs().max()<1e-12
        if m in ('quad','orbit_quad'):
            # Directly exhibit xy as ((x+y)^2-(x-y)^2)/4 using trainable directions.
            p[0].data[:,3]=.6
            p[1].data[:,:2,:]=x.new_tensor([[1,1,0],[1,-1,0]])
            p[2].data.zero_()
            p[2].data[:,:2]=x.new_tensor([1,-1])
            t.testing.assert_close(score(m,p,x),truth(x,'bind')[None].expand(2,-1))
            t.testing.assert_close(quadratic(p)[:,7],x.new_ones(2))
        if m in ('orbit','orbit_quad','sufficient'):
            assert t.equal(score(m,p,x),score(m,p,stretch))
        xx=x[None].repeat(2,1,1)
        xx[1]*=-1
        loss=F.binary_cross_entropy_with_logits(score(m,p,xx),t.full_like(xx[:,:,0],.2),reduction='none').mean(1)
        loss[0].backward()
        assert all(a.grad[1].abs().max()==0 for a in p if a.requires_grad)
        assert p[0].grad[0].abs().max()>0
    print('fixture passed',d)

def run(law,opt,block,d,n=256,steps=512):
    assert law in laws and opt in ('sgd','adam')
    seed=[917621,int(law=='linear'),int(block)]
    rng=np.random.default_rng(seed)
    U=rng.random((n,8,3))*(2/math.sqrt(3))-1/math.sqrt(3)
    draws=rng.random((steps,n,32,6))
    digest=hashlib.sha256(U.tobytes()+draws.tobytes()).hexdigest()
    U=t.tensor(U,device=d)
    r=t.tensor(draws,device=d)
    x=(r[...,:3]>.5).double()*2-1
    x[...,:2]*=.5+r[...,3:5]
    y=(r[...,5]<truth(x,law).sigmoid()).double()
    points=[panel(k,d) for k in range(3)]
    assert t.equal(balance(points[0][0]),balance(points[2][0]))
    a=t.linspace(-2.5,2.5,81,device=d)
    grid=t.cartesian_prod(a,a,a.new_ones(1))
    out={m:[] for m in models+diagnostics}
    drift={m:[] for m in out}
    surface={m:[] for m in ('query','orbit','quad','orbit_quad')}
    coefficients={m:[] for m in ('quad','orbit_quad')}
    weights={m:[] for m in models}
    ages=[s for s in range(steps+1) if s in times or s==steps]
    for m in models:
        p=init(m,U)
        optimizer=(t.optim.SGD(p,lr=.4) if opt=='sgd' else t.optim.Adam(p,lr=.04))
        for i in range(steps+1):
            if i in ages:
                with t.no_grad():
                    weights[m].append(t.cat([v.flatten(1) for v in p],1))
                    for k in ([m,'post_'+m] if m in ('query','quad') else [m]):
                        metrics,qs=zip(*(measure(k,p,pp,law) for pp in points))
                        out[k].append(t.stack(metrics))
                        delta=qs[0]-qs[2]
                        drift[k].append(t.stack(((delta.square()@points[0][1]).sqrt(),delta.abs().amax(1)),1))
                        if k in ('orbit','orbit_quad','post_query','post_quad','sufficient'):
                            assert t.equal(qs[0],qs[2])
                        if k in surface:
                            surface[k].append(score(k,p,grid).mean(0).reshape(81,81))
                        if k in coefficients:
                            coeff=quadratic(p)
                            coefficients[k].append(coeff)
                            for j in (0,2):
                                raw=points[j][0]
                                design=qdesign(balance(raw) if k=='orbit_quad' else raw)
                                t.testing.assert_close(coeff@design.T,qs[j],rtol=1e-11,atol=1e-11)
            if i==steps:break
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(score(m,p,x[i]),y[i],reduction='none').mean(1).sum().backward()
            optimizer.step()
        if m=='frozen':assert t.equal(p[1],U)
    stack=lambda data:t.stack([t.stack(z) for z in data.values()]).cpu().numpy()
    scores=stack(out)
    assert np.isfinite(scores).all() and scores[...,0].min()>-1e-8
    assert abs(scores[1:3,...,1]).max()<1e-10
    print(law,opt,block,digest,flush=True)
    if d=='cuda':
        stem='-'.join((law,opt,block))
        with open(stem+'.npz','xb') as f:
            np.savez(f,scores=scores,surface=stack(surface),drift=stack(drift),coef=stack(coefficients),
                models=list(out),surfaces=list(surface),quadratics=list(coefficients),panels=panels,
                digest=digest,ages=ages,law=law,opt=opt,block=block,torch_version=str(t.__version__),
                manifest=hashlib.sha256(Path('INPUT.sha256').read_bytes()).hexdigest(),
                **{'params_'+k:t.stack(v).cpu().numpy() for k,v in weights.items()})
    return scores

if __name__=='__main__':
    t.use_deterministic_algorithms(True)
    if len(sys.argv)==1:
        fixture('cpu')
        for law in laws:
            for opt in ('sgd','adam'):run(law,opt,'9','cpu',3,2)
    else:
        assert sys.argv[3] in ('0','1')
        print(t.__version__,t.cuda.get_device_name())
        fixture('cuda')
        run(*sys.argv[1:],'cuda')
