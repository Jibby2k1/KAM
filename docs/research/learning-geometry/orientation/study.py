"""Blind orientation study. Run without arguments for CPU fixtures."""
import sys,math,hashlib
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
t.set_default_dtype(t.float64)
t.set_num_threads(1)

M=13/12

LAWS=('bind','radius')
PANELS=('native','outer','stretch')
AGES=(0,32,128,256,512)
L=[0,1,2,3,4,5]; S=[0,3]
BASE={'dot':L[:4],'full':L+[6,7,8],'axis':L+[6],'trace':L+[6,7],'sham':L+[6,8],
      'compact':S+[6,7],'moment':L+[9],'aligned':S+[9],'wrong':L+[10],
      'oracle':L+[11],'known':S+[11]}
EXTRA={'trace':['unit'],'compact':['unit_small','project']}
MODELS=list(BASE)+['unit','unit_small','project']
def truth(x,law):
    a,b,h=x.unbind(-1)
    return (a*b if law=='bind' else (a*a+b*b)/2-M)+.6*h

def panel(k,d,order=12):
    g,w=np.polynomial.legendre.leggauss(order)
    mag=2+.4*g if k==1 else 1+.5*g
    a=t.tensor(np.r_[-mag,mag],device=d)
    x=t.cartesian_prod(a,a,t.tensor([-1.,1.],device=d))
    if k==2:x=x*t.tensor([4.,.25,1.],device=d)
    v=np.tile(w/4,2)
    return x,t.tensor(np.repeat(np.outer(v,v).flatten()/2,2),device=d)


def design(x):
    a,b,h=x.unbind(-1)
    return t.stack((t.ones_like(a),a,b,h,a*h,b*h,a*b,(a*a-b*b)/2,(a*a+b*b)/2-M),-1)

def observe(x,theta):
    a,b,h=x.unbind(-1)
    return t.stack((a*theta.cos()+b*theta.sin(),b*theta.cos()-a*theta.sin(),h),-1)

def direction(phi):
    return t.stack((phi.cos(),phi.sin()),-1)

def align(observed):
    u,v,_=observed.unbind(-1)
    real=-(u**4-6*u*u*v*v+v**4).mean((0,2))
    imag=(4*u*v*(u*u-v*v)).mean((0,2))
    return direction(t.atan2(imag,real)/2)

def complete_design(obs,w):
    basis=design(obs)
    A,B=basis[...,6],basis[...,7]
    s,r=w.unbind(1)
    D=s[:,None]*A+r[:,None]*B
    E=-r[:,None]*A+s[:,None]*B
    return t.cat((basis,D[...,None],E[...,None]),dim=-1)

def expand(params,ids,w,oracle=None):
    q=params.new_zeros((len(params),9))
    if ids[-1]<9:
        q[:,ids]=params
    else:
        q[:,ids[:-1]]=params[:,:-1]
        if ids[-1]==9:axis=w
        elif ids[-1]==10:axis=t.stack((-w[:,1],w[:,0]),-1)
        else:
            assert oracle is not None
            axis=oracle
        q[:,6:8]=axis*params[:,-1:]
    return q

def original(q,theta):
    k,u,v,h,uh,vh,A,B,R=q.unbind(1)
    a,b=theta.cos(),theta.sin()
    c,s=(2*theta).cos(),(2*theta).sin()
    return t.stack((k,u*a-v*b,v*a+u*b,h,uh*a-vh*b,vh*a+uh*b,
                    A*c+B*s,B*c-A*s,R),1)

def edit(q,arm,w):
    altered=q.clone()
    pair=q[:,6:8]
    norm=pair.norm(dim=1,keepdim=True)
    if arm=='project':new=(pair*w).sum(1,keepdim=True)*w
    else:new=pair/norm.clamp_min(1e-14)
    altered[:,6:8]=t.where(norm>1e-14,new,pair)
    return altered

def evaluate(w,point,law):
    x,v=point
    q=w@design(x).T
    z=truth(x,law)
    b=q.sigmoid()
    e=b-z.sigmoid()
    l=1000*((t.logaddexp(q,t.zeros_like(q))-t.logaddexp(z,t.zeros_like(z))-z.sigmoid()*(q-z))@v)
    xy=x[:,0]*x[:,1]
    ratio=q@(xy*v)/(xy.square()@v)
    t.testing.assert_close(ratio,w[:,6],rtol=1e-10,atol=1e-11)
    bins=(10*b).long().clamp_max(9)
    ece=sum(((e*(bins==i))@v).abs() for i in range(10))
    return t.stack((l,ratio,ece,(e.square()@v).sqrt()),1)

def fixture(d):
    x,wt=panel(0,d,4)
    ang=x.new_tensor([.223,1.05,2.13])
    latent=x[None,:,:].expand(3,-1,-1)
    observed=observe(latent,ang[:,None])
    oracle=direction(2*ang)
    # Uniform grid weights are symmetric under coordinate exchange and sign flips.
    w=align(observed[None])
    t.testing.assert_close((w*oracle).sum(1).abs(),x.new_ones(3))
    features=complete_design(observed[None],w)[0]
    full=t.cat((features,(latent[:,:,0]*latent[:,:,1])[...,None]),dim=-1)
    assert features.shape[-1]==11 and len(MODELS)==14
    t.testing.assert_close(wt@design(x)[:,8],x.new_zeros(()))
    for name,ids in BASE.items():
        head=t.linspace(-.6,.4,3*len(ids),device=d).reshape(3,-1).requires_grad_(True)
        q=expand(head,ids,w,oracle if ids[-1]==11 else None)
        orig=original(q,ang)
        output=t.bmm(full[:,:,ids],head.unsqueeze(2)).squeeze(2)
        t.testing.assert_close(output,orig@design(x).T)
        if name in ('moment','aligned','oracle','known'):
            t.testing.assert_close(orig[:,7],orig.new_zeros(3))
        if name=='wrong':t.testing.assert_close(orig[:,6],orig.new_zeros(3))
        if name in ('trace','compact'):
            t.testing.assert_close(edit(q,'unit',w)[:,6:8].norm(dim=1),q.new_ones(3))
            t.testing.assert_close(original(edit(q,'project',w),ang)[:,7],q.new_zeros(3))
        output[0].sum().backward()
        assert head.grad[1:].abs().max()==0
    print('fixture passed',d)

def run(law,opt,d,n=512,steps=512):
    assert law in LAWS and opt in ('sgd','adam')
    rng=np.random.default_rng([948603,LAWS.index(law)])
    raw=rng.random(n)*2*math.pi
    stream=hashlib.sha256(raw.tobytes())
    theta=t.tensor(raw,device=d)
    obs=t.empty((steps,n,32,3),device=d)
    y=t.empty((steps,n,32),device=d)
    known=t.empty_like(y)
    for i in range(0,steps,16):
        z=rng.random((min(16,steps-i),n,32,6))
        stream.update(z.tobytes())
        r=t.tensor(z,device=d)
        inputs=(r[...,:3]>.5).double()*2-1
        inputs[...,:2]*=.5+r[...,3:5]
        obs[i:i+16]=observe(inputs,theta[:,None])
        y[i:i+16]=(r[...,5]<truth(inputs,law).sigmoid()).double()
        known[i:i+16]=inputs[...,0]*inputs[...,1]
    w=align(obs)
    train=complete_design(obs,w)
    assert train.shape[-1]==11
    oracle=direction(2*theta)
    points=[panel(k,d) for k in range(3)]
    ages=[i for i in range(steps+1) if i in AGES or i==steps]
    all_metrics={m:[] for m in MODELS}
    all_weights={m:[] for m in MODELS}
    for name,ids in BASE.items():
        is_oracle=ids[-1]==11
        if is_oracle:
            features=t.cat((train[...,ids[:-1]],known[...,None]),dim=-1)
        else:features=train[...,ids]
        head=train.new_zeros((n,len(ids)),requires_grad=True)
        optimizer=t.optim.SGD([head],lr=.4) if opt=='sgd' else t.optim.Adam([head],lr=.04)
        for step in range(steps+1):
            if step in ages:
                with t.no_grad():
                    q=expand(head,ids,w,oracle if is_oracle else None)
                    for label in [name]+EXTRA.get(name,[]):
                        translated=original(q if name==label else edit(q,label,w),theta)
                        fitted=t.bmm(features[0],head.unsqueeze(2)).squeeze(2)
                        if name==label:
                            pred=t.bmm(design(obs[0]),q.unsqueeze(2)).squeeze(2)
                            t.testing.assert_close(fitted,pred,rtol=1e-9,atol=1e-10)
                        all_weights[label].append(translated)
                        all_metrics[label].append(t.stack([evaluate(translated,point,law) for point in points]))
            if step==steps:break
            optimizer.zero_grad()
            score=t.bmm(features[step],head.unsqueeze(2)).squeeze(2)
            F.binary_cross_entropy_with_logits(score,y[step],reduction='none').mean(1).sum().backward()
            optimizer.step()
        del features
    scores=t.stack([t.stack(all_metrics[m]) for m in MODELS]).cpu().numpy()
    coeff=t.stack([t.stack(all_weights[m]) for m in MODELS]).cpu().numpy()
    assert np.isfinite(scores).all() and scores[...,0].min()>-1e-8
    assert np.isfinite(coeff).all() and abs(coeff[:,0]).max()==0
    print(law,opt,stream.hexdigest(),flush=True)
    if d=='cuda':
        with open(law+'-'+opt+'.npz','xb') as f:
            np.savez(f,scores=scores,coef=coeff,models=MODELS,ages=ages,panels=PANELS,
                     theta=raw,estimated=w.cpu().numpy(),law=law,opt=opt,digest=stream.hexdigest(),
                     torch_version=str(t.__version__),manifest=hashlib.sha256(Path('INPUT.sha256').read_bytes()).hexdigest())
    return scores

if __name__=='__main__':
    t.use_deterministic_algorithms(True)
    if len(sys.argv)==1:
        fixture('cpu')
        for law in LAWS:
            for opt in ('sgd','adam'):run(law,opt,'cpu',n=4,steps=3)
    else:
        print(t.__version__,t.cuda.get_device_name())
        fixture('cuda')
        run(*sys.argv[1:],'cuda')
