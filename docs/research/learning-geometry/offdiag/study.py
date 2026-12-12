"""Paired diagonal-masking study. Run without arguments for CPU fixtures."""
import sys,math,hashlib
from pathlib import Path

import numpy as np
import torch as t
import torch.nn.functional as F
t.set_default_dtype(t.float64)
t.set_num_threads(1)

M=13/12
MASKS={'quad':list(range(9)),'off':list(range(7)),'sham':[0,1,2,3,4,7,8],
       'dot':[0,1,2,3],'product':[0,1,4,3],'sufficient':[0,4,3]}
BASE=['quad','off','sham','direct','direct_off','direct_sham']
MODELS=BASE+['dot','product','sufficient']+['rot_'+m for m in BASE]
AGES=(0,32,128,256,512)
LAWS=('bind','square')
PANELS=('native','outer','stretch')
def truth(x,law):
    a,b,h=x.unbind(-1)
    return (a*b if law=='bind' else a.square()-M)+.6*h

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
    return t.stack((t.ones_like(a),a,b,h,a*b,a*h,b*h,a.square()-M,b.square()-M),-1)

def rotate(x):
    a,b,h=x.unbind(-1)
    return t.stack(((a+b)/math.sqrt(2),(b-a)/math.sqrt(2),h),-1)

def original(weights):
    c,x,y,h,xy,xh,yh,xx,yy=weights.unbind(-1)
    s=math.sqrt(2)
    return t.stack((c,(x-y)/s,(x+y)/s,h,xx-yy,(xh-yh)/s,(xh+yh)/s,
                    (xx+yy-xy)/2,(xx+yy+xy)/2),-1)

def init(name,U):
    k=name.removeprefix('rot_')
    if k in ('quad','off','sham'):
        mask=U.new_zeros(9);mask[MASKS[k]]=1
        params=[U.new_zeros(len(U),4),U.clone(),U.new_zeros(len(U),8)]
    else:
        key={'direct':'quad','direct_off':'off','direct_sham':'sham'}.get(k,k)
        mask=t.eye(9,device=U.device)[MASKS[key]]
        params=[U.new_zeros(len(U),len(mask))]
    return [a.requires_grad_(True) for a in params],mask

def weights(params,mask):
    if len(params)==1:return params[0]@mask
    beta,u,c=params
    a,b,h=u.unbind(-1)
    prod=t.stack((a*b*2,a*h*2,b*h*2,a*a,b*b,h*h),-1)
    xy,xh,yh,xx,yy,hh=((prod*c[:,:,None]).sum(1)/4).unbind(-1)
    const=beta[:,0]+hh+M*(xx+yy)
    return t.stack((const,beta[:,1],beta[:,2],beta[:,3],xy,xh,yh,xx,yy),1)*mask

def logits(name,params,mask,basis):
    w=weights(params,mask)
    if name.startswith('rot_'):w=original(w)
    if basis.ndim==2:return w@basis.T
    return t.bmm(basis,w.unsqueeze(2)).squeeze(2)

def evaluate(w,point,law):
    x,v=point
    q=w@design(x).T
    z=truth(x,law)
    b=q.sigmoid()
    e=b-z.sigmoid()
    l=1000*((t.logaddexp(q,t.zeros_like(q))-t.logaddexp(z,t.zeros_like(z))-z.sigmoid()*(q-z))@v)
    xy=x[:,0]*x[:,1]
    ratio=q@(xy*v)/(xy.square()@v)
    t.testing.assert_close(ratio,w[:,4],rtol=1e-10,atol=1e-11)
    bins=(10*b).long().clamp_max(9)
    ece=sum(((e*(bins==i))@v).abs() for i in range(10))
    return t.stack((l,ratio,ece,(e.square()@v).sqrt()),1)

def fixture(d):
    x,w=panel(0,d,4)
    rx=rotate(x)
    t.testing.assert_close(design(x)[:,4],(rx[:,0].square()-rx[:,1].square())/2)
    t.testing.assert_close(w@design(x)[:,7:],x.new_zeros(2))
    u=t.arange(48,device=d,dtype=t.float64).reshape(2,8,3)/50-.4
    counts=[36,36,36,9,7,7,4,4,3,36,36,36,9,7,7]
    for name,num in zip(MODELS,counts):
        p,mask=init(name,u)
        assert sum(a.numel() for a in p)==2*num
        assert logits(name,p,mask,design(x)).abs().max()==0
        inputs=rx if name.startswith('rot_') else x
        with t.no_grad():
            for a in p:
                a.copy_(t.linspace(-.25,.5,a.numel(),device=d).reshape_as(a))
        coef=weights(p,mask)
        score=logits(name,p,mask,design(x))
        t.testing.assert_close(score,coef@design(inputs).T)
        k=name.removeprefix('rot_')
        if k in ('off','direct_off'):assert coef[:,7:].abs().max()==0
        if k in ('sham','direct_sham'):assert coef[:,5:7].abs().max()==0
        if k=='quad':
            raw=p[0][:,:1]+p[0][:,1:]@inputs.T
            raw=raw+((p[1]@inputs.T).square()*p[2][:,:,None]).sum(1)/4
            t.testing.assert_close(raw,score)
            g1=t.autograd.grad(raw.square().sum(),p)
            g2=t.autograd.grad(score.square().sum(),p,retain_graph=True)
            for a,b in zip(g1,g2):t.testing.assert_close(a,b)
        if name in ('rot_off','rot_direct_off'):
            assert original(coef)[:,4].abs().max()==0
        native=t.stack((x,-x))
        tst=logits(name,p,mask,design(native))
        t.testing.assert_close(tst[0],score[0])
        tst[0].square().sum().backward()
        assert all(a.grad[1].abs().max()==0 for a in p)
    print('fixture passed',d)

def run(law,opt,d,n=512,steps=512):
    assert law in LAWS and opt in ('sgd','adam')
    rng=np.random.default_rng([917654,LAWS.index(law)])
    init_weights=rng.random((n,8,3))*(2/math.sqrt(3))-1/math.sqrt(3)
    stream=hashlib.sha256(init_weights.tobytes())
    U=t.tensor(init_weights,device=d)
    x=t.empty((steps,n,32,3),device=d)
    y=t.empty((steps,n,32),device=d)
    for i in range(0,steps,16):
        z=rng.random((min(16,steps-i),n,32,6))
        stream.update(z.tobytes())
        r=t.tensor(z,device=d)
        inputs=(r[...,:3]>.5).double()*2-1
        inputs[...,:2]*=.5+r[...,3:5]
        x[i:i+16]=inputs
        y[i:i+16]=(r[...,5]<truth(inputs,law).sigmoid()).double()
    points=[panel(k,d) for k in range(3)]
    feat=design(x)
    ages=[i for i in range(steps+1) if i in AGES or i==steps]
    all_metrics=[];all_weights=[]
    for m in MODELS:
        params,mask=init(m,U)
        optimizer=t.optim.SGD(params,lr=.4) if opt=='sgd' else t.optim.Adam(params,lr=.04)
        metrics=[];coeff=[]
        for step in range(steps+1):
            if step in ages:
                with t.no_grad():
                    w=weights(params,mask)
                    if m.startswith('rot_'):w=original(w)
                    if m in ('rot_off','rot_direct_off'):assert w[:,4].abs().max()==0
                    coeff.append(w)
                    metrics.append(t.stack([evaluate(w,point,law) for point in points]))
            if step==steps:break
            optimizer.zero_grad()
            q=logits(m,params,mask,feat[step])
            F.binary_cross_entropy_with_logits(q,y[step],reduction='none').mean(1).sum().backward()
            optimizer.step()
        all_metrics.append(t.stack(metrics))
        all_weights.append(t.stack(coeff))
    scores=t.stack(all_metrics).cpu().numpy()
    coeff=t.stack(all_weights).cpu().numpy()
    assert np.isfinite(scores).all() and scores[...,0].min()>-1e-8
    assert np.isfinite(coeff).all() and abs(coeff[:,0]).max()==0
    print(law,opt,stream.hexdigest(),flush=True)
    if d=='cuda':
        with open(law+'-'+opt+'.npz','xb') as f:
            np.savez(f,scores=scores,coef=coeff,models=MODELS,ages=ages,panels=PANELS,
                     law=law,opt=opt,digest=stream.hexdigest(),torch_version=str(t.__version__),
                     manifest=hashlib.sha256(Path('INPUT.sha256').read_bytes()).hexdigest())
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
