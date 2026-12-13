"""CPU-only synthetic cross-check via direct n-gram enumeration and stable sorting."""
import numpy as np
import torch as t
from mix import fit,distribution,metrics,V
t.set_num_threads(1)
rng=np.random.default_rng(50700)
train=rng.integers(0,11,(50,18))
x=rng.integers(0,15,(12,18))
x[0]=train[0]
x[1]=2045
model=fit(train)
q=t.tensor(model[0])
raw=distribution(x,model,q).numpy()
uni=np.bincount(train[:,1:].ravel(),minlength=V)+.5
probs=[]
for row in x:
    for j in range(1,len(row)):
        p=uni/uni.sum()
        for n in range(1,min(j,2)+1):
            entries=np.lib.stride_tricks.sliding_window_view(train,n+1,axis=1)
            hits=entries[(entries[:,:,:n]==row[j-n:j]).all(-1)]
            if len(hits):
                c=np.bincount(hits[:,-1],minlength=V)
                a=2*np.count_nonzero(c)
                p=(c+p*a)/(a+c.sum())
        probs.append(p)
expected=np.array(probs).reshape(raw.shape)
np.testing.assert_allclose(expected,raw,rtol=0,atol=1e-12)
z=rng.normal(size=raw.shape)
y=x[:,1:]
norm=lambda p:p/p.sum(-1,keepdims=True)
p=(norm(expected**1.12)+norm(np.exp(.86*z)))/2
order=np.argsort(-p,axis=-1,kind='stable')
r=(order==y[...,None]).argmax(-1)+1
reference=np.stack([-np.log(np.take_along_axis(p,y[...,None],axis=-1).squeeze(-1)),
                    np.log(r),r==1,1/r],-1).mean(1)
lp=t.logaddexp((t.tensor(raw).log()*1.12).log_softmax(-1),
               (t.tensor(z)*.86).log_softmax(-1))-np.log(2.)
np.testing.assert_allclose(reference,metrics(lp,lp,t.tensor(y)),rtol=0,atol=1e-12)
tie=t.full((1,1,V),1./V,dtype=t.double)
np.testing.assert_allclose(metrics(tie.log(),tie,t.tensor([[2]])),[[np.log(V),np.log(3),0,1/3]],atol=1e-12)
print('Direct enumeration, boundary reset, unseen keys, mixture probability, tie and ranking checks passed.')

from objective import objective
from crossfit import table,signature
for fold in range(4):
    labels=np.arange(len(train))%4
    changed=train.copy()
    changed[labels==fold]=2045
    assert signature(table(train,labels,fold))==signature(table(changed,labels,fold))
for dtype,atol in [(t.float64,1e-13),(t.float32,3e-8)]:
    t.manual_seed(51017)
    logits=t.randn(8,17,33,dtype=dtype,requires_grad=True)
    y=t.randint(33,(8,17))
    logc=-t.rand(8,17,dtype=t.double)*12
    p=logits.softmax(-1).gather(-1,y[...,None]).squeeze(-1)
    exact=-.5*(((p+logc.exp())/2).log().mean()+p.log().mean())
    expected=t.autograd.grad(exact,logits,retain_graph=True)[0]
    surrogate,_,r=objective(logits,y,logc,'direct')
    sham,_,u=objective(logits,y,logc,'rolled')
    assert r.min()>=.5 and r.max()<=1
    assert not r.requires_grad and not u.requires_grad
    assert t.equal(u,r.roll(1,0))
    t.testing.assert_close(t.autograd.grad(surrogate,logits)[0],expected,atol=atol,rtol=0)
    assert not t.equal(t.autograd.grad(sham,logits)[0],expected)
print('Verified exclusion invariance, direct mixture gradient in float32 and float64, detached cyclic sham.')
