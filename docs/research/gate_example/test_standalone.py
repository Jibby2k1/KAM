"""Run exact-label checks of the standalone predictions on synthetic laws."""
import numpy as np
from scipy.special import xlogy, logit
import torch
import descriptor as d
from standalone import standalone
from test_descriptor import synth
torch.set_num_threads(1)

def test():
    t,p=synth(3500,0)
    c,q=synth(1300,50)
    inputs,cal=d.inputs(t,p),d.inputs(c,q)
    bank={k:d.train_one(k,t,c,inputs[k],cal[k]) for k in d.REGIMES}
    rng=np.random.default_rng(7423)
    for width in (3,13,43):
        n=562
        S=rng.random((n,width))>.52
        S[0]=False
        S[1]=True
        i=np.arange(n)
        def normalize(a):return a/np.where(a.sum(1,keepdims=True)>0,a.sum(1,keepdims=True),1.)
        p=normalize(rng.random((n,width)))
        c=normalize(S*rng.random((n,width)))
        native=normalize(S*p)
        h=normalize(S*rng.random((n,width)))
        k=normalize((~S)*p)
        alpha=rng.uniform(.03,.2,n)*S.any(1)
        b=(p*S).sum(1)
        mix=p*(1-alpha[:,None])+c*alpha[:,None]
        s=(mix*S).sum(1)
        stock=normalize(S*mix)
        base=(native+stock)/2
        ok=S.any(1)&(~S).any(1)
        H=lambda z:-xlogy(z,z).sum(1)
        TV=lambda z:.5*abs(z-native).sum(1)
        X=np.column_stack((logit(np.where(ok,b,.5)),np.log(S.sum(1).clip(min=1)),H(native),H(h),TV(h),H(k)))
        cues=np.column_stack((H(c),TV(c),H(stock),TV(stock),H(base),TV(base),c.max(1),(c*c).sum(1)))
        direct=standalone(*map(torch.tensor,(p,c,alpha)),bank)
        for y in (np.zeros(n,int),rng.integers(0,width,n)):
            raw=dict(x=X,z=logit(np.where(ok,s,.5)),p=p[i,y],s=s,b=b,a0=alpha,h=h[i,y],k=k[i,y],
                     valid=ok,stock=mix[i,y],hit=S[i,y],copy=c[i,y],host=i%45)
            preds,cov=d.predictions(raw,bank,cues)
            scores=d.group_scores(raw,preds)
            assert len(scores['scores'])==57
            from alignment import directions
            assert 'raw.vote' in directions(raw,preds)
            for key,law in direct.items():
                val=preds['raw.'+key]
                np.testing.assert_allclose(val['mass'],(law.numpy()*S).sum(1),atol=1e-10,rtol=0.)
                np.testing.assert_allclose(np.log(val['prob']),np.log(law.numpy()[i,y]),atol=1e-10,rtol=0.)
    print('Standalone prediction checks passed for 4 gates, 1,686 rows, 2 label sets.')

if __name__=='__main__':
    test()
