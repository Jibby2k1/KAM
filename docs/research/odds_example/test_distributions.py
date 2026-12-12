"""Local checks. No research data, checkpoints or held labels are required."""
from itertools import product
import json
from types import SimpleNamespace
import numpy as np
import torch
from products import predict,train
from solver import sigmoid
from token_law import prepare, forecasts, score,prefix_hash
from products import ARMS

def tape(n,g,rng):
    host=rng.choice([-1.,1.],n)
    x=rng.normal(size=(n,6))
    z=rng.normal(size=n)
    x[:,0]+=z
    y=rng.random(n)<sigmoid(z+1.1*np.sign(z)*(x[:,0]-z))
    return z,x,y,host

def run():
    torch.manual_seed(4912)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(320773)
    a=tape(12288,128,rng)
    b=tape(4096,64,rng)
    params=train(a,b)
    oracle=sigmoid(b[0]+1.1*np.sign(b[0])*(b[1][:,0]-b[0]))
    test,_,_=predict(b[0],b[1],b[3],params)
    def risk(z):
        return np.mean(np.logaddexp(0,z)-oracle*z)
    effects={k:float(risk(b[0])-risk(test[k])) for k in ARMS}
    assert effects['product']>.05 and all(effects['product']>effects[k]+.05 for k in ('sham','additive','product_flip','spline14'))
    for k,s in predict(b[0][:8],b[1][:8],b[3][:8],params)[0].items():
        np.testing.assert_allclose(s,test[k][:8],rtol=1e-13,atol=1e-13)
    checks=0
    err=0.
    gap=0.
    for width in range(1,8):
        support=torch.tensor(list(product((False,True),repeat=width)))
        native=torch.randn(support.shape,dtype=torch.double).softmax(1)
        stock=torch.randn(support.shape,dtype=torch.double).softmax(1)*1.000004
        i,j=support.nonzero(as_tuple=True)
        panel=SimpleNamespace(support=support,row=i,token=j,mass=(native*support).sum(1),
                stock_in=(stock*support).sum(1),stock_out=(stock*~support).sum(1),
                native_dist=native,stock_dist=stock,corrected=native[i,j],
                features=torch.randn(len(i),6,dtype=torch.float))
        theta=torch.randn(6,dtype=torch.double)
        state=prepare(panel,theta)
        forecast=forecasts(state,params,np.ones(len(support)))
        m,b,norm=forecast[:3]
        dense=torch.where(support,m[:,:,None],b[:,:,None])*state['conditional']
        assert (dense>0).all()
        residual=float((dense.sum(2)-1.).abs().max())
        err=max(err,residual,norm,state['normalization'])
        assert residual<1e-10
        torch.testing.assert_close(dense[0][~support],
               (stock/stock.sum(1,keepdim=True))[~support],atol=1e-13,rtol=0)
        for label in range(width):
            labels=torch.full((len(support),),label)
            hit,token,binary,brier,identity=score(state,forecast,labels)
            assert torch.equal(hit,support[:,label])
            torch.testing.assert_close(token,-dense[:,:,label].log(),atol=1e-13,rtol=0)
            gap=max(gap,identity)
            checks+=len(labels)
    seq=torch.randint(1,4096,(31,128))
    valid=torch.ones_like(seq,dtype=torch.bool)
    hashes=prefix_hash(seq,valid).reshape(*seq.shape)
    for col in range(seq.shape[1]):
        changed=seq.clone()
        changed[:,col:]+=7
        assert np.array_equal(prefix_hash(changed,valid).reshape(*seq.shape)[:,:col+1],hashes[:,:col+1])
    return dict(hash_tested_positions=len(seq)*seq.shape[1],arms=len(ARMS),outcomes=checks,normalization=err,gain_identity=gap,
                generated_expected_risk_gain=effects,seed=320773)

if __name__=='__main__':
    print(json.dumps(run(),indent=2,allow_nan=False))
