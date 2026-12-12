"""Test both mass restrictions using generated laws and dense scoring."""
from types import SimpleNamespace
import numpy as np
import torch
from floor_core import ARMS, infer, aggregate
from floor_reduce import combine
from membership import train


def simulate(seed):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    def fitting(n):
        z=rng.normal(size=n)
        x=rng.normal(size=(n,6))
        y=rng.random(n)<1/(1+np.exp(-.8*z-.3*x[:,0]))
        return z,x,y,np.arange(n)%128
    params=train(fitting(8000),fitting(4000))
    # Force a negative correction on some rows, even if learned calibration
    # selected a zero shift. No natural data participate in this fixture.
    params["heads"]["geometry"]["beta"][0]-=1.5
    params["heads"]["geometry"]["strength"]=1.
    width=7
    s=torch.tensor([[(bits>>i)&1 for i in range(width)] for bits in range(2**width)],dtype=torch.bool)
    n=len(s)
    p=torch.randn(n,width,dtype=torch.float64).softmax(1)
    copy=torch.where(s,torch.rand_like(p),0.)
    copy/=copy.sum(1,keepdim=True).clamp_min(1e-14)
    stock=torch.where(s.any(1,keepdim=True),.8*p+.2*copy,p)
    i,j=s.nonzero(as_tuple=True)
    panel=SimpleNamespace(support=s,row=i,token=j,native_dist=p,stock_dist=stock,
        mass=(s*p).sum(1),stock_in=(s*stock).sum(1),stock_out=(~s*stock).sum(1),
        corrected=p[i,j],features=torch.randn(len(i),6,dtype=torch.float64))
    data,v,errors=infer(panel,torch.randn(6,dtype=torch.float64),params)
    assert v[:,-1].max()<1e-12
    dense={}
    for a,k in enumerate(ARMS):
        dense[k]=data["conditional"]*torch.where(s,v[:,2*a,None],v[:,2*a+1,None])
        assert torch.max((dense[k].sum(1)-1).abs())<1e-12
    obs=torch.arange(n)%width
    hit=s[torch.arange(n),obs]
    group=np.arange(n)%8
    def track(vals):
        return np.bincount(group,weights=vals.numpy()).tolist()
    ref=dict(counts={k:track(mask) for k,mask in [("all",torch.ones_like(hit)),("hit",hit),("miss",~hit)]},
             losses={k:{} for k in ("token","hit","miss","event","brier")})
    for k,law in dense.items():
        y=-law[torch.arange(n),obs].log()
        m=(law*s).sum(1)
        event=-torch.where(hit,m,(~s*law).sum(1)).log()
        for label,vals in zip(ref["losses"],[y,y*hit,y*~hit,event,(m-hit.double())**2]):
            ref["losses"][label][k]=track(vals)
    cond=-data["conditional"][torch.arange(n),obs].log()
    result=aggregate(group,data["valid"].numpy(),v.numpy(),hit.numpy(),cond.numpy(),ref)
    for name in ARMS:
        for key in ref["losses"]:
            np.testing.assert_allclose(result["levels"][name][key],ref["losses"][key][name],atol=1e-11,rtol=0)
    return dict(**result,errors=errors,placeholder_rows=n)


if __name__=="__main__":
    torch.set_num_threads(1)
    summary=combine([simulate(seed) for seed in (1,2,3)])
    assert summary["sites"]["eligible"]["counts"]==[126]*3
    for k in ("native_floor","stock_floor"):
        assert min(summary["sites"][k]["counts"])>0
    print("All 128 memory sets on seven words checked in three fits.",summary["checks"])
