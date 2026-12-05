"""Check the product, the key placement and the frozen SiLU intervention."""
import torch

from study_composition import HEADS, behavior, grid, mask_objective, readout


def main():
    torch.set_num_threads(1)
    r=torch.as_tensor([-2.,.6],dtype=torch.float64).view(1,1,1,2,1).expand(1,1,2,2,2)
    s=torch.as_tensor([.8,-.8],dtype=torch.float64).expand_as(r)
    gold=torch.sign(r*s)
    weight=torch.zeros(16,dtype=torch.float64)
    weight[0]=weight[12]=1.
    for head in ("product","key_dot"):
        points=readout(r,s,weight,head)
        assert torch.equal(points,r*s)
        stats=behavior(points,gold,readout(-r,s,weight,head))
        assert stats["strict"]==[1.]
        assert stats["strict_mirror_pair"]==[1.]
        assert stats["candidate_exchange_residual"]==[0.]
        geometry=grid(weight,head)
        assert geometry["quadrant_agreement"]==1.
        assert all(entry["count"]==2 for entry in geometry["components"].values())
    ordinary=readout(r,s,weight,"silu")
    linear=readout(r,s,weight,"silu","remove_even")
    even=readout(r,s,weight,"silu","only_even")
    assert torch.equal(ordinary,linear+even)
    assert torch.equal(even,readout(-r,-s,weight,"silu","only_even"))
    assert behavior(linear,gold)["strict"]==[0.]
    for i,head in enumerate(HEADS):
        objective=mask_objective(r,s,gold,weight,torch.eye(len(HEADS),dtype=weight.dtype)[i])
        direct=torch.nn.functional.softplus(-readout(r,s,weight,head)*gold).mean()
        assert torch.isclose(objective,direct,atol=1e-12,rtol=0)
    print("Exact product, key placement, topology, exchange, masks and SiLU decomposition passed.")


if __name__=="__main__":
    main()
