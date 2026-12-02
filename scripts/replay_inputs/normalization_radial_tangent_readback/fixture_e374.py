"""Independent projection and shared-dose generated controls."""
from itertools import product

import torch

from radial_e374 import ARMS, compose, read_motion, split


def identity(vector):
    return vector.double().flatten()


def run():
    z=torch.tensor([[2.,0.,1.,0.],[0.,0.,0.,0.],[1e-6,0.,0.,0.]])
    c=torch.tensor([[4.,3.,-3.,-1.],[1.,2.,3.,4.],[1.,0.,0.,0.]])
    d=torch.tensor([[1.,-2.,-2.,1.],[0.,0.,0.,0.],[0.,0.,0.,0.]])
    full,tangent,radial,audit=split(z,c)
    assert audit["strictly_above_floor_rows"]==1 and audit["nonzero_cross_in_unedited_floor_rows"]==2
    assert torch.equal(radial[0],torch.tensor([2.,0.,1.,0.]))
    assert torch.equal(tangent[0],torch.tensor([2.,3.,-4.,-1.]))
    assert torch.equal((tangent+radial)[0],c[0]) and full[1:].eq(0).all()
    edit=compose(z,d,c,float(identity(d).norm()),identity)
    assert set(edit.raw_by_arm)==set(ARMS) and edit.edit_active
    assert abs(edit.updated_norms["full_decrease"]-edit.stock_norm)<1e-6
    got=edit.raw_by_arm
    isolated=got["radial_decrease"]-got["scale_only"]
    assert torch.allclose(isolated,got["full_decrease"]-got["tangent_decrease"],atol=2e-7)
    assert torch.allclose(isolated,-edit.strength*edit.scale*radial,atol=2e-7)
    no_edit=compose(z,d,torch.zeros_like(c),float(identity(d).norm()),identity)
    assert not no_edit.edit_active and all(torch.equal(d,g) for g in no_edit.raw_by_arm.values())
    h=z/z.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    p=torch.ones(3)
    zero=read_motion(z,h,p,z,h,p,p)
    assert all(v==0 for v in zero.values())
    for a,b in product(range(1,4),repeat=2):
        x=torch.tensor([[a,b,0.,0.]])
        y=torch.tensor([[b,-a,0.,0.]])
        _,g,r,_=split(x,y)
        assert torch.equal(g,y) and r.eq(0).all()
    print("Exact rational-coordinate split, shared scale, radial control and floor tests passed.")


if __name__=="__main__":
    run()
