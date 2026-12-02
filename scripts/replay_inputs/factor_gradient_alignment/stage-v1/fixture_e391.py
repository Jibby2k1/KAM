"""Pure CPU checks for the alignment decomposition and descriptive census."""
import torch
from run_e391 import aggregate, pair_geometry, radial_split

a=torch.tensor([1.,0.,0.],dtype=torch.float64)
b=torch.tensor([0.,1.,0.],dtype=torch.float64)
assert pair_geometry(a,b)==((1.,1.),0.,0.)
assert pair_geometry(a,-a)==((1.,1.),-1.,-1.)
assert pair_geometry(a,a)==((1.,1.),1.,1.)
assert pair_geometry(a,a*0)==((1.,0.),0.,None)
raw=torch.stack((a,0*a,a))
value=torch.stack((a+b,b,2*b))
r,t=radial_split(torch,raw,value)
assert torch.equal(r+t,value) and torch.equal(r,torch.stack((a,0*a,0*a)))
assert torch.equal((raw*t).sum(-1),torch.zeros(3,dtype=torch.float64))
rows=[{
    "raw-output": pair_geometry(a,b),
    "encoder": pair_geometry(a,-a),
    "radial-encoder": pair_geometry(a,a),
    "tangential-encoder": pair_geometry(a,b),
    "stock_align": (0.,-1.), "raw_stock_align": (1.,0.),
    "lifted_cosine_terms": (1.,0.,-1.,-1.)
}]
result=aggregate(rows)
assert result["raw_interior_and_encoder_excluded"]==1
assert result["tangent_encoder_interior_and_encoder_excluded"]==1
assert result["geometry"]["encoder"]["negative_at_most_minus_095"]==1
assert result["geometry"]["radial-encoder"]["positive_at_least_095"]==1
assert result["geometry"]["raw-output"]["mean_gradient_squared_norms"]==[1.,1.]
print("E391 generated alignment, zero-origin radial split and signed census pass.")
