"""Exact affine factor decomposition and recurrence threshold controls."""
import torch
from run_e404 import AGES, ROWS, weights, reduce, inner

t=torch.float64
h=torch.tensor([[2.,1.,0.],[4.,2.,0.],[6.,3.,0.]],dtype=t)
mu=torch.zeros(3,dtype=t)
value=(torch.tensor([[1.,2.],[-2.,1.],[1.,1.]],dtype=t),
       torch.tensor([[-1.,2.],[-1.,-1.],[-2.,1.]],dtype=t))
real=weights(h,value,mu)
center=weights(h,value,h.mean(0))
assert all(torch.equal(g,c+v.sum(0)[:,None]*h.mean(0)) for g,c,v in zip(real,center,value))
assert inner(torch.tensor([1.,0.]),torch.tensor([-1.,0.]))==-1
row={"cosines":{"fixed":-.98,"independent":.02,"test-mean":0.,"norm-placebo":-.98},
     "norms":{k:[1.,1.] for k in ROWS},"reference_to_test_mu":1.,"refer_to_estimated_mu":1.,"estimated_to_test_mu":.2}
report=reduce({age:[row]*5 for age in AGES})
assert report["late_eligible"]==20 and report["passes_drift_diagnosis"]
bad=row|{"cosines":row["cosines"]|{"norm-placebo":.01}}
assert not reduce({age:[bad]*5 for age in AGES})["passes_drift_diagnosis"]
print("E404 generated exact hidden-mean pullback and recurrent diagnostic gates pass.")
