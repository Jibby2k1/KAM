"""Generated exact field and optimizer checks for the normalization intervention."""
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main
import sys

import torch

from step_e356 import ACTIVE, ARMS, exact, prepare, raw_vjps, train_step, vector


def normalized(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-6)


class ToyEncoder(torch.nn.Linear):
    def forward(self,x):
        return super().forward(x).unsqueeze(1)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prior=torch.nn.Parameter(torch.tensor(.25))
        self.encoder=ToyEncoder(9,4,bias=True)


def prediction(feature,y,prior,_ridge):
    # Prefix-only synthetic recurrence, with time zero independent of every label.
    past=torch.cat((torch.zeros_like(y[:,:1]),y[:,:-1].cumsum(1)),1)
    return feature[...,0]*past+feature[...,2]+prior,torch.zeros((1,),dtype=torch.int32)


def source_predictor(model,x,y,adaptive):
    z=model.encoder(x.flatten(0,1))[:,-1]
    h=adaptive.normalize(z.reshape(*x.shape[:-1],4))*(x[...,4:8]!=6).any(-1,keepdim=True)
    p,info=adaptive.batch_solve(h,y,model.prior,adaptive.RIDGE)
    return p,h,info


class Fixtures(TestCase):
    @classmethod
    def setUpClass(cls):
        earlier=Path(__file__).resolve().parents[1]/'factor_gradient_balance_e340'/'training-stage-v1'
        sys.path.insert(0,str(earlier))
        import source_e340
        import step_e340

        cls.policy=source_e340.plan()
        cls.inherited=step_e340
        cls.api=SimpleNamespace(normalize=normalized,batch_solve=prediction,RIDGE=.25)
        rng=torch.Generator().manual_seed(356173)
        cls.x=torch.rand(6,12,9,generator=rng).mul(3).sub(1)
        cls.x[0,0,4:8]=6
        cls.y=torch.randn(6,12,generator=rng)
        cls.t=normalized(torch.randn(6,12,4,generator=rng))
        cls.t[0,0]=0

    def test_exact_double_real_witness_and_clamp_below_cutoff(self):
        z=torch.tensor([[3.,4.,0.,12.]],dtype=torch.float64,requires_grad=True)
        q=(normalized(z)[0,0]-2*normalized(z)[0,1])
        g,=torch.autograd.grad(q,(z,),retain_graph=True)
        rational=[Fraction(5,13**3)*k for k in (0,12)]
        self.assertEqual(rational,[Fraction(0),Fraction(60,2197)])
        self.assertTrue(torch.allclose(g[0,2:],torch.tensor([float(r) for r in rational],dtype=torch.float64),
                                       rtol=2e-15,atol=0))
        tiny=torch.tensor([[1e-8,2e-8,3e-8,4e-8]],dtype=torch.float64,requires_grad=True)
        small_g,=torch.autograd.grad(normalized(tiny)[0,0],(tiny,))
        self.assertEqual(small_g[0,2:].tolist(),[0.,0.])

    def test_cross_decomposition_and_each_stock_cotangent(self):
        z=torch.tensor([[.75,-.25,.125,1.5],[.25,.75,-.625,.125]],requires_grad=True)
        target=torch.tensor([[.1,-.2,.3,-.75],[.1,.5,.75,.4]])
        feature=normalized(z)
        loss,g,cross,components=raw_vjps(z,feature,target)
        freqs=z.detach().double()
        r=freqs.norm(dim=-1,keepdim=True)
        v=2*(feature-target).detach().double()/len(z)
        expected=torch.cat((-(v[:,2:]*freqs[:,2:]).sum(-1,keepdim=True)*freqs[:,:2]/r.pow(3),
                            -(v[:,:2]*freqs[:,:2]).sum(-1,keepdim=True)*freqs[:,2:]/r.pow(3)),1)
        self.assertTrue(torch.allclose(cross.double(),expected,rtol=2e-6,atol=1e-8))
        self.assertTrue(torch.allclose(g,components[0]+components[1],rtol=2e-6,atol=1e-7))
        self.assertEqual(loss.dtype,torch.float32)

    def test_off_path_norm_and_forward_are_exact_in_both_modified_arms(self):
        torch.manual_seed(356151)
        m=Toy()
        native,block,amplify=[prepare(m,self.x,self.y,self.t,self.api,k,self.policy['instrument'],audit_prior=True)
                              for k in ARMS]
        self.assertEqual([v.reason for v in (native,block,amplify)],[ACTIVE]*3)
        self.assertTrue(exact(native.loss,block.loss) and exact(native.loss,amplify.loss))
        original_prediction,original_feature,_=source_predictor(m,self.x,self.y,self.api)
        self.assertTrue(exact(original_prediction,native.predicted) and exact(original_feature,native.feature))
        self.assertTrue(exact(block.predicted,amplify.predicted))
        self.assertTrue((native.feature[0,0]==0).all())
        encoder=tuple(m.encoder.parameters())
        native_grad,blocked_grad,amplified_grad=[vector(rec.loss,encoder) for rec in (native,block,amplify)]
        self.assertGreater(float((native_grad-blocked_grad).norm()),0.)
        self.assertGreater(float((blocked_grad-amplified_grad).norm()),0.)
        for item in (block,amplify):
            self.assertLess(abs(item.actual_norm-item.reference_norm),2e-5*item.reference_norm)

    def test_native_training_replays_parent_gradient_model_and_optimizer(self):
        torch.manual_seed(356157)
        stock=Toy()
        instrumented=Toy()
        instrumented.load_state_dict(stock.state_dict())
        opts=[torch.optim.AdamW(m.parameters(),lr=.003) for m in (stock,instrumented)]
        for _ in range(4):
            opts[0].zero_grad(set_to_none=True)
            out=self.inherited.prepare(stock,source_predictor,self.x,self.y,self.t,self.api,'native_teacher',self.policy)
            out.loss.backward()
            opts[0].step()
            observed=train_step(instrumented,opts[1],(self.x,self.y,self.t),self.api,'native_teacher',
                                self.policy['instrument'],audit_prior=True)
            self.assertTrue(exact(out.loss,observed.loss))
            for a,b in zip(stock.parameters(),instrumented.parameters(),strict=True):
                self.assertTrue(exact(a,b) and exact(a.grad,b.grad))
                for k in opts[0].state[a]:
                    self.assertTrue(exact(opts[0].state[a][k],opts[1].state[b][k]))


if __name__=='__main__':
    torch.set_num_threads(1)
    main(verbosity=2)
