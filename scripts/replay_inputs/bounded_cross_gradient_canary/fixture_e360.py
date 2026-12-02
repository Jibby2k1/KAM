"""Independent exact radial bounds and generated Torch intervention checks."""
from fractions import Fraction as F
from itertools import product
from types import SimpleNamespace
from unittest import TestCase, main

import torch

from bounded_cross_e360 import strength
from step_e360 import ACTIVE, ARMS, exact, prepare, vector


class Encoder(torch.nn.Linear):
    def forward(self, x):
        return super().forward(x).unsqueeze(1)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prior = torch.nn.Parameter(torch.tensor(.25))
        self.encoder = Encoder(9, 4, bias=True)


def normalized(x):
    return x/x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def prediction(feature, y, prior, _ridge):
    past=torch.cat((torch.zeros_like(y[:,:1]), y[:,:-1].cumsum(1)), 1)
    return feature[...,0]*past+feature[...,2]+prior,torch.zeros((1,), dtype=torch.int32)


def sqnorm(vector):
    return sum(x*x for x in vector)


class Fixtures(TestCase):
    def test_radial_bounds_on_exact_rational_vectors(self):
        # All of these are rational unit directions, including the collinear extremes.
        rotations = [(F(1), F(0)), (F(-1), F(0)), (F(0), F(1)),
                     (F(3,5), F(4,5)), (F(-3,5), F(4,5))]
        for reference, cross, (a,b) in product(map(F,(1,2,8,16)),map(F,(0,1,4,16,256)),rotations):
            cap = min(F(1), reference/(2*cross)) if cross else F(1)
            with self.subTest(reference=reference,cross=cross,cosine=a):
                self.assertEqual(strength(float(reference),float(cross)),float(cap))
                self.assertLessEqual((reference/2)**2,sqnorm((reference+cap*cross*a,cap*cross*b)))
                self.assertGreaterEqual((3*reference/2)**2,sqnorm((reference+cap*cross*a,cap*cross*b)))

    def test_invalid_norms_and_full_strength_cases(self):
        self.assertEqual(strength(0.,0.),1.)
        self.assertEqual(strength(1.,.25),1.)
        self.assertEqual(strength(1.,8.),.0625)
        for pair in ((-1.,1.),(1.,-1.),(float('inf'),1.),(1.,float('nan'))):
            with self.assertRaises(ValueError):
                strength(*pair)

    def test_exact_same_state_forward_and_norm_matched_separated_directions(self):
        torch.manual_seed(360173)
        model=Model()
        x=torch.rand(6,12,9).mul(3).sub(1)
        x[0,0,4:8]=6
        y=torch.randn(6,12)
        teacher=normalized(torch.randn(6,12,4))
        teacher[0,0]=0
        api=SimpleNamespace(normalize=normalized,batch_solve=prediction,RIDGE=.25)
        policy={'min_norm':1.e-12,'min_global_scale':.25,'max_global_scale':4.,
                'min_edit_delta_relative':.02,'norm_abs_tolerance':1.e-12,'norm_rtol':2.e-5}
        native,low,high=[prepare(model,x,y,teacher,api,k,policy,audit_prior=True) for k in ARMS]
        self.assertEqual([v.reason for v in (native,low,high)],[ACTIVE]*3)
        self.assertTrue(exact(native.loss,low.loss) and exact(native.loss,high.loss))
        self.assertTrue(exact(native.predicted,low.predicted) and exact(low.feature,high.feature))
        self.assertTrue((native.feature[0,0]==0).all())
        self.assertEqual(len({np.strength for np in (native,low,high)}),1)
        self.assertGreater(native.cross_pullback_norm,0.)
        self.assertLessEqual(native.strength*native.cross_pullback_norm,.5*native.reference_norm+1e-15)
        encoder=tuple(model.encoder.parameters())
        g0,g1=[vector(result.loss,encoder) for result in (low,high)]
        self.assertGreater(float((g0-g1).norm()),0.)
        for result in (low,high):
            self.assertLess(abs(result.actual_norm-result.reference_norm),2e-5*result.reference_norm)
        altered=y.clone()
        altered[:,2]+=16
        control=prepare(model,x,altered,teacher,api,ARMS[0],policy)
        self.assertTrue(exact(native.predicted[:,:3],control.predicted[:,:3]))


if __name__=='__main__':
    torch.set_num_threads(1)
    main(verbosity=2)
