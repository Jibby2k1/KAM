"""Pure algebra controls for the three directions in E349."""
from math import sqrt
from unittest import TestCase,main

import numpy as np

from alignment_e349 import align, count_transitions, sign


class DirectionControl(TestCase):
    def test_clipped_weights_and_reversed_update(self):
        a, b = np.array([8.,0.]),np.array([-.6,.8])
        plain=a+b
        aux=.5*a+2*b
        aux*=sqrt(plain@plain)/sqrt(aux@aux)
        weights=tuple(w*sqrt(plain@plain)/sqrt((.5*a+2*b)@(.5*a+2*b)) for w in (.5,2.))
        scalar=-aux/2
        combined=scalar+.25*aux
        out=align(a,b,scalar,plain,aux,combined,a+b,weights=weights)
        self.assertEqual(out['directions']['auxiliary']['factor_signs'],['downhill','uphill'])
        self.assertEqual(out['directions']['complete_objective']['factor_signs'],['uphill','downhill'])
        self.assertEqual(out['directions']['actual_AdamW_step']['factor_signs'],['downhill','uphill'])
        self.assertAlmostEqual(out['factor_gradient_cosine'],-.6)
        for c in out['equal_effective_length_counterfactual_cosines']:
            self.assertAlmostEqual(c,sqrt(.2))
        self.assertEqual(out['analytic_applied_matches_measured_sign'],[True,True])

    def test_moment_history_controls_step_independently(self):
        g0,g1=np.eye(2)
        ref=g0+g1
        # Attainable Adam sign pattern after an earlier opposite first moment.
        first_moment=.9*(-g0-g1)+.1*ref
        second_moment=.999*np.ones(2)+.001*ref**2
        step=first_moment/(np.sqrt(second_moment)+1e-8)
        out=align(g0,g1,ref,ref,ref,1.25*ref,step)
        self.assertEqual(out['directions']['auxiliary']['factor_signs'],['downhill','downhill'])
        self.assertEqual(out['directions']['actual_AdamW_step']['factor_signs'],['uphill','uphill'])
        self.assertEqual(count_transitions([out],'auxiliary','actual_AdamW_step')['both-downhill']['other'],1)

    def test_undefined_zero_and_strict_resolution(self):
        zero=np.zeros(2)
        one=np.ones(2)
        out=align(zero,one,zero,one,one,.25*one,zero)
        self.assertEqual(out['directions']['actual_AdamW_step']['factor_signs'],['undefined']*2)
        self.assertEqual(out['directions']['auxiliary']['factor_signs'],['undefined','downhill'])
        self.assertEqual(sign(1e-7),'near-zero')
        self.assertEqual(sign(-1e-7),'near-zero')
        self.assertEqual(sign(1.01e-7),'downhill')

    def test_reject_bad_scope_and_composition(self):
        a=np.array([1.,0.])
        b=np.array([0.,1.])
        for bad in ([3.,1.], [1., 1., 1.], [float('nan'),1.]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                align(a,b,a,a+b,a+b,bad,a+b)


if __name__=='__main__':
    main(verbosity=2)
