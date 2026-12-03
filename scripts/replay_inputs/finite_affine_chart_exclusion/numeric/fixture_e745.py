from fractions import Fraction as F
import json
import math

import numpy as np

from box_e745 import cert

def array(v):
    return np.asarray(v,dtype="<f8")

p=array([.5,.5])
proj=array([[1.]])
basic=cert(array([[-1.],[1.]]),array([[-1.],[1.]]),proj,p,1.,array([.7]),.25)
assert basic.any_shift_excluded==(True,True,False)
assert basic.zero_shift_excluded==basic.any_shift_excluded
assert math.tanh(1.)>.7 and math.tanh(.5)<.63
shift=cert(array([[100.],[101.]]),array([[0.],[1.]]),proj,p,1.,array([.25]),.5)
assert shift.any_shift_excluded[0] and not shift.zero_shift_excluded[0]
assert (1/(1+math.exp(-.5)))-.5 < .9*.25
zero=cert(array([[-1.],[1.]]),array([[-1.],[1.]]),proj,p,1.,array([5e-7]),.25)
assert not zero.eligible and zero.any_shift_excluded==(False,)*3
# Independent evaluation of every signed query on a rational grid for all
# certified exclusions. All ingredient matrices remain synthetic.
trials=0
for target_value in (.08,.14,.25,.42,.65,.9):
    t=F(target_value)
    record=cert(array([[-1.],[0.],[1.]]),array([[-1.],[0.],[1.]]),proj,array([.25,.5,.25]),
                1.,array([target_value]),.125)
    for multiplier, excluded in zip(record.factors,record.any_shift_excluded,strict=True):
        if excluded:
            for j in range(-50,51):
                q=j/50*.125*multiplier
                exact_real=(math.exp(q)-math.exp(-q))/(2+math.exp(q)+math.exp(-q))
                assert exact_real<float(F(9,10)*t)
                trials+=1
print(json.dumps({"sampled_rational_queries_checked":trials,"sharp_two_slot_exclusion":True,
                  "one_shift_strictly_strengthens_bound":True,"small_target_stays_unresolved":True},
                 sort_keys=True,separators=(",",":")))
