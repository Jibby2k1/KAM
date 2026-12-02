"""Independent rational enumeration using a physical signed endpoint quantizer."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from math import floor


def grid(x, delta, phase):
    return delta*floor(x/delta + phase)


def endpoints(v, delta, t, phase):
    # Place the smaller unquantized endpoint at a negative integral bin and
    # expose it to one common phase. Keep the correspondence to signed angle.
    center=-17*delta+t*abs(v)
    return grid(center+t*v,delta,phase),grid(center-t*v,delta,phase)


def raw(v,delta,t,width):
    result=[]
    for tick in range(width):
        plus,minus=endpoints(v,delta,t,Q(tick,width))
        result.append((plus-minus)/(2*t))
    return result


def average(z):
    return sum(z)/len(z)


def main():
    regimes=0; unique_integer_phases=0; signed_phases=0; small=0; exact_boundary=0
    for width in range(1,21):
        for length in range(4*width+3):
            lo,rem=divmod(length,width)
            d=Q(length,width); delta=Q(7,16); t=Q(3,20)
            expected=Counter({lo:width-rem})
            if rem:
                expected[lo+1]=rem
            crossed=Counter(floor(-17+Q(k,width)+d)-floor(-17+Q(k,width)) for k in range(width))
            assert crossed==expected
            unique_integer_phases+=width
            for sign in (-1,1):
                v=sign*d*delta/(2*t)
                realized=raw(v,delta,t,width)
                m=average(realized); m2=average([s*s for s in realized])
                r=Q(rem,width)
                assert m==v and m2==v*v+(delta**2*r*(1-r))/(4*t*t)
                assert average([(s-v)**2 for s in realized])==m2-v*v
                if 2*t*abs(v)<=delta:
                    assert m2==delta*abs(v)/(2*t)
                    half=raw(v,delta,t/2,2*width)
                    assert average([s*s for s in half])==2*m2
                    small+=1
                signed_phases+=len(realized)
            exact_boundary+=int(rem==0)
            regimes+=1
    v=Q(1); delta=Q(1); t=Q(1)
    assert raw(v,delta,t,10)==raw(v,delta,t/2,10)==[1]*10

    # Two coordinates can have the same scalar laws yet different categorical
    # covariance because their phases are coupled differently.
    responses=raw(Q(1,2),delta,Q(1,2),2)
    assert responses==[0,1]
    centered=lambda a,b:(a-b)**2/4
    same=average([centered(r,r) for r in responses])
    independent=average([centered(a,b) for a,b in product(responses,repeat=2)])
    assert same==0 and independent==Q(1,8)

    print(json.dumps({'generated_only':True,'phase_widths':20,'distinct_bin_spread_regimes':regimes,
        'unsigned_integer_phase_evaluations':unique_integer_phases,'signed_rational_phase_evaluations':signed_phases,
        'whole_bin_boundary_regimes':exact_boundary,'sub_bin_mean_variance_and_halving_regimes_signed':small,
        'multibin_counterexample_second_moment_halving_ratio':1,
        'centered_two_class_covariance_same_phase_vs_independent':[str(same),str(independent)]},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
