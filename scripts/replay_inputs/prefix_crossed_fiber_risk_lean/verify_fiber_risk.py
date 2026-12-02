"""Exact rational conditional-risk replay with adaptive predictors and signed-leak witness."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
import json


BITS = tuple(product((0, 1), repeat=4))
HISTORIES = (
    (),
    (Q(2, 3),),
    (Q(-2), Q(3, 5)),
    (Q(-4, 5), Q(3), Q(5, 4)),
)


def permitted(event):
    history, (a,b,c,d), _ = event
    return history, a, a ^ c, b ^ d


def twist(event):
    history, (a,b,c,d), hidden = event
    return history, (a, 1-b, c, 1-d), hidden


def signal_sign(event):
    a,b,_,_ = event[1]
    return 1-2*(a ^ b)


def amplitude(event, learned):
    history, a, c, d = permitted(event)
    # A strict-prefix state updated sequentially before observing the current sign.
    state = Q(1, 4)
    for t in history:
        state = (state + 2*t)/3
    learned_amplitude = state + 1 + a + Q(c-d,7)
    return learned_amplitude if learned else learned_amplitude + event[2]


def forecast(info, mode, oracle_amplitude):
    history, a, c, d = info
    state = Q(a-c, 5)
    for prev in history:
        state = (2*state + prev)/3
    if mode == 0:
        return 0
    if mode == 1:
        return state + c + d
    if mode == 2:
        return oracle_amplitude
    return -oracle_amplitude / 3 + Q(a+d, 8)


def main():
    worlds = tuple(product(HISTORIES, BITS, (Q(-1, 3), Q(0), Q(2, 5))))
    weights = {ev:Q(1+len(permitted(ev)[0])+permitted(ev)[1]+2*permitted(ev)[2] +
                        3*permitted(ev)[3]+4*abs(ev[2]))
               for ev in worlds}
    normalizer = sum(weights.values())
    fiber = defaultdict(list)
    for ev in worlds:
        after = twist(ev)
        assert twist(after) == ev and ev != after
        assert weights[ev] == weights[after] and permitted(ev) == permitted(after)
        assert signal_sign(ev) == -signal_sign(after)
        assert (ev[1][2] ^ ev[1][3]) ^ (after[1][2] ^ after[1][3]) == 1
        fiber[permitted(ev)].append(ev)
    assert len(fiber) == 32 and normalizer > 0
    checked=0
    unconditional=0
    for learned, mode in product((False,True),range(4)):
        direct_global=0
        sum_baseline=0
        excess=0
        for condition, bucket in fiber.items():
            mass=sum(weights[e] for e in bucket)
            f=forecast(condition,mode,amplitude(bucket[0],True))
            targets={e:signal_sign(e)*amplitude(e,learned) for e in bucket}
            assert sum(weights[e]*targets[e] for e in bucket) == 0
            assert sum(weights[e] for e in bucket if signal_sign(e)>0)==mass/2
            conditional_risk=sum(weights[e]*(targets[e]-f)**2 for e in bucket)/mass
            second_moment=sum(weights[e]*amplitude(e,learned)**2 for e in bucket)/mass
            assert conditional_risk==second_moment+f*f
            assert (conditional_risk<=second_moment)==(f==0)
            if learned:
                assert second_moment==amplitude(bucket[0],True)**2
            direct_global+=mass*conditional_risk/normalizer
            sum_baseline+=mass*second_moment/normalizer
            excess+=mass*f*f/normalizer
            checked+=1
        assert direct_global==sum_baseline+excess
        unconditional+=1
    y={0:Q(2),1:Q(-2)}
    zero=sum(v*v/2 for v in y.values())
    leaked=sum((v-y[k])**2/2 for k,v in y.items())
    assert zero==4 and leaked==0 and y[0]!=y[1]
    print(json.dumps({
        'worlds':len(worlds),'positive_mass_history_and_crossed_fibers':len(fiber),
        'exact_fiber_risk_identity_checks':checked,'unconditional_risk_checks':unconditional,
        'predictor_maps':4,'amplitude_known_or_hidden_regimes':2,
        'per_fiber_weighted_sign_balance_verified':True,
        'current_response_leak_witness':{'zero_prediction_risk':str(zero),'leaked_prediction_risk':str(leaked)}
    },sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
