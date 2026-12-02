"""Exact rational replay of affine moment transport and insufficient diagonals."""

from fractions import Fraction as Q
from itertools import product
import json
from random import Random


def history(weights_first, weights_second, samples):
    assert len(weights_first)==len(weights_second)==len(samples)
    means = [sum((a * row[j] for a,row in zip(weights_first,samples)),Q(0)) for j in (0,1)]
    gram = [[sum((a * row[j] * row[k] for a,row in zip(weights_second,samples)),Q(0))
             for k in (0,1)] for j in (0,1)]
    return (*means,gram[0][0],gram[0][1],gram[1][1])


def shear(mu, samples):
    return tuple((head-mu*bias,bias) for head,bias in samples)


def transport(mu, moments):
    head, bias, head2, cross, bias2 = moments
    return head-mu*bias,bias,head2-2*mu*cross+mu*mu*bias2,cross-mu*bias2,bias2


def blend(first,second,x,y):
    return tuple(t*a+(1-t)*b for t,a,b in zip((first,first,second,second,second),x,y))


def verify(wf, ws, base, mu, delta, beta1, beta2, new):
    original = history(wf,ws,base)
    once = history(wf,ws,shear(mu,base))
    twice = history(wf,ws,shear(delta,shear(mu,base)))
    assert once==transport(mu,original)
    assert twice==transport(delta,once)==transport(mu+delta,original)
    assert transport(-mu,once)==original
    if all(w>=0 for w in ws):
        assert once[2]>=0 and twice[2]>=0
    assert once[2]*once[4]-once[3]**2==original[2]*original[4]-original[3]**2

    y=history((Q(1),),(Q(1),),(new,))
    updated=blend(beta1,beta2,original,y)
    ema_after=transport(mu,updated)
    moved_first=blend(beta1,beta2,once,transport(mu,y))
    weighted_batch=history(tuple(beta1*x for x in wf)+(1-beta1,),
                           tuple(beta2*x for x in ws)+(1-beta2,),shear(mu,(*base,new)))
    assert ema_after==moved_first==weighted_batch
    # Independent check of the covector pairing in this scalar coordinate.
    step_w, step_b = new
    for (head,bias),(shifted,_) in zip(base,shear(mu,base)):
        assert head*step_w+bias*step_b==shifted*step_w+bias*(step_b+mu*step_w)


def main():
    opposite = ((Q(1),Q(-1)),(Q(-1),Q(1)))
    same = ((Q(1),Q(1)),(Q(-1),Q(-1)))
    w=(Q(1,2),Q(1,2))
    m1,m2=(history(w,w,v) for v in (same,opposite))
    assert m1[:3]==m2[:3]==(0,0,1) and m1[4]==m2[4]==1
    assert (m1[3],m2[3])==(1,-1)
    shifted = tuple(history(w,w,shear(Q(1),a))[2] for a in (same,opposite))
    assert shifted==(0,4)

    roster = []
    for h0,h1,b0,b1 in product((-1,0,1),repeat=4):
        samples = ((Q(h0),Q(b0)),(Q(h1),Q(b1)))
        for mu, delta in ((Q(-2),Q(3)),(Q(-1,3),Q(2,5)),(Q(0),Q(0)),(Q(1),Q(-1))):
            roster.append((w,(Q(2,3),Q(1,3)),samples,mu,delta,Q(1,4),Q(1,9),(Q(1),Q(3))))

    rng=Random(409217)

    def scalar():
        return Q(rng.randrange(-15,16),rng.randrange(1,10))

    for index in range(1024):
        n=rng.randrange(13)
        first=tuple(abs(scalar()) for _ in range(n))
        second=tuple(abs(scalar()) if index % 2 else scalar() for _ in range(n))
        roster.append((first,second,tuple((scalar(),scalar()) for _ in range(n)),scalar(),scalar(),
                       Q(rng.randrange(10),10),Q(rng.randrange(10),10),(scalar(),scalar())))
    for row in roster:
        verify(*row)
    result={
        "fixed_rational_coordinate_histories":len(roster),
        "generated_only":True,
        "nonnegative_second_weight_cases":sum(all(x>=0 for x in row[1]) for row in roster),
        "distinct_first_and_second_weights_exercised":True,
        "signed_second_moment_arithmetic_checked":True,
        "opposite_cross_witness_cross":[int(m1[3]),int(m2[3])],
        "opposite_cross_witness_new_second":[int(x) for x in shifted],
        "coordinate_composition_reversal_and_EMA_arithmetic_checked":True,
    }
    print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
