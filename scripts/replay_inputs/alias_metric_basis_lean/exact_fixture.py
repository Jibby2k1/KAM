"""Exact generated matrix and fixed-key witnesses for the E394 algebra."""
from fractions import Fraction
from itertools import product
import json


def transpose(x):
    return tuple(zip(*x))


def mm(a,b):
    return tuple(tuple(sum(x*y for x,y in zip(row,col))
                       for col in transpose(b)) for row in a)


def sub(a,b):
    return tuple(tuple(x-y for x,y in zip(u,v))
                 for u,v in zip(a,b))


def signed(q,k,n):
    return mm(transpose(q),sub(k,n))


def main():
    I=((1,0),(0,1))
    N=((0,0),(0,0))
    # Independent bases where unaligned row dot picks the opposite positive.
    A=((0,1),(1,0))
    B=I
    target=(0,1)
    raw=mm(mm(I,A),transpose(mm(I,B)))
    restore=mm(mm(mm(I,A),signed(mm(I,A),mm(I,B),mm(N,B))),transpose(mm(I,B)))
    strict=lambda values:sum(row[t]>row[1-t] for row,t in zip(values,target))
    assert signed(I,I,N)==I and restore==I
    assert strict(raw)==0 and strict(restore)==2
    rotations=((I,A),(((0,-1),(1,0)),((-1,0),(0,1))))
    q=((Fraction(1,3),Fraction(5,2)),(Fraction(3,4),Fraction(1,7)))
    k=((Fraction(-2,9),Fraction(1,2)),(Fraction(4,9),Fraction(2,7)))
    for a,b in rotations:
        assert mm(a,transpose(a))==I and mm(b,transpose(b))==I
        assert signed(mm(q,a),mm(k,b),mm(N,b))==mm(mm(transpose(a),signed(q,k,N)),b)
        assert mm(mm(mm(q,a),mm(transpose(a),b)),transpose(mm(k,b)))==mm(q,transpose(k))
    caps=[int(sel==a)+int(sel==b) for a,b,sel in product(range(6),repeat=3) if a!=b]
    assert len(caps)==180 and max(caps)==1
    print(json.dumps({"basis_changed_raw_correct":strict(raw),"relative_basis_restored_correct":strict(restore),
                      "canonical_candidates":2,"exact_signed_moment_frames":len(rotations),
                      "six_choice_distinct_dictionary_prediction_cases":len(caps),
                      "key_only_correct_count_upper_per_pair":max(caps)},sort_keys=True,indent=2))


if __name__=="__main__":
    main()
