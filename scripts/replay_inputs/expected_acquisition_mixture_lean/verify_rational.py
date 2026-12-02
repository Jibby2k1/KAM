"""Independent exhaustive exact-rational endpoint and transfer fixtures."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json


def avg(w,a,b):
    return (1-w)*a+w*b


def main():
    cases=transfer=pair_cases=finite=0
    targets=(Q(0),Q(3,200),Q(1,32))
    endpoints=(Q(-1,20),Q(0),Q(1,100),Q(1,50),Q(1,10))
    error=(Q(-1,125),Q(-1,500),Q(0),Q(1,250))
    for a,b,t in product(endpoints,endpoints,targets):
        if not a<b or not a<=t<=b:
            continue
        w=(t-a)/(b-a)
        assert 0<=w<=1 and avg(w,a,b)==t
        cases+=1
        for lo,hi in product(error,repeat=2):
            g=avg(w,a+lo,b+hi)
            radius=avg(w,abs(lo),abs(hi))
            assert g-t==avg(w,lo,hi) and abs(g-t)<=radius
            transfer+=1
            for k in error:
                assert abs(g-(t+k))<=radius+abs(k)
                pair_cases+=1
        for r0,r1 in product(endpoints,repeat=2):
            assert avg(w,r0,r1)==r0+(r1-r0)/(b-a)*(t-a)
            mass=(Q(1,7),Q(2,7),Q(4,7))
            ys=(r0,t,b)
            zs=(r1,a,t)
            assert sum(p*avg(w,y,z) for p,y,z in zip(mass,ys,zs))==avg(
                w,sum(p*y for p,y in zip(mass,ys)),sum(p*z for p,z in zip(mass,zs)))
            finite+=1
    a,b=Q(1,3),Q(2,3)
    assert avg(Q(1,2),a,b)**2 > a*b
    receipt={"exact_calibration_brackets":cases, "exact_endpoint_transfer_checks":transfer,
             "exact_pair_error_checks":pair_cases, "old_loss_and_finite_expectation_checks":finite,
             "arithmetic_witness_probability_pooling":True, "model_or_native_data_opened":False}
    pin_path=Path(__file__).resolve().parent/"rational-fixture.json"
    if pin_path.exists():
        assert json.loads(pin_path.read_bytes())==receipt
    print(json.dumps(receipt,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
