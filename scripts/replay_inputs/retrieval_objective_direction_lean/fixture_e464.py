"""Independent exact rational coefficients and 75-digit Decimal stationary solver."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product
from json import dumps

KEYS=(2,1,0,-1,-2,-33)
GOLD=(frozenset((0,1,5)),frozenset((2,3,4,5)))
EXCLUSIVE=(GOLD[0]-GOLD[1],GOLD[1]-GOLD[0])
GAPS=tuple(KEYS[a]-KEYS[b] for a,b in product(*map(sorted,EXCLUSIVE)))


def stock_branch(w,sign,selected):
    features=[sign*k for k in KEYS]
    weights=[(w*k).exp() for k in features]
    partition=sum(weights)
    mean_gold=sum(features[i] for i in selected)/D(len(selected))
    loss=partition.ln()-w*mean_gold
    derivative=sum(k*p for k,p in zip(features,weights))/partition-mean_gold
    return loss,derivative


def both_objectives(w,sign,coefficient,ridge):
    loss=grad=D(0)
    for q,gold in zip((1,-1),GOLD):
        branch,df=stock_branch(w,q,gold)
        loss+=branch/2
        grad+=df/2
    for gap in GAPS:
        exp=(sign*gap*w).exp()
        loss+=coefficient*(1+exp).ln()/len(GAPS)
        grad+=coefficient*sign*gap*exp/(1+exp)/len(GAPS)
    return loss+ridge*w*w/2,grad+ridge*w


def fixed_minimum(sign,coef,ridge):
    def f(x):
        return both_objectives(x,sign,coef,ridge)[1]
    left,right=D(-2),D(2)
    assert f(left)<0<f(right)
    if abs(f(D(0)))<D('1e-72'):
        return D(0)
    for _ in range(190):
        middle=(right+left)/2
        if f(middle)<0:
            left=middle
        else:
            right=middle
    return (left+right)/2


def strict_and_complete(w):
    fields=tuple(tuple(q*k*w for k in KEYS) for q in (1,-1))
    strict=all(fields[0][a]>fields[0][b] and fields[1][b]>fields[1][a]
               for a,b in product(*EXCLUSIVE))
    complete=all(set(gold)<=set(sorted(range(len(KEYS)),key=lambda i:(-field[i],i))[:5])
                 for gold,field in zip(GOLD,fields))
    return strict,complete


def rational_identity():
    avg=lambda indices:sum(F(KEYS[j]) for j in indices)/len(indices)
    assert tuple(map(avg,GOLD))==(-10,-9)
    stock=-(avg(GOLD[0])-avg(GOLD[1]))/2
    aligned=-F(sum(GAPS),2*len(GAPS))
    assert stock==F(1,2) and aligned==F(-5,4)
    assert -stock/aligned==F(2,5)
    assert -(avg(EXCLUSIVE[0])-avg(EXCLUSIVE[1]))/2==F(-5,4)
    assert stock==F(-7,8)-F(-33,24)
    for w in (F(-1),F(-1,1000000),F(0),F(1,1000000),F(1),F(12,7)):
        assert strict_and_complete(w)==(w>0,False)
    return stock,aligned


def main():
    stock,aligned=rational_identity()
    coef=tuple(map(D,('0','0.39999999','0.4','0.40000001','0.7')))
    ridge=tuple(map(D,('0.000001','0.1','1','10')))
    cases=[]
    roots={}
    with localcontext() as ctx:
        ctx.prec=75
        for sign,coefficient,eta in product((-1,1),coef,ridge):
            minimizer=fixed_minimum(sign,coefficient,eta)
            expected=F(1,2)+F(coefficient)*sign*F(5,4)
            assert abs(both_objectives(D(0),sign,coefficient,eta)[1]-D(expected.numerator)/D(expected.denominator))<D('1e-72')
            assert (minimizer>0)-(minimizer<0)==(expected<0)-(expected>0)
            loss,residual=both_objectives(minimizer,sign,coefficient,eta)
            assert abs(residual)<D('1e-52')
            assert loss<min(both_objectives(minimizer+h,sign,coefficient,eta)[0] for h in (D('-1e-8'),D('1e-8')))
            assert strict_and_complete(minimizer)==(minimizer>0,False)
            cases.append((sign,str(coefficient),str(eta)))
            if sign==-1 and eta==D('0.1'):
                roots[str(coefficient)]=f'{minimizer:.16E}' if minimizer else '0'
    result={'study':'kam-e464-exact-and-high-precision-objective-fixture-v1','all_exclusive_gaps':GAPS,
            'rational_zero_derivatives':{'ordinary':str(stock),'aligned':str(aligned),'swapped':str(-aligned)},
            'exact_ordinary_slope_when_common_gold_removed':'-5/4','strict_threshold':'2/5',
            'decimal_precision_digits':75,'prespecified_stationary_cases':len(cases),
            'max_derivative_residual_admitted':'1e-52','aligned_eta_point_one_selected_stationary_weights':roots,
            'strict_and_stable_top_five_checked':True,'native_model_or_scores_opened':False}
    print(dumps(result,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
