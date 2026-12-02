"""Generated precision, exact-rational and no-output-larger-than-scalar fixtures."""
from argparse import ArgumentParser
from fractions import Fraction
from math import isclose, log
from pathlib import Path

from common import HERE, digest, read, require, write
from decomposition import ANCHORS, FIELDS, GRID, decompose, serialize


def generated(torch,device):
    v=[[0,2,-1,1,0],[.25,-.5,.75,.75,-.25],[0,0,0,0,0]]
    a=[[0,1,-2,0,1],[-.25,0,-1,0,1],[0,0,1,0,0]]
    b=[[1,2,0,1,-1],[0,1,0,-2,0],[0,1,0,0,0]]
    residual=[[0,-4,1,5,0],[1,0,-1,-1,0],[0,0,-1,0,2]]
    x,a,b,r=[torch.tensor(x,dtype=torch.bfloat16,device=device) for x in (v,a,b,residual)]
    return {'aa':x,'ab':x+a,'ba':x+b,'bb':x+a+b+r},torch.tensor([0,2,1],device=device,dtype=torch.long)


def reference(rows,gold):
    from math import exp,fsum,sqrt
    centered={k:[z-row[gold] for z in row] for k,row in rows.items()}
    def f(logits):
        m=max(logits)
        return m+log(fsum(exp(z-m) for z in logits))
    result={}
    for anchor,joint in (('aa','bb'),('bb','aa')):
        ai=centered[anchor]
        oi=centered[joint]
        counterfactual=[x+y-z for x,y,z in zip(centered['ab'],centered['ba'],ai,strict=True)]
        residual=[x-y for x,y in zip(oi,counterfactual,strict=True)]
        simple=f(centered['ab'])+f(centered['ba'])-f(ai)
        top=max(oi)
        baseline=max(counterfactual)
        i=oi.index(top)
        j=counterfactual.index(baseline)
        def sign_margin(values):
            best=max(z for i,z in enumerate(values) if i!=gold)
            return int(values[gold]>best)-int(values[gold]<best)
        result[anchor]=(simple-f(oi),simple-f(counterfactual),f(counterfactual)-f(oi),
                        sqrt(fsum(r*r for r in residual)/len(residual)),max(map(abs,residual)),
                        i!=j,i==gold,j==gold,oi.count(top)>1,counterfactual.count(baseline)>1,
                        sign_margin(oi)==sign_margin(counterfactual))
    return result


def compare_payload(left,right,tol):
    maximum=0.
    for a in ANCHORS:
        for f in FIELDS:
            for x,y in zip(left[a][f],right[a][f],strict=True):
                require(type(x)==type(y),'generated sufficient-stat dtype differs')
                if isinstance(x,bool):
                    require(x==y,'generated top/tie/greedy flag differs')
                else:
                    maximum=max(maximum,abs(x-y))
    require(maximum<=tol,'generated float64 scalar differs from reference')
    return maximum


def exact_cases(torch,lock):
    cases=[]
    # exp coordinates from E047 and a separate joint intervention.
    for g,a,b,actual in (([1,3,3],[1,1,3],[1,3,1],[1,1,1]),
                         ([2,3,3],[2,1,3],[2,3,1],[2,1,1]),
                         ([2,6,3],[2,3,3],[2,3,3],[2,Fraction(3,2),3]),
                         ([1,1,1],[2,2,2],[1,1,1],[2,2,2]),
                         ([2,3,3],[2,1,3],[2,3,1],[2,4,1])):
        scale=[Fraction(x)*Fraction(y)/Fraction(z) for x,y,z in zip(a,b,g,strict=True)]
        cells=dict(zip(GRID,[g,a,b,actual],strict=True))
        values,_=decompose(torch,{k:torch.tensor([[log(float(v)) for v in row]],dtype=torch.float64)
                                   for k,row in cells.items()},torch.tensor([0]),lock)
        payload=serialize(values)['aa']
        f=lambda row: sum(map(Fraction,row))/Fraction(row[0])
        expect_norm=log(float(f(a)*f(b)/(f(g)*f(scale))))
        expect_res=log(float(f(scale)/f(actual)))
        expect_actual=log(float(f(a)*f(b)/(f(g)*f(actual))))
        for key,x in (('normalization',expect_norm),('residual',expect_res),('actual',expect_actual)):
            require(isclose(payload[key][0],x,abs_tol=2e-15),'exact-rational NLL contrast differs')
        cases.append((expect_norm,expect_res,expect_actual))
    require(cases[0][0]>0 and cases[1][0]>0 and cases[2][0]<0 and cases[3]==(0.,0.,0.)
            and cases[4][1]<0,'generated E047, zero or nonadditive sign changed')
    return len(cases)


def external_reference(torch,lock):
    grid,gold=generated(torch,'cpu')
    base=serialize(decompose(torch,grid,gold,lock)[0])
    ref={a:{f:[] for f in FIELDS} for a in ANCHORS}
    for i,g in enumerate(gold.tolist()):
        wanted=reference({k:grid[k][i].tolist() for k in GRID},g)
        for a in ANCHORS:
            for f,x in zip(FIELDS,wanted[a],strict=True):
                ref[a][f].append(x)
    actual=compare_payload(base,ref,lock['float64_numerical_max_abs_closure_error'])
    offsets={'aa':3.,'ab':-6.,'ba':.125,'bb':-4.25}
    shifted={k:grid[k].double()+offsets[k] for k in GRID}
    compare_payload(base,serialize(decompose(torch,shifted,gold,lock)[0]),0)
    return actual


def device_fixture(torch,lock):
    cpu,gold=generated(torch,'cpu')
    cuda,target=generated(torch,'cuda')
    ref=serialize(decompose(torch,cpu,gold,lock)[0])
    output=serialize(decompose(torch,cuda,target,lock)[0])
    return compare_payload(output,ref,lock['generated_cuda_cpu_sufficient_stat_max_error'])


def main(output):
    import torch
    lock=read(HERE/'DECOMPOSITION_LOCK.json')
    receipt={'generated_only':True,'weights_loaded':False,'native_opened':False,
             'protocol_sha256':digest(HERE/'DECOMPOSITION_PROTOCOL.md'),'lock_sha256':digest(HERE/'DECOMPOSITION_LOCK.json'),
             'exact_rational_witnesses':exact_cases(torch,lock),
             'independent_cpu_math_max_abs_error':external_reference(torch,lock),
             'independent_gauges_bit_identical':True,'leader_and_exact_tie_reference':True,'passed':True}
    print('E200 generated CPU fixture',write(output,receipt,sync=True))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
