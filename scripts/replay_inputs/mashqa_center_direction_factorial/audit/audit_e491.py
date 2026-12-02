"""Independent source-only checks for the locked E491 factorial implementation."""
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np


def independent(v,s):
    first,second,current_first,current_second=(tuple(F(float(x)) for x in row) for row in v)
    old=tuple(map(tuple,zip(first,second,strict=True)))
    new=tuple(map(tuple,zip(current_first,current_second,strict=True)))
    supported=tuple(tuple(sorted(x)) for x in s)
    left,right=(set(x) for x in supported)
    center=lambda p:(p[0]+p[1])/2
    half=lambda p:(p[0]-p[1])/2
    scored=[]
    for choosing_d,choosing_c in product((old,new),repeat=2):
        one=tuple(center(c)+half(d) for c,d in zip(choosing_c,choosing_d,strict=True))
        two=tuple(center(c)-half(d) for c,d in zip(choosing_c,choosing_d,strict=True))
        valid=all(one[i]>one[j] and two[j]>two[i] for i in left-right for j in right-left)
        ra,rb=(tuple(sorted(range(len(x)),key=lambda k:(-x[k],k))) for x in (one,two))
        la,lb=left<=set(ra[:5]),right<=set(rb[:5])
        scored.append((valid, F(int(la)+int(lb),2), la and lb, valid and la and lb, (ra,rb)))
    return scored


def check_test(m,v,s):
    x,y,z=m.trial(v,s)
    r=independent(v,s)
    assert x.tolist()==[list(u[:4]) for u in r]
    assert [[tuple(x) for x in row] for row in y]==[list(row[-1]) for row in r]
    return ''.join(str(int(p)) for p in x[:,0]),z


def interaction(binary):
    a,b,c,d=map(int,binary)
    return a-b-c+d


def source(root):
    manifest=(root/'E491_STAGE.sha256').read_bytes()
    names=[]
    for line in manifest.decode().splitlines():
        h,p=line.split('  ',1)
        assert Path(p).name==p and sha256((root/p).read_bytes()).hexdigest()==h
        names.append(p)
    assert len(names)==len(set(names))==6
    sys.path.insert(0,str(root))
    import factorial_e491 as m
    assert Path(m.__file__).resolve()==root/'factorial_e491.py'
    return m,sha256(manifest).hexdigest()


def boot(m):
    rng=np.random.Generator(np.random.PCG64(490191))
    x=rng.integers(-2,3,size=(2,4,4,3,5)).astype(float)/2
    n=97
    seed=491091
    i=np.random.Generator(np.random.PCG64(seed))
    groups=i.multinomial(5,[.2]*5,size=n)
    fitted=i.multinomial(3,[1/3]*3,size=n)
    explicit=np.empty((n,2,4,4),float)
    for j,crow in enumerate(groups):
        for a,e,f in product(range(2),range(4),range(4)):
            explicit[j,a,e,f]=sum(x[a,e,f,s,k]*fitted[j,s]*crow[k] for s,k in product(range(3),range(5)))/15
    assert np.allclose(m.intervals(x,n,seed),np.quantile(explicit,[.025,.975],axis=0),atol=1e-15,rtol=0)


def run(root):
    m,pin=source(root)
    cases=[]
    for c0,c1,d0,d1 in product((-2.,0.,.5,1.,2.),repeat=4):
        v=([c0+d0,0],[c0-d0,0],[c1+d1,0],[c1-d1,0])
        pat,_=check_test(m,v,({0},{1}))
        assert abs(interaction(pat))<=1
        cases.append(pat)
    assert len(set(cases))==14
    c0=np.array([0.,2.,0.]); c1=np.array([2.,0.,0.]); d0=np.array([1.,3.,0.]); d1=np.array([3.,1.,0.])
    pat,_=check_test(m,(c0+d0,c0-d0,c1+d1,c1-d1),({0,1},{2}))
    assert pat=='1001' and interaction(pat)==2
    pin_case=(np.array([1.,0.]),np.array([-1.,0.]),np.array([5.,0.]),np.array([-1.,0.]))
    after=(*pin_case[:2],pin_case[2]*.25,pin_case[3]*.25)
    pre_pattern=check_test(m,pin_case,({0},{1}))[0]
    post_pattern=check_test(m,after,({0},{1}))[0]
    assert pre_pattern=='1011' and post_pattern=='1111'
    least=math.ulp(0.)
    largest=np.finfo(np.float64).max
    extreme=([largest,-0.,least],[-largest,0.,-least],[least,largest,0.],[-least,-largest,-0.])
    check_test(m,extreme,({0,2},{1}))
    boot(m)
    return {'study':'kam-generated-e491-independent-audit-v1','e491_source_manifest_sha256':pin,
            'exact_generated_single_comparison_trials':len(cases),'scalar_tables_realized':len(set(cases)),
            'scalar_interaction_bound_no_checkerboard':True,'two_exclusive_shared_rival_checkerboard':pat,
            'independent_positive_rescaling_changes_hybrid_only':[pre_pattern,post_pattern],
            'extreme_finite_binary64_and_signed_zero_verified':True,'paired_crossed_bootstrap_direct_sum':True,
            'no_native_data_or_outcomes_opened':True}


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]).resolve()),sort_keys=True,separators=(',',':')))
