"""Analytic comparisons checked on synthetic binary forecasts only.

Each deterministic list gives one to four equally weighted observations.
For each row p and q are the actual probabilities assigned to its observed
outcome under two binary forecasts, with complements assigned to the other.
"""
from decimal import Decimal as D, localcontext
from functools import lru_cache
from itertools import combinations_with_replacement
import json
from pathlib import Path
from refinement import bounds, ZERO, ONE

EPS=D('1e-39')
@lru_cache(None)
def row(k):
    p=(ONE-D(k)/1000000)/2
    q=ONE-p
    assert 0<p<1 and 0<q<1
    S=(q-p)/p
    E=(q-p)/q
    F=(q/p).ln()
    M=(((p+q)/2)/p).ln()
    d=(q-p)/((p+q)/2)
    J=M-F/2
    r=(q-p)/(q+p)
    m2=r*r
    # Check the pointwise identity and derivative comparison independently.
    h=2*r-3*F/2+r/(1-r*r)
    g=r*r/(1-r*r)+(1-r*r).ln()
    assert abs(h)<=g+EPS
    assert abs((S-E)/8-J-g/2)<EPS
    return (p,q,S,E,F,M,d,J,m2)
def solve(cases):
    """Root finding is confined to artificial binary examples."""
    def derivative(t):return sum((q-p)/(p+t*(q-p)) for p,q in cases)
    a,b=ZERO,ONE
    assert derivative(a)>0>derivative(b)
    for _ in range(128):
        mid=(a+b)/2
        if derivative(mid)>0:a=mid
        else:b=mid
    t=(a+b)/2
    extra=sum(((p+t*(q-p))/((p+q)/2)).ln() for p,q in cases)/len(cases)
    return t,extra
def main():
    grid=[-999999,-970000,-800000,-600000,-300000,-150000,-50000,-20000,-100,0,
          100,20000,50000,150000,300000,600000,800000,970000,999999]
    totals=dict(examples=0,degenerate=0,interior=0,series_enclosures=0,
                derivative_enclosures=0,clipped_envelopes=0,uncertified=0)
    examples=[]
    with localcontext() as ctx:
        ctx.prec=64
        for n in range(1,5):
            for keys in combinations_with_replacement(grid,n):
                totals['examples']+=1
                x=[row(k) for k in keys]
                S,E,F,M,d,J,m2=[sum(v[j] for v in x)/n for j in range(2,9)]
                if S==E:
                    assert S==F==J==0
                    totals['degenerate']+=1
                    continue
                if S>0>E:totals['interior']+=1
                res=bounds(S,E,F,J)
                assert res['L']<=m2+EPS
                solved=None
                for method in ('series','derivative'):
                    y=res[method]
                    assert m2<=y['moment_upper']+EPS
                    assert y['slope_low']-EPS<=d<=y['slope_high']+EPS
                    if 'peak_weight_min' not in y:continue
                    assert S>d>0>E
                    if solved is None:solved=solve([v[:2] for v in x])
                    t,gain=solved
                    assert y['peak_weight_min']-D('1e-36')<=t<=y['peak_weight_max']+D('1e-36')
                    assert y['extra_gain_min']-EPS<=gain<=y['extra_gain_max']+EPS
                    totals[method+'_enclosures']+=1
                    if y['z_max']==ONE:totals['clipped_envelopes']+=1
                    if y['z_max']<ONE and method=='derivative' and len(examples)<3:
                        examples.append(dict(r=[k/1e6 for k in keys],true_peak_weight=float(t),
                            bracket=[float(y['peak_weight_min']),float(y['peak_weight_max'])],
                            true_extra_nats=float(gain),extra_nats=[float(y['extra_gain_min']),float(y['extra_gain_max'])]))
                if solved is None:totals['uncertified']+=1
    assert totals['derivative_enclosures']>=totals['series_enclosures']>0 and totals['clipped_envelopes']>0
    report=dict(scope='Synthetic binary forecasts only',precision=64,grid=[k/1e6 for k in grid],
                sizes=[1,2,3,4],counts=totals,examples=examples)
    txt=json.dumps(report,allow_nan=False,sort_keys=True,indent=2)+'\n'
    p=Path(__file__).with_name('STRESS.json')
    if p.exists():assert p.read_text()==txt
    else:
        with p.open('x') as f:f.write(txt)
    print(totals)
if __name__=='__main__':main()
