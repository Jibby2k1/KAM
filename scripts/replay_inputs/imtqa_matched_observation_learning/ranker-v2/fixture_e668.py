"""Generated E668 exact arithmetic and fixed-budget full-shape replay."""

import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
import resource
import sys
from time import monotonic

import numpy as np

import interval_e668 as iv
import ranker_e668 as r


def unit_vectors(rng,n,d):
    features=rng.standard_normal((n,d),dtype=np.float32)
    features/=np.linalg.norm(features,axis=1,keepdims=True)
    return features


def try_closed(function,contains):
    try:
        function()
    except ValueError as exc:
        assert contains in str(exc),(contains,str(exc))
    else:
        raise AssertionError('unsound claim passed')


def generated_fit(full):
    n = 248 if full else 24
    d=384 if full else 24
    rng=np.random.Generator(np.random.PCG64(668032))
    q=unit_vectors(rng,n,d)
    if full:
        occupied=np.repeat(np.concatenate((np.arange(119),np.arange(5))),2).astype('<i8')
        widths=np.full(119,40,dtype='<i8')
        widths[:76]+=1
    else:
        occupied=np.repeat(np.arange(n//2,dtype='<i8'),2)
        widths=np.full(n//2,10,dtype='<i8')
    ptr=np.concatenate((np.zeros(1,dtype='<i8'),widths.cumsum()))
    k=unit_vectors(rng,int(ptr[-1]),d)
    atoms=np.arange(len(k),dtype='<i4')
    f=r.carrier(q,k,ptr,occupied,atoms)
    if full:
        assert len(f.base)==10082 and len(q)==248 and len(ptr)==120
    ids=np.arange(n,dtype='<i8')
    labels=ids%2
    row=2+labels
    column=3-labels
    mixed=np.where(ids//2<n//4,row,column)
    z={name:np.stack((ids,labels,comp),axis=1) for name,comp in zip(r.ARMS,(row,column,mixed),strict=True)}
    return f,z


def exact_checks():
    rng=np.random.Generator(np.random.PCG64(668029))
    a=rng.normal(0,.001,(7,11)); b=rng.normal(0,.002,(11,5))
    low,high=iv.exact_dot(a,b)
    for i in range(len(a)):
        for j in range(b.shape[1]):
            value=sum((Q(float(a[i,k]))*Q(float(b[k,j])) for k in range(b.shape[0])),Q())
            assert Q(float(low[i,j]))<=value<=Q(float(high[i,j]))
    # Decimal exponential/log enclosures retain the analytic 1/2 probability at fixed zero.
    p=iv.probability(iv.point(np.zeros(1,dtype=np.float64)))
    assert p[0][0]<=.5<=p[1][0]
    assert p[1][0]-p[0][0]<=2.**-50
    hierarchy=np.exp(np.linspace(0.,-1.,68))
    hierarchy[62:66]=hierarchy[62]
    assert r.select_spectrum(hierarchy,1e-13)[:3]==(62,64,68)
    too_close=np.array([1.,1e-8],dtype=np.float64)
    try_closed(lambda:r.select_spectrum(too_close,1e-14),'certified-relative-eigen-support-floor')
    z=np.array([1.,2.,5.,3.,7.],dtype=np.float64)
    ptr=np.array([0,2,5],dtype='<i8')
    low,high=iv.rmse_bounds(iv.point(z),ptr,True)
    exact=(Q(1,4)+sum(((v-5)**2 for v in (5,3,7)),Q())/3)/2
    assert Q(low)**2<=exact<=Q(high)**2
    fin,rows=generated_fit(False)
    altered={k:v.copy() for k,v in rows.items()}
    altered[r.ARMS[1]][0,2]=7
    try_closed(lambda:r._arms(fin,altered),'matched-query-positive-negative')
    z=iv.loss_bounds(iv.point(np.zeros(2)))
    assert z[0]<=np.log(2.)<=z[1]
    assert z[1]-z[0]<=2.**-50
    return 35


def run(full):
    start=monotonic()
    independent=exact_checks()
    fin,rows=generated_fit(full)
    trained=r.fit(fin,rows)
    receipt=trained.report
    if not receipt['admitted']:
        raise AssertionError(json.dumps(receipt,sort_keys=True))
    for arm in receipt['arms'].values():
        assert arm['certified_loss_gap_upper']<=1e-7
        assert arm['boundary_qualified'] and arm['realized_centered_fit_rms_matches_radius']
    new,_=generated_fit(False)
    # The serving geometry agrees with the fitted feature width.
    if full:
        new=fin
    out=r.blind_rank(new,trained)
    assert out['scores'][0].tobytes()==new.base.tobytes()
    for i,j in zip(out['candidate_indptr'][:-1],out['candidate_indptr'][1:],strict=True):
        pairs=range(int(j-i))
        for scores,rank in zip(out['scores'][:,i:j],out['ranked_ordinals'][:,i:j],strict=True):
            assert list(rank)==sorted(pairs,key=lambda k:(-scores[k],k))
    hi=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform!='darwin':
        hi*=1024
    top={'generated_only':True,'native_data_and_models_read':0,'fixed_fit_requests':len(fin.indptr)-1,
         'logical_fit_candidate_occurrences':len(fin.base),'point_matmul_exact_rational_rechecks':independent,
         'shared_chart_width':trained.chart.basis.shape[1],'arms':list(r.SCORE_ARMS),
         'centered_rms_boundary_and_gap_admitted_all_three':True,'spectral_block_and_uncertainty_replayed':True,
         'original_fsum_base_exact_and_complete_rank_comparator':True,
         'absolute_time_s':monotonic()-start,'peak_rss_bytes':hi,'fit_report_generated':receipt}
    return top


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    print(json.dumps(run(a.full),sort_keys=True,separators=(',',':')))
