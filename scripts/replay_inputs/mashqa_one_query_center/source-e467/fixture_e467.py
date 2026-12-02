"""Generated E451 score/center ABI, independent signal, and known completion failure."""
from argparse import ArgumentParser
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

from center_e467 import (ARM_NAMES, DIMENSION, SCALES, Center, apply_stored_bias, apply_flat_stored_bias, center_bias_once,
    choose_scales, collect_inventory_means, donors, fit_centers, score_inventory_fields)


def expect_reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('incorrect role or carrier admitted')


def feature_rows(role, world):
    cases=list(range(-4,5))
    if world=='informative':
        observations=[(x,2*x+3,load) for x in cases for load in (2,3,4)]
    else:
        observations=[(x,y+3,load) for x in cases for y in (-2,2) for load in (2,3)]
    keys=[]
    query=[]
    qref,kref,offsets,handles=[],[],[0],[]
    for ordinal,(x,y,load) in enumerate(observations):
        identity=sha256(f'{world}-{role}-{ordinal}'.encode()).hexdigest()
        index=len(keys)
        keys.extend(((x+.5,0,0,0),(x-.5,0,1,0),(x,0,-1,0)))
        for j in range(load):
            handles.append(identity)
            qref.append(len(query))
            query.append((y,2*j-(load-1),0,0))
            kref.extend([index,index+1,index+2])
            offsets.append(len(kref))
    return {'role':role,'dimension':4,'handles':handles,'query_vectors':np.asarray(query,np.float32),
            'key_vectors':np.asarray(keys,np.float32),'qref':np.asarray(qref,np.int32),
            'kref':np.asarray(kref,np.int32),'offsets':np.asarray(offsets,np.int64)}


def center_fit():
    output={}
    for world in ('informative','independent'):
        source=feature_rows('fit',world)
        tune=feature_rows('tuning',world)
        a=collect_inventory_means(**source)
        b=collect_inventory_means(**tune)
        estimators,result=fit_centers(a,b,minimum_fit_multiple=1,minimum_tune_multiple=1)
        perm,nfixed=donors(a)
        assert nfixed==0 and np.all(perm!=np.arange(len(a.handles)))
        assert np.array_equal(a.query_counts,a.query_counts[perm])
        counts=a.query_counts.copy()
        counts[0]=99
        donor_with_singleton,has_fixed=donors(replace(a,query_counts=counts))
        assert has_fixed==1 and donor_with_singleton[0]==0
        assert np.array_equal(counts,counts[donor_with_singleton])
        assert np.array_equal(estimators['conditional'].intercept,estimators['donor'].intercept)
        control={name:result[f'{name}_tune_equal_inventory_squared_error'] for name in ARM_NAMES}
        if world=='informative':
            assert control['conditional']<1e-8 and control['global']>20 and control['donor']>20
        else:
            assert abs(control['conditional']-control['global'])<=1e-14
        output[world]=control
        expect_reject(lambda:collect_inventory_means(**{**source,'role':'assessment'}))
        reversed_candidates=source['kref'].copy()
        reversed_candidates[:3]=reversed_candidates[:3][::-1]
        expect_reject(lambda:collect_inventory_means(**{**source,'kref':reversed_candidates}))
        expect_reject(lambda:fit_centers(a,b))
    return output


def ranker_math(engine):
    schedule=engine.Schedule()
    # Zero V isolates the actual E451 inherited score path's diagonal term.
    ranker=engine.Ranker(engine.TRUE,13,schedule,torch.device('cpu')).eval()
    keys=np.zeros((7,DIMENSION),np.float32)
    keys[0,:2]=[1,1]; keys[1,:2]=[0,-1]; keys[6,:2]=[2,0]
    questions=np.zeros((2,DIMENSION),np.float32)
    questions[0,:2]=[3,1]; questions[1,:2]=[3,-1]
    kinds=np.zeros(7,np.uint8)
    with torch.no_grad():
        stock=ranker(torch.tensor(questions),torch.tensor(keys).unsqueeze(0).repeat(2,1,1),
                     torch.tensor(kinds).unsqueeze(0).repeat(2,1)).numpy()
    assert stock.tolist()==[[80.,-20.,0.,0.,0.,0.,120.],[40.,20.,0.,0.,0.,0.,120.]]
    target=np.zeros(DIMENSION,np.float64); target[0]=3
    absent=np.zeros(DIMENSION,np.float64)
    W=np.zeros((DIMENSION,DIMENSION),np.float64)
    exact=Center('conditional',absent,target,W)
    no_direction=Center('global',absent,absent,W)
    donor=Center('donor',absent,absent,W)
    estimates={'global':no_direction,'conditional':exact,'donor':donor}
    bias=center_bias_once(ranker,exact,keys,kinds)
    assert bias.tolist()==[60.,0.,0.,0.,0.,0.,120.]
    assert np.array_equal(bias.view('u4'),center_bias_once(ranker,exact,keys.copy(),kinds.copy()).view('u4'))
    offsets=np.asarray([0,7,14],np.int64)
    fields=score_inventory_fields(ranker=ranker,estimators=estimates,key_vectors=keys,
                                  candidate_reference=np.tile(np.arange(7,dtype=np.int32),2),
                                  kinds=np.tile(kinds,2),offsets=offsets)
    assert np.array_equal(fields['conditional'],np.concatenate((bias,bias)))
    flags=[]
    for alpha in SCALES:
        result=[apply_stored_bias(s,bias,alpha) for s in stock]
        for a in range(len(bias)):
            for b in range(len(bias)):
                exact_gaps=[]
                for j in (0,1):
                    x,y=map(lambda t:Fraction(float(t)),(stock[j,a],stock[j,b]))
                    ba,bb=map(lambda t:Fraction(float(t)),(bias[a],bias[b]))
                    exact=Fraction(alpha)
                    prior=x-y
                    observed=Fraction(result[j][0][a])-Fraction(result[j][0][b])
                    assert observed==prior-exact*(ba-bb)
                    exact_gaps.append(prior)
                actual=(result[0][0][a]-result[0][0][b])-(result[1][0][a]-result[1][0][b])
                assert Fraction(actual)==exact_gaps[0]-exact_gaps[1]
        packed,ranks=apply_flat_stored_bias(stock.reshape(-1),fields['conditional'],alpha,offsets)
        assert np.array_equal(packed,np.concatenate([piece[0] for piece in result]))
        assert np.array_equal(ranks,np.concatenate([piece[1] for piece in result]))
        strict=result[0][0][0]>result[0][0][1] and result[1][0][1]>result[1][0][0]
        complete=all({endpoint,6}<=set(result[endpoint][1][:5]) for endpoint in range(2))
        flags.append([alpha,bool(strict),complete])
    assert flags[0]==[0,False,True] and flags[3]==[.50,True,True] and flags[-1]==[1,True,False]
    measure=choose_scales(role='tuning',stock_scores=stock.reshape(1,14),bias_scores={k:v[None] for k,v in fields.items()},
        offsets=offsets,supports=[(0,6),(1,6)],tune_twins=[(0,1)],expected_seed_count=1)
    assert measure['arms']['conditional']['alpha']==.5
    assert measure['arms']['global']['alpha']==measure['arms']['donor']['alpha']==0.
    assert not measure['arms']['conditional']['grid'][-1]['complete_at_5_guardrail_passed']
    tampered={k:v[None].copy() for k,v in fields.items()}
    tampered['donor'][0,8]=1.
    expect_reject(lambda:choose_scales(role='tuning',stock_scores=stock.reshape(1,14),bias_scores=tampered,
        offsets=offsets,supports=[(0,6),(1,6)],tune_twins=[(0,1)],expected_seed_count=1))
    recovery=choose_scales(role='tuning',stock_scores=stock.reshape(1,14),bias_scores={k:v[None] for k,v in fields.items()},
        offsets=offsets,supports=[(0,6),(1,6)],tune_twins=[],expected_seed_count=1)
    assert all(row['alpha']==0. for row in recovery['arms'].values())

    # Nonzero U and V put rank-16 residual contributions on the same original score function.
    u=np.zeros((DIMENSION,16),np.float32); v=np.zeros_like(u)
    u[0,0]=.5; v[6,0]=8; v[1,0]=2
    rank16=engine.Ranker(engine.TRUE,13,schedule,torch.device('cpu'),{'u':u,'v':v}).eval()
    field=center_bias_once(rank16,estimates['conditional'],keys,kinds)
    direct=20.*(keys@target+(keys@v)@(target@u))
    assert np.array_equal(field,direct)
    assert not np.array_equal(field,bias)
    zero=np.asarray([-0.,+0.,1.,1.],np.float32)
    same,order=apply_stored_bias(zero,None,0.)
    np.testing.assert_array_equal(same.view('u8'),zero.astype(np.float64).view('u8'))
    assert order.tolist()==[2,3,0,1]

    # General mixed exponents expose the limit of exact arithmetic vs stored FP64.
    subnormal=np.float32(2.**-100)
    vals=np.asarray([0.,subnormal],np.float32)
    stored,chosen=apply_stored_bias(vals,np.asarray([1.,1.],np.float32),1.)
    assert stored[0]==stored[1] and chosen.tolist()==[0,1]
    assert Fraction(float(vals[1]))-1>Fraction(float(vals[0]))-1
    return {'ranker_original_diagonal_and_rank16_projection':True,'same_key_inventory_bias_bitwise_repeat':True,
            'reference_rational_margins_and_pooled_direction':True,'alpha_zero_signed_zero_and_tie_exact':True,
            'unavoidable_FP64_extreme_exponent_tie_example':True,'generated_retrieval_by_scale':flags,
            'generated_selected_scale':measure['arms']['conditional']['alpha']}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--e451-source',type=Path,required=True)
    args=p.parse_args()
    for file,expected in {
            'e424_model.py':'4dc0245ec19cfa3f0d3671b6e63cd732457b0f17c3c2b192693f3bbf8fd43f4f',
            'e424_io.py':'d0980aa7f0aa9f14e6f0cb96f4454979ca39e0967afc56f3112dd078f6569841'}.items():
        assert sha256((args.e451_source/file).read_bytes()).hexdigest()==expected
    sys.path.insert(0,str(args.e451_source))
    import e424_model as engine
    engine.torch_policy()
    receipt={'study':'kam-e467-generated-original-score-and-adverse-center-controls-v1','fit_control':center_fit(),
             'score_controls':ranker_math(engine),'native_inputs_read':0,'model_scores_read':0}
    print(json.dumps(receipt,sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
