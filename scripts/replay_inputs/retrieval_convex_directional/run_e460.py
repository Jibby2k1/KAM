"""Prespecified generated-only convex pair retrieval experiment and bounded stop."""
from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

from convex_pair_e460 import ARMS, CAP, DOSES, GAP, RIDGE, TAU, Data, Objective, solve


PROTOCOL='c3268dc8e7a7207d9ee80ee9f1d685892cac3b8e34223e61a33ef951304d55ec'
SEEDS=(460013,460031,460043,460057,460069)
ROLES={'fit':(0,48),'tune':(100,24),'held':(200,32)}
BSEED=460091
DRAWS=8192
BIAS=4096


def wire(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode('ascii')


def sha(b):
    return sha256(b).hexdigest()


def generate(seed,role):
    start,count=ROLES[role]
    qq,kk,gg=[],[],[]
    for i in range(start,start+count):
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed,i,4601027])))
        v=rng.normal(size=4)
        v/=np.linalg.norm(v)
        q=np.zeros((2,12),np.float64)
        q[:,0]=.6
        q[0,1:5]=.8*v
        q[1,1:5]=-.8*v
        m=2+(i%2)
        keys=np.zeros((12,12),np.float64)
        side=np.r_[np.repeat(-1.,m),np.repeat(1.,m),np.zeros(12-2*m)]
        amplitude=rng.uniform(.17,.39,2*m)
        keys[:2*m,0]=rng.uniform(.58,.66,2*m)
        keys[:2*m,1:5]=(side[:2*m]*amplitude)[:,None]*v
        keys[2*m,0]=.63
        keys[2*m+1:,0]=rng.uniform(.11,.25,11-2*m)
        scale=rng.uniform(-.06,.06,11-2*m)
        keys[2*m+1:,1:5]=scale[:,None]*v
        rem=rng.normal(size=(12,7))
        rem/=np.linalg.norm(rem,axis=1,keepdims=True)
        keys[:,5:]=rem*np.sqrt(1-np.sum(keys[:,:5]**2,axis=1))[:,None]
        idx=rng.permutation(12)
        gold=np.stack(((side<0)|(np.arange(12)==2*m),(side>0)|(np.arange(12)==2*m)))
        qq.append(q)
        kk.append(keys[idx])
        gg.append(gold[:,idx])
    ids=tuple(seed*1000+i for i in range(start,start+count))
    data=Data(role,ids,np.stack(qq),np.stack(kk),np.stack(gg))
    assert np.allclose(np.linalg.norm(data.q,axis=2),1,rtol=0,atol=1e-14)
    assert np.allclose(np.linalg.norm(data.k,axis=2),1,rtol=0,atol=1e-14)
    return data


def hashed(data):
    g=data.q.astype('<f8',copy=False).tobytes()+data.k.astype('<f8',copy=False).tobytes()+data.gold.tobytes()
    return sha(wire((data.role,data.generated_components))+g)


def measure(scores,data):
    left,right=data.exclusive
    ranks=np.argsort(-scores,axis=2,kind='stable')
    hit=np.take_along_axis(data.gold,ranks,axis=2)
    n=data.gold.sum(axis=2)
    ap=(np.cumsum(hit,axis=2)*hit/np.arange(1,13)).sum(axis=2)/n
    complete=hit[:,:,:5].sum(axis=2)==n
    strict=np.empty(len(scores),bool)
    direction=np.empty(len(scores),bool)
    for i,(z,a,b) in enumerate(zip(scores,left,right,strict=True)):
        strict[i]=np.min(z[0,a])>np.max(z[0,b]) and np.min(z[1,b])>np.max(z[1,a])
        d=z[0]-z[1]
        direction[i]=min(d[a])>max(d[b])
    return {'strict':strict.astype(float),'direction':direction.astype(float),
            'complete5':complete.mean(axis=1),'both_complete5':complete.all(axis=1).astype(float),
            'joint5':(strict & complete.all(axis=1)).astype(float),'macro_ap':ap.mean(axis=1)}


def average(v):
    return {k:float(z.mean()) for k,z in v.items()}


def audit_source(data):
    matrix=np.zeros((12,12),np.float64)
    matrix[1:5,1:5]=-2*np.eye(4)
    planted=measure(data.logits(matrix),data)
    cosine=measure(data.logits(np.zeros_like(matrix)),data)
    assert planted['strict'].all() and planted['direction'].all() and planted['complete5'].all()
    assert not cosine['direction'].any() and not cosine['strict'].any()
    return {'frozen':average(cosine),'constructive_full_shared_teacher':average(planted),'component_count':len(data.q)}


def exact_hard_controls(data,matrix):
    a,b=data.exclusive
    keys=data.k.copy()
    for i in range(len(keys)):
        p=np.flatnonzero(a[i])[0]
        q=np.flatnonzero(b[i])[0]
        keys[i,q]=keys[i,p]
    collided=replace(data,k=keys)
    z=collided.logits(matrix)
    collision=measure(z,collided)
    for i in range(len(z)):
        assert np.array_equal(z[i,:,np.flatnonzero(a[i])[0]].view(np.uint64),
                              z[i,:,np.flatnonzero(b[i])[0]].view(np.uint64))
    assert not collision['strict'].any() and not collision['direction'].any()
    raw=data.logits(matrix)
    original=measure(raw,data)
    direction=[]
    for values,own,opp in zip(raw,a,b,strict=True):
        base=[[F.from_float(float(k)) for k in field] for field in values]
        offset=[F(BIAS if role else 0) for role in own]
        amended=[[x+h for x,h in zip(field,offset,strict=True)] for field in base]
        left=[i for i,v in enumerate(own) if v]
        right=[i for i,v in enumerate(opp) if v]
        old_order=[x-y for x,y in zip(*base,strict=True)]
        new_order=[x-y for x,y in zip(*amended,strict=True)]
        assert old_order==new_order
        assert min(amended[0][j] for j in left)>max(amended[0][j] for j in right)
        assert min(amended[1][j] for j in left)>max(amended[1][j] for j in right)
        direction.append(min(new_order[i] for i in left)>max(new_order[i] for i in right))
    assert np.array_equal(direction,original['direction'])
    return {'cloned_carrier_checks':len(keys),'strict_with_collision':0,'direction_correct_with_collision':0,
            'common_bias_direction_exactly_unchanged_checks':len(keys),'strict_after_common_bias':0,
            'baseline_direction_spared_count':int(sum(direction))}


def numerical_fixture():
    data=generate(460900,'fit')
    audit_source(data)
    rng=np.random.default_rng(460931)
    w=rng.normal(size=144)*.03
    v=rng.normal(size=144)
    v/=np.linalg.norm(v)
    for arm in ARMS:
        obj=Objective(data,arm,0. if arm=='ordinary' else .50)
        fast,df,*_=obj.fast(w)
        direct,grad,*_=obj.independent(w)
        assert abs(direct-fast)<2e-13 and np.max(abs(df-grad))<2e-13
        rho=1e-5
        fd=(obj.fast(w+rho*v)[0]-obj.fast(w-rho*v)[0])/(2*rho)
        assert abs(fd-df@v)<2e-8
        future=obj.fast(w+.3*v)[0]
        assert future>=fast+.3*float(df@v)+RIDGE*.3**2/2-1e-11
        assert not solve(obj,cap=1)[1]['certificate_passed']
    return {'manual_outer_gradient_and_finite_difference_checked':True,'computed_strong_lower_tangent_checked':True,
            'one_call_cap_stops_before_admission':True,'all_four_objectives':True}


def paired_intervals(values):
    results={}
    nseed=len(SEEDS)
    rng=np.random.Generator(np.random.PCG64(BSEED))
    picks=rng.integers(nseed,size=(DRAWS,nseed))
    width=ROLES['held'][1]
    # Resample full original twin units, independently inside each selected source draw.
    r=rng.integers(width,size=(DRAWS,nseed,width))
    for strategy in ('all_pairs','smooth_worst'):
        for other in ('ordinary','swapped'):
            rows={}
            for name in values[0][strategy]:
                diff=np.stack([a[strategy][name]-a[other][name] for a in values])
                draw=diff[picks[:,:,None],r].mean(axis=(1,2))
                fixed=diff.mean(axis=1)
                rows[name]={'point_difference':float(diff.mean()),'source_nested_paired_95':np.quantile(draw,[.025,.975]).tolist(),
                            'per_source_seed_difference':fixed.tolist(),'strictly_favorable_source_seeds':int((fixed>0).sum())}
            results[strategy+'_minus_'+other]=rows
    return results


def run():
    assert sha(Path(__file__).with_name('PROSPECTIVE_E460.md').read_bytes())==PROTOCOL
    integrity=numerical_fixture()
    trained,tuning,states=[],[],[]
    rosters=[]
    for seed in SEEDS:
        a,b=(generate(seed,role) for role in ('fit','tune'))
        assert not set(a.generated_components)&set(b.generated_components)
        rosters.append((a,b))
        summary={'source_seed':seed,'fit_source_sha256':hashed(a),'tuning_source_sha256':hashed(b),
                 'fit_constructive_check':audit_source(a),'tune_constructive_check':audit_source(b),'grid':[]}
        held_matrices={}
        score={}
        for arm in ARMS:
            for dose in ((0.,) if arm=='ordinary' else DOSES):
                w,receipt=solve(Objective(a,arm,dose))
                metrics=average(measure(b.logits(w),b))
                summary['grid'].append({**receipt,'tuning':metrics,
                                        'matrix_sha256':sha(w.astype('<f8',copy=False).tobytes())})
                held_matrices[arm,dose]=w
                score[arm,dose]=metrics
        trained.append(summary)
        tuning.append(score)
        states.append(held_matrices)
    n_ok=sum(int(row['certificate_passed']) for seed in trained for row in seed['grid'])
    report={'study':'kam-e460-certified-generated-convex-direction-v1','protocol_sha256':PROTOCOL,'fixtures':integrity,
            'generated_only':True,'optimizers':trained,'total_fit_cells':50,'certified_fit_cells':n_ok,
            'conditional_gap_max_nats':GAP,'cap':CAP,'ridge':RIDGE,'smooth_tau':TAU,
            'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,
                       'system':platform.system(),'machine':platform.machine()}}
    if n_ok!=50:
        return {**report,'all_fit_admitted':False,'held_generated':False,'registered_decision':'uncertified_fit_stop'}
    def tune_key(dose):
        indices=('strict','direction','joint5','macro_ap')
        return (*(-sum(m['all_pairs',dose][k] for m in tuning) for k in indices),dose)
    pick=min(DOSES,key=tune_key)
    selection=sha(wire({'dose':pick,'fit_certificates':trained,'used_held':False}))
    results=[]
    held_by_seed=[]
    for seed,(fit,tune),weights in zip(SEEDS,rosters,states,strict=True):
        held=generate(seed,'held')
        assert set(held.generated_components).isdisjoint(fit.generated_components+tune.generated_components)
        source=audit_source(held)
        vals={}
        check={}
        for arm in ARMS:
            w=weights[arm,0. if arm=='ordinary' else pick]
            vals[arm]=measure(held.logits(w),held)
            check[arm]=exact_hard_controls(held,w)
        held_by_seed.append(vals)
        results.append({'source_seed':seed,'sealed_source_sha256':hashed(held),'clean_generated_reference':source,
                        'arms':{k:average(v) for k,v in vals.items()},'hard_controls':check,
                        'shared_union_at_most_5':int(np.sum((held.gold[:,0]|held.gold[:,1]).sum(axis=1)<=5))})
    pair=paired_intervals(held_by_seed)
    ready=all(x['arms']['all_pairs'][m]>=.75 for x in results for m in ('strict','direction'))
    checks={}
    for other in ('ordinary','swapped'):
        rows=pair['all_pairs_minus_'+other]
        checks[other]=all(rows[m]['point_difference']>=.05 and rows[m]['source_nested_paired_95'][0]>0 and
                          rows[m]['strictly_favorable_source_seeds']>=4 for m in ('strict','direction'))
    return {**report,'all_fit_admitted':True,'held_generated':True,'fit_tune_selection_sha256':selection,'selected_genuine_dose':pick,
            'held_ordinary_single_query_and_paired_scores':results,'paired_source_uncertainty':pair,'registered_checks':checks,
            'generated_learnability_passed':ready,'registered_decision':('directional_increment_over_both_controls' if all(checks.values())
                                                                        else 'no_registered_increment_over_both_controls')}


if __name__=='__main__':
    print(wire(run()).decode().strip())
