"""Generated-only tests and a frozen disjoint directional-learning mini study."""
from dataclasses import replace
from math import log
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import softplus

from e424_io import digest,encode
from e424_model import Panel, Ranker, Schedule, TRUE, positive_nll, score_panel, stable_ranks, torch_policy
from pair_aux_e457 import MODES, PROTOCOL, WEIGHT, generated_fit, losses, paired_gap, paired_tensors, select_train_pairs, validate_pair


SEEDS=(457013,457031,457043)
SCHEDULE=Schedule(dimension=12,rank=4,seeds=SEEDS,batch=8,ages=(32,))
MARK='e457-generated-fixed-split-v1'


def stop(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('forbidden generated source accepted')


def synthetic(role,start,count):
    # Offsets define three nonoverlapping source component and generator-ID subsets.
    widths=10
    queries,keys,groups,docs,labels=[],[],[],[],[]
    for i in range(start,start+count):
        rand=np.random.Generator(np.random.PCG64(457814+i))
        base=rand.normal(0,.08,(2,12))
        base[:,0]=.78
        base[:,1]=[.25,-.25]
        base[:,2]=[.4,-.4]
        stored=rand.normal(0,.08,(widths,12))
        stored[:,0]=rand.uniform(.16,.28,widths)
        stored[[0,5],0]=.64
        # Frozen coordinates deliberately disagree with positive orientation.
        stored[[0,5],1]=[-.32,.32]
        stored[[0,5],2]=[-.11,.11]
        stored[[1,4],1]=0.
        stored[[1,4],2]=0.
        queries.extend(base/np.linalg.norm(base,axis=1,keepdims=True))
        keys.extend(stored/np.linalg.norm(stored,axis=1,keepdims=True))
        labels.extend([(0,),(5,)])
        groups.extend([digest(encode([MARK,'g',i]))]*2)
        docs.extend([digest(encode([MARK,'d',i]))]*2)
    scope=SimpleNamespace(role=role,source=MARK,questions=2*count)
    width=np.full(2*count,widths,np.int64)
    offsets=np.arange(2*count+1,dtype=np.int64)*widths
    refs=np.repeat(np.arange(widths*count,dtype=np.int32).reshape(count,widths),2,axis=0).ravel()
    c=SimpleNamespace(scope=scope,query_vectors=np.asarray(queries,np.float32),key_vectors=np.asarray(keys,np.float32),
                      sizes=width,offsets=offsets,qref=np.arange(2*count,dtype=np.int32),kref=refs,
                      kinds=np.zeros(len(refs),np.uint8),supports=tuple(labels),groups=tuple(groups))
    return c,tuple(docs)


def hard_controls():
    common=torch.tensor(3.,dtype=torch.float64,requires_grad=True)
    direction=torch.tensor(1.,dtype=torch.float64,requires_grad=True)
    s1=torch.stack((common+direction,torch.zeros_like(common)))
    s2=torch.stack((common-direction,torch.zeros_like(common)))
    g=.5*((s1[0]-s1[1])-(s2[0]-s2[1]))
    assert s1[0]>s1[1] and s2[0]>s2[1] and g==1
    gs=torch.autograd.grad(softplus(-g),(common,direction))
    assert gs[0]==0 and gs[1]<0
    a,b=(s1-s2)/2,(s2-s1)/2
    assert a[0]>a[1] and b[0]<b[1]
    wrong=torch.tensor(-1.,dtype=torch.float64,requires_grad=True)
    assert float(softplus(-wrong).detach())>log(2.)
    (sg,)=torch.autograd.grad(softplus(-wrong),wrong)
    after=wrong.detach()-2*sg
    assert wrong<0 and after>0
    return {'common_bias_raw_strict':False,'common_bias_midpoint_strict':True,'shared_bias_gradient_exactly_zero':True,
            'wrong_direction_original_gap':-1.,'wrong_direction_after_one_scalar_gradient_update':float(after)}


def pairing_targets(model,corpus,pairs):
    panel=Panel(corpus,'cpu')
    diff=paired_tensors(panel,range(4),pairs,'genuine')
    with torch.no_grad():
        model.v.add_(torch.linspace(-.1,.1,model.v.numel(),dtype=model.v.dtype).reshape(model.v.shape))
        selected=paired_gap(model,*diff)
        native=[]
        for p in pairs[:4]:
            a,b=corpus.offsets[p.first]+np.array(p.genuine)
            assert corpus.kref[a]!=corpus.kref[b]
            q=panel.queries[torch.tensor([p.first,p.second])]
            k=panel.keys[torch.tensor(corpus.kref[[a,b]],dtype=torch.int64)]
            all_=model(q,k[None,:,:].expand(2,-1,-1),torch.zeros((2,2),dtype=torch.uint8))
            native.append(.5*(all_[0,0]-all_[0,1]-all_[1,0]+all_[1,1]))
        error=float(torch.max(torch.abs(torch.stack(native)-selected)))
        assert error<3e-6
    data=panel.training_batch(np.arange(8),corpus.supports)
    sham=paired_tensors(panel,range(4),pairs,'sham')
    a,point,_=losses(model,data,*sham,'ordinary')
    ref=positive_nll(model(*data[:3]),*data[3:])
    z=[x.detach() for x in torch.autograd.grad(a,tuple(model.parameters()))]
    refgrad=[x.detach() for x in torch.autograd.grad(ref,tuple(model.parameters()))]
    assert torch.equal(a,point) and torch.equal(a,ref) and all(torch.equal(x,y) for x,y in zip(z,refgrad,strict=True))
    return error


def measure(model,corpus):
    score=score_panel(model,Panel(corpus,'cpu'),SCHEDULE.batch)
    rank=stable_ranks(score,corpus.offsets)
    m,d,joint=[],[],[]
    ep=[]
    for i in range(0,corpus.scope.questions,2):
        a,b,c=corpus.offsets[i:i+3]
        left,right=map(set,corpus.supports[i:i+2])
        l,r=left-right,right-left
        s=score[a:b].astype(np.float64)
        t=score[b:c].astype(np.float64)
        gap=min((s[x]-t[x])-(s[y]-t[y]) for x in l for y in r)
        strict=all(s[x]>s[y] and t[x]<t[y] for x in l for y in r)
        both=(left<=set(rank[a:b][:5]) and right<=set(rank[b:c][:5]))
        ep.extend((left<=set(rank[a:b][:5]),right<=set(rank[b:c][:5])))
        m.append(strict)
        d.append(gap>0)
        joint.append(strict and both)
    n=len(m)
    return {'pairs':n,'strict_count':int(sum(m)),'direction_correct_count':int(sum(d)),
            'joint5_count':int(sum(joint)),'ordinary_complete5_endpoints':int(sum(ep))}


def run():
    actual=digest((Path(__file__).with_name('PROSPECTIVE_E457.md')).read_bytes())
    assert actual==PROTOCOL
    torch_policy()
    fit,fit_docs=synthetic('fit',0,32)
    tune,tune_docs=synthetic('tuning',100,12)
    test,test_docs=synthetic('official-test',200,20)
    units=[set(x.groups) for x in (fit,tune,test)]
    assert not units[0]&units[1] and not units[0]&units[2] and not units[1]&units[2]
    assert all(x.isdisjoint(y) for x,y in ((set(fit_docs),set(tune_docs)),(set(fit_docs),set(test_docs)),
                                          (set(tune_docs),set(test_docs))))
    fit_pairs,metadata=select_train_pairs(fit,fit_docs)
    tune_pairs,tune_meta=select_train_pairs(tune,tune_docs)
    assert len(fit_pairs)==32 and len(tune_pairs)==12
    for values,d,rows in ((fit,fit_docs,fit_pairs),(tune,tune_docs,tune_pairs)):
        for p in rows:
            validate_pair(values,p,d)
            assert p.genuine==(0,5) and p.sham==(1,4)
    stop(lambda:select_train_pairs(test,test_docs))
    # Identical token carrier in each sham slot is disallowed, even with unchanged ordinal bins.
    tampered=SimpleNamespace(**vars(fit))
    tampered.kref=fit.kref.copy()
    for row in range(fit.scope.questions):
        a,b=fit.offsets[row:row+2]
        tampered.kref[a+1]=fit.kref[a]
    identified,_=select_train_pairs(tampered,fit_docs)
    assert identified==()
    equality=pairing_targets(Ranker(TRUE,SEEDS[0],SCHEDULE,'cpu'),fit,fit_pairs)
    baseline=measure(Ranker(TRUE,SEEDS[0],SCHEDULE,'cpu'),test)
    assert baseline['direction_correct_count']<=5
    rows=[]
    learned=[]
    for seed in SEEDS:
        outcomes={}
        for arm in MODES:
            model,receipt=generated_fit(fit,fit_pairs,arm,seed,SCHEDULE,4)
            made={**receipt,'monitor':measure(model,tune),'independent_generated_test':measure(model,test)}
            outcomes[arm]=made
        for k in ('starting_weights_sha256','ordinary_tape_sha256','pair_tape_sha256','updates',
                  'ordinary_queries_exposed','pair_contrasts_exposed','ordinary_loss_initial'):
            assert len({a[k] for a in outcomes.values()})==1
        assert outcomes['ordinary']['ordinary_loss_initial']==outcomes['ordinary']['total_loss_initial']
        assert outcomes['sham']['auxiliary_loss_initial']==outcomes['ordinary']['auxiliary_loss_initial']
        assert abs(outcomes['genuine']['total_loss_initial']-outcomes['genuine']['ordinary_loss_initial']-
                   WEIGHT*outcomes['genuine']['auxiliary_loss_initial'])<2e-6
        favorable=outcomes['genuine']['independent_generated_test']['direction_correct_count']>=15
        learned.append({'seed':seed,'direction_correct_floor_15_of_20':favorable})
        rows.append({'seed':seed,'arms':outcomes})
    return {'generated_only':True,'fit_only_pair_capacity':metadata,'monitor_pair_capacity':tune_meta,'hard_controls':hard_controls(),
            'four_logit_vs_contracted_gap_max_abs_error':equality,'common_exposure_and_gradient_checks_passed':True,
            'generated_learnability_admission':{'passed':all(i['direction_correct_floor_15_of_20'] for i in learned),
                                                'per_seed':learned},
            'native_qualification_executed':False,'initial_held_generated':baseline,'cells':rows,'fixture_integrity_passed':True}


if __name__=='__main__':
    print(encode(run()).decode().strip())
