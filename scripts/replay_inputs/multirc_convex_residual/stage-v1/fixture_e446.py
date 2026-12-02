"""Generated loss, strong-convexity certificate, fixed budget and seal fixtures."""
from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from convex_e446 import GAP, RIDGES, Ragged, solve, spectrum
from grade_e446 import aggregate, method_vectors
from stage_e446 import HERE, approved_fit, fit_models, numerical_certificate, parent_modules, save_fit, stable_rank


def stop(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError('generated bad fit or stage unexpectedly accepted')


def independently(corpus, anchor, w, ridge):
    result=0
    grad=np.zeros_like(w)
    for i,(a,b) in enumerate(zip(corpus.offsets[:-1],corpus.offsets[1:],strict=True)):
        q=corpus.query_vectors[corpus.qref[i]].astype(np.float64)
        keys=corpus.key_vectors[corpus.kref[a:b]].astype(np.float64)
        logits=np.array([anchor[a+j]+20*np.sum(w*np.outer(q,k)) for j,k in enumerate(keys)])
        logits-=max(logits)
        probabilities=np.exp(logits)/np.exp(logits).sum()
        selected=corpus.supports[i]
        result-=np.log(probabilities[list(selected)]).mean()
        for j,key in enumerate(keys):
            mass=probabilities[j]-(1./len(selected) if j in selected else 0.)
            grad+=20*mass*np.outer(q,key)
    n=corpus.scope.questions
    return float(result/n+ridge*np.sum(w*w)/2),(grad/n+ridge*w).ravel()


def run():
    parent=parent_modules()
    _,grade,_,io,_,model=parent
    sys.path.insert(0,str(HERE/'e441-verified'))
    generated=import_module('fixture_e441')
    sys.path.remove(str(HERE/'e441-verified'))
    train,_=generated.corpus('fit',448,5)
    tune,_=generated.corpus('tuning',449,3)
    metric,_=generated.corpus('official-test',450,3)
    gen=np.random.default_rng(44809)
    zeros=gen.normal(size=len(train.kref))
    sample=Ragged(train,zeros,chunk=3)
    ridge=.1
    weight=gen.normal(size=(sample.d,sample.d))/20.
    direction=gen.normal(size=weight.shape)
    direction/=np.linalg.norm(direction)
    mass=sample.mass(train.supports)
    f,df,_,_=sample.objective(weight.ravel(),mass,ridge)
    pure,pure_grad=independently(train,zeros,weight,ridge)
    assert abs(f-pure)<2e-15 and np.max(abs(df-pure_grad))<2e-15
    v=1e-5
    y1=sample.objective((weight+v*direction).ravel(),mass,ridge)[0]
    y0=sample.objective((weight-v*direction).ravel(),mass,ridge)[0]
    assert abs((y1-y0)/(2*v)-df@direction.ravel())<1e-8
    alt=weight+direction/10
    second=sample.objective(alt.ravel(),mass,ridge)[0]
    assert second>=f+.1*float(df@direction.ravel())+.5*ridge*.1**2
    assert np.array_equal(sample.logits(np.zeros_like(weight)).view(np.uint64),zeros.view(np.uint64))
    limited,short=solve(sample,train.supports,ridge,evaluations=1)
    assert short['objective_gradient_evaluations']==1 and not short['certificate_passed']
    assert not np.any(limited)
    theta,summary=solve(sample,train.supports,ridge)
    numerical_certificate(summary)
    assert summary['objective_final']<summary['objective_initial']
    assert spectrum(theta)['algebraic_rank_at_matrix_epsilon_tolerance']>0
    audits=[model.matched_null(train,s)[1] for s in model.SCHEDULE.seeds]
    ancestry={'null_position_bin_counts':audits,'fit_and_tuning_artifacts':{'fit':train.pins,'tuning':tune.pins}}
    note,states=fit_models(train,tune,parent,ancestry)
    assert note['fit_certificate_admits_assessment'] and len(states)==6
    assert [z['ridge'] for z in note['true_grid']]==list(RIDGES)
    assert [z['seed'] for z in note['matched_null_grid']]==list(model.SCHEDULE.seeds)
    assert all(z['gap_bound_nats']<=GAP for z in note['true_grid']+note['matched_null_grid'])
    with TemporaryDirectory() as directory:
        out=Path(directory).resolve()/'selection'
        case=SimpleNamespace(output=out,selection=out,stage_sha256=generated.hex_pin('stage'),
                             handoff_sha256=generated.hex_pin('owner'),e441_selection_sha256=generated.hex_pin('old'))
        case.selection_sha256=save_fit(case,note,states,train,tune,parent,0.)
        with patch('stage_e446.DIMS',sample.d):
            _,readback=approved_fit(case,ancestry,parent)
            for old,new in zip(states.values(),readback,strict=True):
                assert np.array_equal(old.view(np.uint64),new.view(np.uint64))
        damaged=note.copy()
        damaged['fit_certificate_admits_assessment']=False
        other=out.parent/'unapproved'
        case.output,case.selection=other,other
        case.selection_sha256=save_fit(case,damaged,{},train,tune,parent,0.)
        stop(lambda:approved_fit(case,ancestry,parent))
    zero_logits=np.zeros((len(model.arms()),len(metric.kref)),np.float64)
    new_logits=zero_logits[:6].copy()
    for i,support in enumerate(metric.supports):
        new_logits[0,metric.offsets[i]+np.asarray(support)]=2.
    prior=grade.Rated({},zero_logits,stable_rank(zero_logits,metric.offsets,parent),metric.offsets)
    current=grade.Rated({},new_logits,stable_rank(new_logits,metric.offsets,parent),metric.offsets)
    data,capacity=method_vectors(current,prior,metric.supports,parent)
    findings=aggregate(data,capacity,draws=1024)
    assert findings['all_descriptive_checks_passed'] and findings['components']==3
    assert findings['method_metrics']['full_true']['fits']==1
    assert findings['full_true_minus']['hybrid']['strict_exclusive']['crossed_component_comparator_seed_95'] is None
    assert findings['full_true_minus']['full_permuted']['strict_exclusive']['crossed_component_comparator_seed_95']==[1.,1.]
    return {'all_passed':True,'generated_only':True,'manual_full_list_gradient_and_directional_derivative':True,
            'strong_convexity_lower_model_and_gap_numerics':True,'cap_and_conditional_assessment_rejection':True,
            'original_anchor_exact_at_zero':True,'five_position_matched_null_ledger_and_all_ridges':True,
            'certificate_is_recomputed_in_distinct_arithmetic':True,'selected_matrix_seals_and_reload_bitwise':True,
            'strict_ties_and_deterministic_vs_fit_ci_denominators':True}


if __name__=='__main__':
    import json
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
