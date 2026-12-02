"""Generated exact ordering, optimum witness, failure partition and sealed replay fixtures."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from midpoint_e455 import descending_and_group, exact_deltas, projected_fields, reference_limits
from report_e455 import summarize
from stage_e455 import digest, inherited, read_blind, write_blind


def reject(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('malformed midpoint or role seal accepted')


def true_min(u,v,a,b,c):
    return min(min(u[i]+c[i]-u[j]-c[j],v[j]+c[j]-v[i]-c[i]) for i in a for j in b)


def pure_cases():
    q=((F(2),F(0),F(1)),(F(1),F(0),F(-1)))
    for a,b in (((0,),(1,)),((0,2),(1,)),((1,),(0,2))):
        d=[u-v for u,v in zip(*q,strict=True)]
        max_value=(min(d[i] for i in a)-max(d[i] for i in b))/2
        midpoint=tuple(-(u+v)/2 for u,v in zip(*q,strict=True))
        brute=max(true_min(*q,a,b,z) for z in product((F(i,2) for i in range(-6,7)),repeat=3))
        assert brute==true_min(*q,a,b,midpoint)==max_value
    zero=np.float64(0.)
    eps=np.float64(2.**-54)
    u=np.array([1.,1.,1.],np.float64)
    v=np.array([eps,zero,-eps],np.float64)
    assert np.array_equal(u-v,[1.,1.,1.])  # Rounded D incorrectly ties every candidate.
    original,best,_=reference_limits(u,v,(0,),(1,))
    assert original==best==-1
    _,_,d,_=exact_deltas(u,v)
    desc,asc,group=descending_and_group(d)
    assert desc==[2,1,0] and asc==[0,1,2] and group.tolist()==[2,1,0]
    d_test=[2,1,1,2,0]
    assert descending_and_group(d_test)[:2]==([0,3,1,2,4],[4,1,2,0,3])
    return {'brute_common_bias_optimum_equals_midpoint':True,'exact_dyadic_distinguishes_rounded_false_ties':True,
            'canonical_ordinal_breaks_ties_both_directions':True}


def ratio_reference(scores,offsets):
    for r in range(0,len(offsets)-1,2):
        a,b,c=offsets[r:r+3]
        for s in scores:
            diff=[F.from_float(float(u))-F.from_float(float(v)) for u,v in zip(s[a:b],s[b:c],strict=True)]
            yield (sorted(range(b-a),key=lambda j:(-diff[j],j)),sorted(range(b-a),key=lambda j:(diff[j],j)))


def grouped(modules):
    c,rank,owner=modules
    arms=c.fit0.arms(rank.SCHEDULE)
    n,d=5,10
    offsets=np.arange(2*n+1,dtype=np.int64)*d
    support=[((0,2),(1,2)),((0,1,2,3),(3,4,5,6)),((0,),(1,)),((0,),(1,)),((0,1,2,3,4,5),(6,))]
    supports=tuple(v for pair in support for v in pair)
    scores=np.zeros((len(arms),offsets[-1]),np.float64)
    shape=[(3.,-3.),(-3.,3.),(2.,2.),(3.,0.),(4.,3.)]
    for i,arm in enumerate(arms):
        for j,base in enumerate(shape):
            a,b,k=offsets[2*j:2*j+3]
            group=set(supports[2*j])-set(supports[2*j+1])
            first,second=base if arm['arm']=='true' else (0.,0.)
            for z in group:
                scores[i,a+z],scores[i,b+z]=first,second
    old_order=np.stack([c.model0.stable_ranks(row,offsets) for row in scores])
    rating=c.grade0.Rated({'arms':arms,'score_data_sha256':digest(b'fake immutable scores'),'rows':2*n,
                           'candidates':int(offsets[-1])},scores,old_order,offsets)
    return rating,supports


def replay(home,modules):
    c,rank,owner=modules
    rating,supports=grouped(modules)
    widths,unions=owner.capacities(supports)
    a=SimpleNamespace(output=home/'blind',stage_sha256=digest(b'stage'),handoff_sha256=digest(b'handoff'),
         e450_stage_sha256=c.E450_STAGE,selection_sha256=digest(b'selected'),rank_sha256=digest(b'ranking'),role='official-test')
    with patch.object(owner,'open_key',side_effect=AssertionError('owner labels entered blind score')):
        a.midpoint_sha256=write_blind(a,rating,modules)
        a.midpoint=a.output
    seal,ranks,groups=read_blind(a,rating,modules)
    assert seal['native_labels_opened'] is False
    for index,(left,right) in enumerate(ratio_reference(rating.scores,rating.offsets)):
        tw,arm=divmod(index,len(ranks))
        lo,mi,hi=rating.offsets[2*tw:2*tw+3]
        assert ranks[arm,lo:mi].tolist()==left and ranks[arm,mi:hi].tolist()==right
    a.role='official-development'
    reject(lambda:read_blind(a,rating,modules))
    code=summarize(rating,ranks,groups,supports,widths,unions,modules,draws=1024)
    assert code['no_original_strict_success_lost'] and code['query_blind_all_exact_directional_ties']
    all_=code['source_stratum_results']['all_components']['scores']
    firm=all_['method_metrics']['true']
    assert all_.get('original_endpoints')==10 and firm['scored_component_fit_trials']==25
    for k in ('original_strict','direction_wrong','direction_tied','imbalance_original_zero','imbalance_original_negative'):
        assert firm['case_counts'][k]==5
    assert firm['case_counts']['midpoint_strict']==15 and firm['original_strict_failures']==20
    assert firm['original_macro_metrics']['strict_exclusive']==.2 and firm['midpoint_macro_metrics']['strict_exclusive']==.6
    diffuse=all_['paired_midpoint_minus_original_by_method']
    assert diffuse['hybrid']['strict_exclusive']['crossed_component_and_fit_seed_95'] is None
    assert diffuse['true']['strict_exclusive']['point_difference']==.4
    q=code['source_stratum_results']['shared_support_union_above_5']['source_feasibility']
    assert q['components']==2 and q['both_endpoint_arities_fit']['5']==1
    return {'sealed_blind_rank_and_exact_full_fractions_agree':True,'fail_closed_on_role_mismatch':True,
            'native_label_api_unreachable_in_blind_fixture':True,'all_five_failure_partition_cases_exact':True,
            'one_and_five_fit_intervals_and_support_feasibility':True,'strict_recovery_without_strict_loss':True}


if __name__=='__main__':
    modules,_=inherited()
    with TemporaryDirectory() as scratch:
        result={'generated_only':True,'passed':True,**pure_cases(),**replay(Path(scratch).resolve(),modules)}
        print(modules[0].io.encode(result).decode().strip())
