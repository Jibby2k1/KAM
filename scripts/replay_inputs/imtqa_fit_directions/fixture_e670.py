"""Generated explicit two-switch identities and full E668 fit-width diagnostics."""

import argparse
from fractions import Fraction as Q
import json
import os
from pathlib import Path
import sys
from time import monotonic
from types import SimpleNamespace

for flag in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[flag]='1'


def fixture(stage):
    sys.path.insert(0,str(stage))
    import diagnose_e670 as audit
    import fixture_custody_e668 as known
    import interval_e668 as iv
    import ranker_e668 as rank
    import numpy as np
    # Coordinatewise dense-dot gradient from a two-query switch with legal distinct physical ordinals.
    eye=np.eye(4,dtype='<f4')
    q=eye[:2]
    bank=eye[[2,3,0,1]]
    p=np.array([0,4],dtype='<i8')
    f=rank.carrier(q,bank,p,np.zeros(2,dtype='<i8'),np.arange(4,dtype='<i4'))
    rows={a: np.array(z,dtype='<i8') for a,z in zip(rank.ARMS,[
        [[0,0,2],[1,1,3]],[[0,0,3],[1,1,2]],[[0,0,2],[1,1,3]]],strict=True)}
    output,n,g=audit.exact_switches(f,audit.EmbeddingReplay(q,(bank,)),rows)
    assert output==(Q(-1),Q(-1),Q(),Q()) and n==g==1
    b=np.eye(4,dtype='<f8')
    active,zero,terms=audit.descent_geometry(f,rank.Chart(b,(.25,.25),{}),rank._arms(f,rows))
    assert np.allclose((zero[rank.ARMS[0]][0]+zero[rank.ARMS[0]][1])*.5,[-2.5,-2.5,0,0])
    assert terms['unequal_base_negative_scores_and_responsibilities']==2
    assert terms['unequal_responsibility_remainder_norm'][0]>0
    a=np.float32(1/np.sqrt(2.))
    q_equal=np.array([[a,a,0.,0.],[-a,-a,0.,0.]],dtype='<f4')
    f_equal=rank.carrier(q_equal,bank,p,np.zeros(2,dtype='<i8'),np.arange(4,dtype='<i4'))
    equal_a,equal_b,equal_terms=audit.descent_geometry(f_equal,rank.Chart(b,(.25,.25),{}),
                                                     rank._arms(f_equal,rows))
    assert equal_terms['unequal_base_negative_scores_and_responsibilities']==0
    assert equal_terms['unequal_responsibility_remainder_norm'][0]==0
    assert equal_terms['unequal_responsibility_remainder_norm'][1]<1e-12
    assert equal_terms['equalized_within_query_responsibility_switch_norm'][0]>0
    chosen=iv.point(np.array([1.,0.,0.,0.]))
    opposite=iv.point(np.array([-1.,0.,0.,0.]))
    result=audit.scheme(dict(zip(rank.ARMS,(chosen,opposite,chosen),strict=True)),np.eye(4)[:3],(.25,.25))
    assert not result['common_axis_defined'] and result['initial_row_column_cosine'][1]<-.9999999999
    assert result['arms'][rank.ARMS[0]]['saved_fit_components']['signed_common_projection'] is None
    test=iv.point(np.array([1.,2.,0.,0.]))
    assert audit.decompose(test,chosen,None,(1.,1.))['orthogonal_norm'][0]<2
    assert audit.decompose(test,chosen,None,(1.,1.))['orthogonal_norm'][1]>2
    # Complete original role shape with generated exact atom and supervisory schedules only.
    payload,supervision=known.generated_role('fit')
    observer=audit.PreserveNumericalWitness(known.FeatureStub(None,known.LOCK))
    fin,census=rank.embeddings_from_e665(payload,observer)
    expanded,_=rank.expansion(payload,supervision)
    witnesses=observer.witnesses(payload)
    selected=rank.fit(fin,expanded)
    complete=audit.diagnose(fin,selected,witnesses,expanded)
    assert complete['fit_questions']==248 and complete['candidate_occurrences']==10082
    assert complete['fit_gadgets']==124 and complete['e667_exact_scalar_identities']==47616
    assert complete['archived_fit_norm_intervals_replayed']
    corrupted=witnesses.queries.copy()
    corrupted[0,0]+=np.float32(.125)
    try:
        audit.exact_switches(fin,audit.EmbeddingReplay(corrupted,witnesses.banks),expanded)
    except ValueError as exc:
        assert str(exc)=='e668-exact-e667-unweighted-two-switch-identity'
    else:
        raise AssertionError('changed witness accepted')
    for scenario in ('anchored','shared_zero_baseline'):
        assert complete[scenario]['common_axis_defined']
        for info in complete[scenario]['arms'].values():
            assert info['first_order_proxy_distance_over_fit_radius'][0]>=0
    return {'only_generated':True,'owner_roles_and_model_assets_opened':0,'full_generated_shape':census['queries'],
            'exact_switch_and_anchor_fixture':True,'matched_equal_within_query_base_fixture':True,
            'undefined_common_direction_fixture':True,
            'mutated_exact_feature_join_stopped':True,'diagnostic':complete}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--e668-ranker',type=Path,required=True)
    a=cli.parse_args()
    shell=monotonic()
    out=fixture(a.e668_ranker.resolve(strict=True))
    out['elapsed_s']=monotonic()-shell
    print(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False))
