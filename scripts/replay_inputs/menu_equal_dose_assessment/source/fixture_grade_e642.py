"""Generated-only exact equal-dose decisions and complete before-key ingress refusals."""

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
from io import BytesIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import grade_e642 as g
from inherited_grade_e632 import Rejected


def expect_refusal(action,key):
    try:
        action()
    except Rejected as error:
        assert str(error)==key,(str(error),key)
    else:
        raise AssertionError('missing generated refusal '+key)


def examples(role,scenario='positive',stock_n=None):
    n=g.ROLES[role]
    stock_n=n if stock_n is None else stock_n
    truth=np.empty((n,2,2,2,2),dtype=np.int8)
    strata=g.independently_registered_strata(role)
    logits=np.zeros(g.base.shape(role),dtype='<f4')
    for f,l,m,q,w in product(range(n),range(2),range(2),range(2),range(2)):
        col=(f+q+w)%2
        truth[f,l,m,q,w]=col
        stock=8 if f<stock_n else 0
        logits[0,f,l,m,q,w,col]=stock
        for arm in range(1,len(logits)):
            position,attr=(arm-1)//3,(arm-1)%3
            if scenario=='crossed-layout-ranking':
                effect=((2,5),(0,7))[l][position] if not attr else 8 if attr==1 else 0
            elif not attr:
                difference={'positive':3,'practical-null':.5,'boundary':1,'alternating':0 if q else 2}[scenario]
                effect=1.5+(difference if position==l else 0)
            elif attr==1:
                effect=1+(1 if position==l and scenario=='boundary' else 0)
            else:
                effect=.5
            logits[arm,f,l,m,q,w,col]=stock-effect
    g.base.validate_truth(role,truth,strata)
    g.base.validate_logits(role,logits)
    return logits,truth,strata


def science():
    positive=g.scientific('assessment',*examples('assessment','positive'))
    assert positive['classification']=='menu-following-equal-dose'
    assert all(positive['registered_one_sided_bounds'][k]['lower_sign_exact']==1 for k in g.REGISTERED[:-1])
    assert positive['registered_one_sided_bounds']['C']['mean_exact']=='3'
    assert positive['registered_one_sided_bounds']['g_A']['mean_exact']=='3'
    assert positive['registered_one_sided_bounds']['g_B']['mean_exact']=='3'
    crossed=g.scientific('assessment',*examples('assessment','crossed-layout-ranking'))
    assert crossed['classification']=='menu-following-equal-dose'
    assert crossed['descriptive_paired_estimates']['d0']['mean_logits']==-3
    assert crossed['registered_one_sided_bounds']['g_A']['mean_exact']==crossed['registered_one_sided_bounds']['g_B']['mean_exact']=='2'
    practical=g.scientific('assessment',*examples('assessment','practical-null'))
    assert practical['classification']=='below-one-logit' and practical['registered_one_sided_bounds']['1-C']['adjusted_lower_exact']=='1/2'
    border=g.scientific('assessment',*examples('assessment','boundary'))
    assert border['classification']=='unclassified' and border['registered_one_sided_bounds']['1-C']['lower_sign_exact']==0
    assert border['registered_one_sided_bounds']['C-C_global']['lower_sign_exact']==0
    dilute=g.scientific('assessment',*examples('assessment','alternating'))
    assert dilute['classification']=='unclassified' and dilute['registered_one_sided_bounds']['C:alternate']['lower_sign_exact']==0
    stock=g.scientific('assessment',*examples('assessment','practical-null',95))
    assert stock['classification']=='stock-floor-stop' and stock['registered_one_sided_bounds']['1-C']['lower_sign_exact']==1
    assert not stock['decision']['excludes_one_logit_at_this_dose']
    admit=g.scientific('commissioning',*examples('commissioning','positive',48))
    assert admit['stock_pass'] and admit['stock_strict_both_layout_all_sixteen']==48
    return {key:value['classification'] for key,value in [('positive',positive),('practical_null',practical),('unclassified',border),
                                                         ('stock_floor',stock),('query_specific_null',dilute),('position_matched_but_within_layout_reversed',crossed)]}


def independent_rng_and_limb():
    strata=g.independently_registered_strata('assessment')
    members=np.stack([np.flatnonzero((strata==cell).all(axis=1)) for cell in g.STRATA])
    seed=np.random.Generator(np.random.PCG64(638109))
    raw=seed.integers(16,size=(65536,8,16),dtype=np.int64)
    ids=np.take_along_axis(np.broadcast_to(members,(65536,8,16)),raw,axis=2).reshape((65536,128))
    normal=np.column_stack((np.arange(128), np.arange(128)**2*(-1)**np.arange(128))).astype(object)
    fast=g.exact_bootstrap(members,normal)
    assert np.array_equal(fast,normal.astype(np.int64)[ids].sum(axis=1))
    huge=normal[:,:1]*2**140+5
    exact=g.exact_bootstrap(members,huge)
    assert all(int(observed)==int(n)*2**140+640 for observed,n in zip(exact[:,0],fast[:,0],strict=True))
    number=sorted(map(int,fast[:,1]))
    h=Fraction(65535,160)
    i,m=h.numerator//h.denominator,h%1
    expected=number[i]*(1-m)+number[i+1]*m
    assert g.base.quantile(number,Fraction(1,160))==expected
    return True


def owner_worker_rows(role,truth,strata):
    blind=[]; owners=[]
    for f,l,m,q,w in product(range(g.ROLES[role]),range(2),range(2),range(2),range(2)):
        address={'family':sha256(f'e642-fixture-family-{f}'.encode()).hexdigest(),
                 'layout':g.LAYOUTS[l],'mirror':g.base.MIRRORS[m],'query':g.QUERIES[q],'world':w}
        tokens=[123]*68
        positions=(48,50) if l==0 else (55,57)
        tokens[positions[0]]=100;tokens[positions[1]]=200
        blind.append(address|{'tokens':tokens})
        first,second=(100,200) if truth[f,l,m,q,w]==0 else (200,100)
        owners.append(address|{'target_token_id':first,'other_token_id':second,'stratum':strata[f].tolist()})
    return blind,owners


def counted(total,zero=0,miss=0):
    return {'pairs_total':total,'matched_positive_pairs':total-zero-miss,'zero_original_cap_pairs':zero,'renderer_miss_pairs':miss}


def dose(role):
    n=g.ROLES[role]
    cols={str(i):counted(n*8,4,4) for i in range(45,59)}
    strata={name:counted(n*14,7,7) for name in g.CELLS}
    total=counted(n*112,56,56)
    matched=total['matched_positive_pairs']
    def hm(count,low,avg,high):
        return {'count':count,'min':low,'mean':avg,'max':high}
    lanes={}
    width=n*56
    for l,p in product(g.LAYOUTS,repeat=2):
        positive=width-56
        common={'original_active_norm':hm(width,2.0,2.0,2.0),'issued_norm':hm(width,0.,positive/width,1.),
                'alpha':hm(width,0.,.5*positive/width,.5),'direction_cosine':hm(positive,.99,.99,.99),
                'radial_dot':hm(width,-.2,0.,.2)}
        lanes[l+':'+p]={'layout':l,'position':p,'rows_per_arm':width,'fragment':'menu' if l==p else 'neutral',
                        'arms':{arm:deepcopy(common) for arm in ('active','global-signed','block')}}
    return total | {'target_percent_counts':{'100':matched-60,'97':40,'94':20,'90':0},
                    'by_absolute_coordinate':cols,'by_source_stratum':strata,'by_layout_position':lanes,
                    'source_stratum_order_sha256':g.ordered_stratum_digest(g.independently_registered_strata(role)),
                    'cohort_sha256':'a'*64,'renderer_evaluations':6*matched,'fallback_direction_searches':0,
                    'engagement':{'minimum_coordinate_fraction':[95,100],'minimum_stratum_fraction':[90,100],
                                  'each_coordinate_pass':True,'each_stratum_pass':True,'pass':True},
                    'checks':{'matched_issued_writes':6*matched,'simultaneous_noop_issued_writes':672,
                              'maximum_cross_ratio_squared_ceiling_1e9':1020100000,
                              'minimum_direction_cosine_squared_floor_1e9':960400000,
                              'all_exact_issued_writes_rechecked_before_scoring':True}}


def write_bytes(path,raw):
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha256(raw).hexdigest()


def seal(args,tech,score,arr=None,extra=False):
    if arr is not None:
        out=BytesIO()
        members={'menu_logits':arr}
        if extra:
            members['unexpected']=np.array([1])
        np.savez(out,**members)
        raw=out.getvalue()
        args.menu_logits_sha256=write_bytes(args.scores/'compact.private.npz',raw)
        score['compact']={'file':'compact.private.npz','sha256':args.menu_logits_sha256,'bytes':len(raw),
                          'arrays':{'menu_logits':{'dtype':'<f4','shape':list(arr.shape)}}}
    args.technical_sha256=write_bytes(args.scores/'technical.safe.json',g.canonical(tech))
    score['technical_sha256']=args.technical_sha256
    args.score_sha256=write_bytes(args.scores/'score.safe.json',g.canonical(score))


def grade_receipts(args,worker,logits):
    role=args.role
    common=g.physical_common(args,worker)
    timing={'model_load_and_fixed_setup_s':2.0,'commissioning_capture_s':8.0,'technical_replay_s':5.0,
            'worst_edited_score_b8_s':.15,'worst_compact_reduce_b8_s':.01}
    matching={'measured_total_s':g.ROLES[role]*.02,'max_family_s':.04,'projected_assessment_matching_s':5.12}
    forecast=g.projection_check(timing,matching,role)
    plan=g.base.call_plan(role)
    arms=list(g.ARMS[:len(logits)])
    tech=common|{'status':'technical-pass','arms':arms,'geometry':g.base.GEOMETRY,
                 'full_logit_canaries':dict.fromkeys(g.base.CANARY_FIELDS,128),'cross_query_prefix_pairs':8*g.ROLES[role],
                 'cross_layout_prefix_pairs':8*g.ROLES[role],'all_host_issued_and_off_band_bits_checked':True,'layer':16,
                 'mask_sha256':g.base.causal_mask_hash(),'dose':dose(role),'call_plan':plan,'timing':timing,
                 'matching_timing':matching,'assessment_projected_seconds':forecast,'effective_reserved_cap_bytes':95*2**30,
                 'technical_peak_reserved_bytes':14*2**30,'tf32':False,'full_vocab_or_hidden_archived':False}
    artifact=common|{'status':'complete-keyless-compact-score','arms':arms,'axes':g.base.AXES,
                     'candidate_column_order':'ascending-token-id','score_calls':plan['score_b8'],'total_b8_calls':plan['total_planned_b8'],
                     'elapsed_seconds':170.0,'peak_reserved_bytes':15*2**30,'full_vocab_or_hidden_archived':False}
    seal(args,tech,artifact,logits)
    return tech,artifact


def ingress():
    logits,truth,strata=examples('commissioning','positive',48)
    worker_rows,owner_rows=owner_worker_rows('commissioning',truth,strata)
    worker={'prompt_sha256':'4'*64,'family_roster_sha256':'5'*64}
    with TemporaryDirectory(prefix='e642-grade-generated-') as temp:
        p=Path(temp).resolve()
        args=SimpleNamespace(role='commissioning',stage_sha256='1'*64,source_sha256='2'*64,worker_sha256='3'*64,
                             owner_receipt_sha256='6'*64,commissioning_grade_sha256=None,owner=p/'keys',scores=p,tokenizer=p/'tokenizer')
        tech,record=grade_receipts(args,worker,logits)
        accesses=[]
        def load_owner(*passed,**kwargs):
            accesses.append(1)
            assert passed[0]==args.owner and kwargs=={'tokenizer_dir':args.tokenizer}
            return {},owner_rows
        source=SimpleNamespace(load_owner=load_owner)
        successful=g.grade_with_owner(args,source,worker,worker_rows)
        assert successful['stock_pass'] and accesses==[1]
        g.commissioning_gate(successful,args.stage_sha256,args.source_sha256)
        assert successful['match_engagement_passed'] and successful['keys_stayed_local']
        attempts=[]
        def bad_technical(edit,reason):
            damaged=deepcopy(tech)
            edit(damaged)
            seal(args,damaged,deepcopy(record))
            expect_refusal(lambda:g.grade_with_owner(args,source,worker,worker_rows),reason)
            attempts.append(reason)
        bad_technical(lambda d:d['dose']['checks'].update(maximum_cross_ratio_squared_ceiling_1e9=1020100001),
                      'exact-directed-extrema-prove-dose-and-angle')
        bad_technical(lambda d:d['dose']['checks'].update(minimum_direction_cosine_squared_floor_1e9=960399999),
                      'exact-directed-extrema-prove-dose-and-angle')
        bad_technical(lambda d:d['dose']['checks'].update(simultaneous_noop_issued_writes=670),
                      'complete-six-ray-writes-and-paired-noop-attestation')
        bad_technical(lambda d:d['dose'].update(source_stratum_order_sha256='b'*64),
                      'pre-key-exact-physical-source-stratum-commitment')
        bad_technical(lambda d:d['matching_timing'].update(projected_assessment_matching_s=5.11),
                      'independent-matching-engineering-time-projection')
        bad_technical(lambda d:d['dose']['by_layout_position']['early:late']['arms']['block']['alpha'].update(max=1.0001),
                      'no-extrapolation-and-exact-integer-alpha-grid-extrema')
        bad_technical(lambda d:d['dose']['target_percent_counts'].update({'94':21}),'exact-first-admitted-staircase-target-census')
        def forged_coord_gate(document):
            # Redistribute matches between coordinates so both aggregate partitions still sum exactly.
            coords=document['dose']['by_absolute_coordinate']
            for key,amount in (('45',-30),('46',6),('47',6),('48',6),('49',6),('50',6)):
                row=coords[key]
                row['matched_positive_pairs']+=amount
                if amount<0:
                    row['renderer_miss_pairs']-=amount
                else:
                    row['renderer_miss_pairs']-=4;row['zero_original_cap_pairs']-=2
            # Rebalance types within one nonfailed coordinate to preserve the global zero/miss totals.
            coords['45']['renderer_miss_pairs']-=10
            coords['45']['zero_original_cap_pairs']+=10
        bad_technical(forged_coord_gate,'independent-exact-integer-engagement-gate')
        def forged_stratum_gate(document):
            table=document['dose']['by_source_stratum']
            for name,change in zip(g.CELLS,(-80,14,14,14,14,14,10,0),strict=True):
                row=table[name]
                row['matched_positive_pairs']+=change
                row['zero_original_cap_pairs']-=change//2
                row['renderer_miss_pairs']-=change//2
        bad_technical(forged_stratum_gate,'independent-exact-integer-engagement-gate')
        bad_technical(lambda d:d['dose']['by_layout_position']['early:late']['arms']['block']['issued_norm'].update(max=3.),
                      'issued-dose-aggregates-under-each-original-active-cap')
        damaged=deepcopy(record)
        damaged['axes']=deepcopy(damaged['axes']);damaged['axes']['layout'].reverse()
        seal(args,tech,damaged)
        expect_refusal(lambda:g.grade_with_owner(args,source,worker,worker_rows),'exact-unmodified-bare-arm-axes-and-complete-call-counts')
        attempts.append('reordered-compact-axis')
        seal(args,tech,record,logits,extra=True)
        expect_refusal(lambda:g.grade_with_owner(args,source,worker,worker_rows),'compact-zip-sole-bounded-npy')
        attempts.append('second-compact-member')
        assert accesses==[1]
        expect_refusal(lambda:g.commissioning_gate(successful|{'stock_strict_both_layout_all_sixteen':47},
                                                   args.stage_sha256,args.source_sha256),'positive-commissioning-stock-competence')
    return len(attempts)


def registered_parent_fixture():
    good={'study':g.base.STUDY,'status':'assessment-graded','role':'assessment','complete':True,
          'stage_sha256':g.E632_STAGE,'protocol_sha256':g.base.PROTOCOL,'registration_sha256':g.base.REGISTRATION,
          'families':128,'views':2048,'technical_pass':True,'stock_pass':True,'keys_stayed_local':True,
          'complete_compact_inputs_authenticated_before_key':True,'row_scores_or_targets_emitted':False,
          'classification':'menu-following','decision':{'menu_following':True},'stock_strict_both_layout_all_sixteen':128}
    g.parent_gate(good)
    expect_refusal(lambda:g.parent_gate(good|{'classification':'unclassified'}),'registered-positive-e632-reference')


def run():
    registered_parent_fixture()
    classifications=science()
    limb=independent_rng_and_limb()
    count=ingress()
    return {'generated_only':True,'classifications':classifications,'exact_stratified_pcg64_and_limb_replay':limb,
            'matched_pair_and_custody_fail_closed_controls':count,'commissioning_48_family_floor':True,
            'technical_refusals_precede_any_owner_key_access':True,'both_active_and_sham_crossover_arms_retained':True}


if __name__=='__main__':
    print(g.canonical(run()).decode(),end='')
