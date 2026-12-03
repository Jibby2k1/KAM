"""Independent E638 equal-dose owner grade on complete E642 compact physical scores."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import math
import os
from pathlib import Path
import re
import stat
from zipfile import BadZipFile

import numpy as np

import inherited_grade_e632 as base


HERE=Path(__file__).resolve().parent
STUDY='kam-e642-menu-equal-dose-v1'
PROTOCOL='396abab3556ad75facecab3cd82ed7d64d737db26652b4830ce2bcd72b1faa78'
REGISTRATION='d20ce0d73257f47a15847ad5b0bb4c757ca50d66c195a81c02e3e440c0a9783a'
E632='409567af5fa5263877eacec4ccc6c8565bba7d020bb3ffd0a93e71b3816c24be'
E632_STAGE='507fdea8fef6a54175bc4e3831b72594c2915f01e1015ed06b0eed1d821386a0'
INHERITED='48978880d5ba2251b3b96f96a551f85b1aec3f1059789761f19a5746fd7c8f0d'
DRAWS, SEED = 65_536, 638_109
LOWER=Fraction(1,160)
DESC=(Fraction(1,40),Fraction(39,40))
REGISTERED=('C','g_A','g_B','C:factual','C:alternate','C-C_global','C-C_block','1-C')
ROLES, FLOOR = base.ROLES, base.FLOOR
LAYOUTS, QUERIES, EDITS, ARMS, STRATA = base.LAYOUTS, base.QUERIES, base.EDITS, base.ARMS, base.STRATA
NEED_GRADE={'grade_e642.py','inherited_grade_e632.py','fixture_grade_e642.py','grade-generated.safe.json','GRADE_ABI_E642.md',
            'PROSPECTIVE_E638.md','REGISTRATION_E638.json'}

need, equals, pin, canonical = base.need, base.equals, base.pin, base.canonical


def exact_record(number):
    return {'exact_logits':str(number),'logits':float(number)}


def science_columns(margin,denominator):
    # Common units are 1/(16*denominator). Sum the two world margins and the two mirror views.
    delta=(margin[0:1]-margin[1:]).sum(axis=(3,5))
    columns={}
    effects={}
    for il,layout in enumerate(LAYOUTS):
        for ia,arm in enumerate(ARMS[1:]):
            per=delta[ia,:,il,:]
            pooled=2*per.sum(axis=1)
            effects[layout,arm,'pooled']=pooled
            columns[f'M:{layout}:{arm}']=pooled
            for iq,query in enumerate(QUERIES):
                value=4*per[:,iq]
                effects[layout,arm,query]=value
                columns[f'M:{layout}:{arm}:{query}']=value
    for query in ('pooled',*QUERIES):
        suffix='' if query=='pooled' else ':'+query
        for edit,sham_tag in zip(EDITS,('','_global','_block'),strict=True):
            early_arm,late_arm=f'early-{edit}',f'late-{edit}'
            g_a=effects['early',early_arm,query]-effects['late',early_arm,query]
            g_b=effects['late',late_arm,query]-effects['early',late_arm,query]
            need(all(x%2==0 for x in g_a+g_b),'exact-even-balanced-crossover-units')
            cols={f'g_A{sham_tag}{suffix}':g_a,f'g_B{sham_tag}{suffix}':g_b,f'C{sham_tag}{suffix}':(g_a+g_b)//2}
            if not sham_tag:
                cols[f'd0{suffix}']=effects['early',early_arm,query]-effects['early',late_arm,query]
                cols[f'd1{suffix}']=effects['late',late_arm,query]-effects['late',early_arm,query]
            columns.update(cols)
    columns['C-C_global']=columns['C']-columns['C_global']
    columns['C-C_block']=columns['C']-columns['C_block']
    columns['1-C']=16*denominator-columns['C']
    need(set(REGISTERED)<=set(columns) and len(REGISTERED)==len(set(REGISTERED))==8,'exact-eight-bound-contrast-roster')
    need(np.array_equal(columns['g_A']+columns['g_B'],columns['d0']+columns['d1']),
         'exact-layout-versus-position-crossover-equivalence')
    return columns


def resamples(members,chunk=256):
    rng=np.random.Generator(np.random.PCG64(SEED))
    stratum=np.arange(8)[None,:,None]
    for start in range(0,DRAWS,chunk):
        choices=rng.integers(16,size=(min(chunk,DRAWS-start),8,16),dtype=np.int64)
        yield members[stratum,choices].reshape((-1,128))


def exact_bootstrap(members,columns):
    peak=max(abs(int(value)) for value in columns.flat)
    ordinary=128*peak<=np.iinfo(np.int64).max
    if ordinary:
        input_values=columns.astype(np.int64)
    else:
        sign=np.where(columns<0,-1,1)
        # Each signed 16-bit limb can be summed without overflow across the 128 family draws.
        limbs=[((abs(columns)>>shift)&65535).astype(np.int64)*sign for shift in range(0,peak.bit_length(),16)]
    results=np.empty((DRAWS,columns.shape[1]),dtype=np.int64 if ordinary else object)
    cursor=0
    for draw in resamples(members):
        if ordinary:
            batch=input_values[draw].sum(axis=1,dtype=np.int64)
        else:
            batch=np.zeros((len(draw),columns.shape[1]),dtype=object)
            for limb in reversed(limbs):
                batch=(batch<<16)+limb[draw].sum(axis=1,dtype=np.int64)
        results[cursor:cursor+len(draw)]=batch
        cursor+=len(draw)
    need(cursor==DRAWS,'all-fixed-balanced-draws')
    return results


def scientific(role,logits,target,strata):
    base.validate_logits(role,logits)
    members=base.validate_truth(role,target,strata)
    assessment=role=='assessment'
    signs,margin,den=base.signs_and_margins(logits,target,assessment)
    counts=base.strict_counts(signs)
    stock=counts['baseline']['both_layouts']['strict_correct_families_all_views']
    result={'stock_strict_both_layout_all_sixteen':stock,'stock_floor':FLOOR[role],
            'stock_pass':stock>=FLOOR[role],'raw_menu_counts':counts}
    if not assessment:
        return result
    statistics=science_columns(margin,den)
    sums=exact_bootstrap(members,np.column_stack(tuple(statistics.values())))
    scale=16*den*128
    means,lower,descriptive={},{},{}
    for column,(name,values) in enumerate(statistics.items()):
        means[name]=Fraction(sum(values),scale)
        ordered=np.sort(sums[:,column])
        lo,hi=[base.quantile(ordered,q)/scale for q in DESC]
        descriptive[name]={'mean_logits':float(means[name]),'descriptive_paired_95_logits':[float(lo),float(hi)]}
        if name in REGISTERED:
            lower[name]=base.quantile(ordered,LOWER)/scale
    stock_pass=result['stock_pass']
    positives={name:lower[name]>0 for name in REGISTERED[:-1]}
    positive=stock_pass and means['C']>=1 and all(positives.values()) and all(
        means[f'M:{layout}:{layout}-active']>=1 for layout in LAYOUTS)
    below_one=stock_pass and lower['1-C']>0
    classification=('menu-following-equal-dose' if positive else 'below-one-logit' if below_one else
                    'unclassified' if stock_pass else 'stock-floor-stop')
    return result | {
        'classification':classification,'decision':{'affirmative_menu_following':positive,
            'excludes_one_logit_at_this_dose':below_one,'adjusted_lower_all_first_seven_positive':all(positives.values()),
            'pooled_C_at_least_one_logit':means['C']>=1,
            'both_menu_occupying_active_cells_at_least_one_logit':all(means[f'M:{l}:{l}-active']>=1 for l in LAYOUTS)},
        'registered_one_sided_bounds':{name:descriptive[name] | {
            'mean_exact':str(means[name]),'adjusted_lower_exact':str(lower[name]),'adjusted_lower_logits':float(lower[name]),
            'lower_sign_exact':int(lower[name]>0)-int(lower[name]<0)} for name in REGISTERED},
        'menu_occupying_active_point_effects_exact':{layout:exact_record(means[f'M:{layout}:{layout}-active']) for layout in LAYOUTS},
        'descriptive_paired_estimates':descriptive,
        'bootstrap':{'draws':DRAWS,'seed':SEED,'strata':8,'families_each':16,'one_sided_contrasts':8,
                     'lower_quantile':'1/160','interpolation':'linear','rng':'PCG64','draw_order':'draw-stratum-member',
                     'comparisons_and_bounds_decided_exactly_before_display_rounding':True},
    }


COMMON_BACKEND=base.BACKEND
COUNTERS={'pairs_total','matched_positive_pairs','zero_original_cap_pairs','renderer_miss_pairs'}
SCALARS={'maximum_cross_ratio_squared_ceiling_1e9','minimum_direction_cosine_squared_floor_1e9'}
COORDINATES=tuple(str(i) for i in range(45,59))
CELLS=tuple(''.join(map(str,s)) for s in STRATA)
TARGETS=('100','97','94','90')
SCALE=1_000_000_000


def aggregate_row(row,denominator):
    need(type(row) is dict and set(row)==COUNTERS and all(type(row[k]) is int and 0<=row[k]<=denominator for k in COUNTERS),
         'exact-complete-paired-dose-counters')
    need(row['pairs_total']==denominator and sum(row[k] for k in COUNTERS if k!='pairs_total')==denominator,
         'mutually-exclusive-complete-zero-miss-or-match-census')


def group_counts(groups,keys,each,whole):
    need(type(groups) is dict and set(groups)==set(keys),'complete-registered-dose-partition-roster')
    for row in groups.values():
        aggregate_row(row,each)
    need(all(sum(groups[k][field] for k in keys)==whole[field] for field in COUNTERS),
         'independent-coordinate-and-source-stratum-partition-sums')


def moments(record,count,*,nonnegative):
    need(type(record) is dict and set(record)=={'count','min','mean','max'} and type(record['count']) is int
         and record['count']==count,'exact-lane-aggregate-moment-census')
    low,avg,high=(record[key] for key in ('min','mean','max'))
    if not count:
        need(low is avg is high is None,'unpopulated-dose-aggregate-moment')
        return
    need(all(type(v) in (int,float) and math.isfinite(v) for v in (low,avg,high)) and low<=high and
         (not nonnegative or low>=0),'finite-dose-extrema-and-radial-domain')
    budget=1e-10*max(1.,abs(low),abs(high))
    need(low-budget<=avg<=high+budget,'aggregate-dose-weighted-mean-between-extrema')


def independently_registered_strata(role):
    n=ROLES[role]
    rank=sorted(range(n),key=lambda i:(sha256(f'kam-e638-family-source-v1|cell|{role}|{i}'.encode('ascii')).hexdigest(),i))
    by_ordinal=np.empty((n,3),dtype=np.int8)
    for position,ordinal in enumerate(rank):
        by_ordinal[ordinal]=STRATA[position//(n//8)]
    return by_ordinal


def dose_core(dose,role):
    names=COUNTERS | {'by_absolute_coordinate','by_source_stratum','target_percent_counts','engagement','checks',
                      'by_layout_position','cohort_sha256','renderer_evaluations','fallback_direction_searches',
                      'source_stratum_order_sha256'}
    need(type(dose) is dict and set(dose)==names and pin(dose['cohort_sha256']) and pin(dose['source_stratum_order_sha256']),
         'exact-matching-certificate-fields-and-commitments')
    need(dose['source_stratum_order_sha256']==ordered_stratum_digest(independently_registered_strata(role)),
         'pre-key-exact-physical-source-stratum-commitment')
    n=ROLES[role]
    total,per_coordinate,per_stratum=n*8*14,n*8,(n//8)*8*14
    whole={k:dose[k] for k in COUNTERS}
    aggregate_row(whole,total)
    coords,strata=dose['by_absolute_coordinate'],dose['by_source_stratum']
    group_counts(coords,COORDINATES,per_coordinate,whole)
    group_counts(strata,CELLS,per_stratum,whole)
    matched=dose['matched_positive_pairs']
    targets=dose['target_percent_counts']
    need(type(targets) is dict and set(targets)==set(TARGETS) and all(type(i) is int and 0<=i<=matched for i in targets.values())
         and sum(targets.values())==matched,'exact-first-admitted-staircase-target-census')
    each_coord=all(100*coords[k]['matched_positive_pairs']>=95*per_coordinate for k in COORDINATES)
    each_stratum=all(100*strata[k]['matched_positive_pairs']>=90*per_stratum for k in CELLS)
    equals(dose['engagement'],{'minimum_coordinate_fraction':[95,100],'minimum_stratum_fraction':[90,100],
                              'each_coordinate_pass':each_coord,'each_stratum_pass':each_stratum,
                              'pass':each_coord and each_stratum},'independent-exact-integer-engagement-gate')
    need(each_coord and each_stratum,'registered-coordinate-and-stratum-engagement-floor')
    proof=dose['checks']
    fixed={'matched_issued_writes':6*matched,'simultaneous_noop_issued_writes':6*(total-matched),
           'all_exact_issued_writes_rechecked_before_scoring':True}
    need(type(proof) is dict and set(proof)==set(fixed)|SCALARS and all(proof[k]==v and type(proof[k]) is type(v) for k,v in fixed.items()),
         'complete-six-ray-writes-and-paired-noop-attestation')
    ratio=proof['maximum_cross_ratio_squared_ceiling_1e9']
    cosine=proof['minimum_direction_cosine_squared_floor_1e9']
    need(type(ratio) is type(cosine) is int and SCALE<=ratio<=1020100000 and 960400000<=cosine<=SCALE,
         'exact-directed-extrema-prove-dose-and-angle')
    attempts=dose['renderer_evaluations']
    searches=dose['fallback_direction_searches']
    nonzero=total-dose['zero_original_cap_pairs']
    need(type(attempts) is type(searches) is int and 6*matched<=attempts<=600*nonzero and 0<=searches<=24*nonzero,
         'complete-bounded-staircase-search-telemetry')
    return coords


def projection_check(timing,matching,role):
    prediction=base.projection(timing)
    expected={'measured_total_s','max_family_s','projected_assessment_matching_s'}
    need(type(matching) is dict and set(matching)==expected and all(base.positive_seconds(x) for x in matching.values()),
         'finite-full-shape-bf16-matcher-time')
    seconds=matching['measured_total_s']
    worst=matching['max_family_s']
    need(worst<=seconds<=ROLES[role]*worst+1e-8 and matching['projected_assessment_matching_s']==128*worst
         and timing['commissioning_capture_s']>=64*worst,
         'independent-matching-engineering-time-projection')
    return prediction


def parent_gate(aggregate):
    values={'study':base.STUDY,'status':'assessment-graded','role':'assessment','complete':True,'stage_sha256':E632_STAGE,
            'protocol_sha256':base.PROTOCOL,'registration_sha256':base.REGISTRATION,'families':128,'views':2048,
            'technical_pass':True,'stock_pass':True,'keys_stayed_local':True,
            'complete_compact_inputs_authenticated_before_key':True,'row_scores_or_targets_emitted':False,
            'classification':'menu-following'}
    equals({k:aggregate.get(k) for k in values},values,'registered-positive-e632-reference')
    need(aggregate.get('decision',{}).get('menu_following') is True and
         type(aggregate.get('stock_strict_both_layout_all_sixteen')) is int and
         96<=aggregate['stock_strict_both_layout_all_sixteen']<=128,'registered-e632-menu-and-original-stock-proof')


def commissioning_gate(grade,stage_sha,source_sha):
    values={'study':STUDY,'status':'commissioning-graded','role':'commissioning','complete':True,
            'stage_sha256':stage_sha,'source_sha256':source_sha,'protocol_sha256':PROTOCOL,
            'registration_sha256':REGISTRATION,'e632_grade_sha256':E632,'families':64,'views':1024,
            'technical_pass':True,'stock_floor':48,'stock_pass':True,'assessment_engineering_fit':True,
            'match_engagement_passed':True,'keys_stayed_local':True,'complete_compact_inputs_authenticated_before_key':True,
            'row_scores_or_targets_emitted':False}
    equals({k:grade.get(k) for k in values},values,'registered-positive-e642-commissioning-grade')
    for name in ('worker_receipt_sha256','owner_receipt_sha256','technical_sha256','score_sha256',
                 'menu_logits_sha256','prompt_sha256','roster_sha256','source_stratum_order_sha256'):
        need(pin(grade.get(name)),'positive-commissioning-complete-commitments')
    stock=grade.get('stock_strict_both_layout_all_sixteen')
    need(type(stock) is int and 48<=stock<=64,'positive-commissioning-stock-competence')
    duration=projection_check(grade['engineering_timing'],grade['matching_timing'],'commissioning')
    need(duration==grade['assessment_projected_seconds'] and duration<1800,'commissioning-match-and-complete-wall-gate')


def physical_common(args,worker):
    old=base.physical_common(args,worker)
    difference={'e631_protocol_sha256','e631_registration_sha256','e623_safe_assessment_sha256'}
    return {k:v for k,v in old.items() if k not in difference} | {
        'study':STUDY,'e638_protocol_sha256':PROTOCOL,'e638_registration_sha256':REGISTRATION,
        'e632_safe_assessment_sha256':E632}


def dose_contract(dose,role):
    coords=dose_core(dose,role)
    cells=dose['by_layout_position']
    names={f'{layout}:{position}' for layout,position in product(LAYOUTS,repeat=2)}
    need(type(cells) is dict and set(cells)==names,'complete-dose-layout-position-table')
    for cell,value in cells.items():
        layout,position=cell.split(':')
        group=(range(45,52) if position=='early' else range(52,59))
        rows=ROLES[role]*8*7
        positives=sum(coords[str(i)]['matched_positive_pairs'] for i in group)
        keys={'layout','position','rows_per_arm','fragment','arms'}
        need(type(value) is dict and set(value)==keys,'exact-layout-position-aggregate-fields')
        equals({k:value[k] for k in keys-{'arms'}},{'layout':layout,'position':position,'rows_per_arm':rows,
                   'fragment':'menu' if layout==position else 'neutral'},'exact-dose-layout-band-and-cell-denominator')
        variants=value['arms']
        need(type(variants) is dict and set(variants)=={'active','global-signed','block'},'complete-per-cell-active-and-two-shams')
        for variant,v in variants.items():
            moments_names={'original_active_norm','issued_norm','alpha','direction_cosine','radial_dot'}
            need(type(v) is dict and set(v)==moments_names,'complete-per-cell-ray-summary')
            for name,x in v.items():
                moments(x,positives if name=='direction_cosine' else rows,nonnegative=name!='radial_dot')
            equals(v['original_active_norm'],variants['active']['original_active_norm'],'same-raw-active-length-on-all-three-rays')
            alpha=v['alpha']
            need(0<=alpha['min']<=alpha['max']<=1 and all(float(alpha[a]*65536).is_integer() for a in ('min','max')),
                 'no-extrapolation-and-exact-integer-alpha-grid-extrema')
            if positives:
                cosine=v['direction_cosine']
                need(math.nextafter(.98,0.)<=cosine['min']<=cosine['max']<=math.nextafter(1.,math.inf),
                     'displayed-directions-agree-with-certified-angle')
            expected_zero=rows>positives
            issued=v['issued_norm']
            need((issued['min']==0)==expected_zero and (alpha['min']==0)==expected_zero and
                 (v['radial_dot']['min']<=0<=v['radial_dot']['max'] if expected_zero else True),
                 'zero-or-miss-rows-are-joint-represented-noops')
            raw=v['original_active_norm']
            tolerance=1e-10*max(1.,raw['mean'],raw['max'])
            need(all(issued[name]<=raw[name]+tolerance for name in ('min','mean','max')),
                 'issued-dose-aggregates-under-each-original-active-cap')


def read_doc(path,expected,label):
    need(path.is_absolute() and path.parent.resolve(strict=True)==path.parent,'absolute-canonical-owner-artifact')
    return base.parse_doc(base.authenticated(path,expected,262_144,label,private=True))


def admit_scores(args,worker):
    root=args.scores
    need(root.is_absolute() and root.resolve(strict=True)==root and root.is_dir() and
         {path.name for path in root.iterdir()}=={'technical.safe.json','score.safe.json','compact.private.npz'},
         'closed-canonical-role-score-directory')
    tech=read_doc(root/'technical.safe.json',args.technical_sha256,'technical-receipt')
    score=read_doc(root/'score.safe.json',args.score_sha256,'score-receipt')
    common=physical_common(args,worker)
    need(set(tech)==set(common)|base.TECH_FIELDS|{'status','matching_timing'},'exact-technical-equal-dose-field-roster')
    need(set(score)==set(common)|base.SCORE_FIELDS|{'status'},'exact-compact-score-field-roster')
    arms=list(ARMS[:base.shape(args.role)[0]])
    n=ROLES[args.role]
    fixed_plan=base.call_plan(args.role)
    required=common | {'status':'technical-pass','arms':arms,'geometry':base.GEOMETRY,
        'full_logit_canaries':dict.fromkeys(base.CANARY_FIELDS,128),'cross_query_prefix_pairs':8*n,
        'cross_layout_prefix_pairs':8*n,'all_host_issued_and_off_band_bits_checked':True,'layer':16,
        'mask_sha256':base.causal_mask_hash(),'call_plan':fixed_plan,'tf32':False,'full_vocab_or_hidden_archived':False}
    equals({k:tech[k] for k in required},required,'exact-full-logit-geometry-and-scope-parity')
    dose_contract(tech['dose'],args.role)
    forecast=projection_check(tech['timing'],tech['matching_timing'],args.role)
    need(type(tech['assessment_projected_seconds']) in (int,float) and forecast==tech['assessment_projected_seconds']
         and (args.role=='commissioning' or forecast<1800),'exact-technical-inherited-complete-wall-projection')
    cap,tech_peak,score_peak=(tech['effective_reserved_cap_bytes'],tech['technical_peak_reserved_bytes'],score['peak_reserved_bytes'])
    need(all(type(v) is int for v in (cap,tech_peak,score_peak)) and 0<tech_peak<=score_peak<=cap<=96*2**30,
         'possible-effective-one-device-reservation-cap')
    sealed=common | {'status':'complete-keyless-compact-score','technical_sha256':args.technical_sha256,
                      'arms':arms,'axes':base.AXES,'candidate_column_order':'ascending-token-id',
                      'score_calls':fixed_plan['score_b8'],'total_b8_calls':fixed_plan['total_planned_b8'],
                      'full_vocab_or_hidden_archived':False}
    equals({k:score[k] for k in sealed},sealed,'exact-unmodified-bare-arm-axes-and-complete-call-counts')
    need(base.positive_seconds(score['elapsed_seconds']) and score['elapsed_seconds']<1800,'complete-application-within-wall')
    arr=base.compact_read(root,args.menu_logits_sha256,score['compact'],args.role)
    return arr,tech,score


def ordered_stratum_digest(strata):
    return sha256(''.join(''.join(str(int(t)) for t in bits)+'\n' for bits in strata).encode('ascii')).hexdigest()


def grade_with_owner(args,source,worker,worker_rows):
    # First authenticate both numerical receipts and the exact compact payload. No key path is touched above this point.
    logits,tech,score=admit_scores(args,worker)
    _,owner_rows=source.load_owner(args.owner,args.owner_receipt_sha256,worker,args.worker_sha256,worker_rows,
                                  tokenizer_dir=args.tokenizer)
    target,strata=base.owner_truth(owner_rows,worker_rows,args.role)
    roster=ordered_stratum_digest(strata)
    need(roster==tech['dose']['source_stratum_order_sha256'] and
         np.array_equal(strata,independently_registered_strata(args.role)),'dose-source-placement-strata-are-exact-owner-order')
    result=scientific(args.role,logits,target,strata)
    return {'study':STUDY,'status':args.role+'-graded','role':args.role,'complete':True,'stage_sha256':args.stage_sha256,
            'source_sha256':args.source_sha256,'protocol_sha256':PROTOCOL,'registration_sha256':REGISTRATION,
            'e632_grade_sha256':E632,'commissioning_grade_sha256':args.commissioning_grade_sha256,
            'families':ROLES[args.role],'views':16*ROLES[args.role],'technical_pass':True,'match_engagement_passed':True,
            'assessment_engineering_fit':tech['assessment_projected_seconds']<1800,
            'assessment_projected_seconds':tech['assessment_projected_seconds'],'engineering_timing':tech['timing'],
            'matching_timing':tech['matching_timing'],'worker_receipt_sha256':args.worker_sha256,
            'owner_receipt_sha256':args.owner_receipt_sha256,'technical_sha256':args.technical_sha256,
            'score_sha256':args.score_sha256,'menu_logits_sha256':args.menu_logits_sha256,
            'prompt_sha256':worker['prompt_sha256'],'roster_sha256':worker['family_roster_sha256'],
            'source_stratum_order_sha256':roster,'keys_stayed_local':True,'complete_compact_inputs_authenticated_before_key':True,
            'row_scores_or_targets_emitted':False,'dose_aggregate':tech['dose'],'physical_application_seconds':score['elapsed_seconds'],
            'physical_peak_reserved_bytes':score['peak_reserved_bytes']} | result


def work(args,source):
    ancestor=args.e632_safe
    need(ancestor.is_absolute() and ancestor.resolve(strict=True)==ancestor,'canonical-prior-public-safe-parent')
    parent_gate(base.doc(ancestor,E632,'e632-prior-positive-assessment'))
    need(source.stage(args.source_sha256)==args.source_sha256,'exact-fresh-e642-source-stage')
    if args.role=='assessment':
        need(args.commissioning_grade is not None and pin(args.commissioning_grade_sha256),'assessment-positive-commissioning-pin')
        commission=read_doc(args.commissioning_grade,args.commissioning_grade_sha256,'commissioning-admission')
        commissioning_gate(commission,args.stage_sha256,args.source_sha256)
    else:
        need(args.commissioning_grade is None and args.commissioning_grade_sha256 is None,
             'commissioning-has-no-assessment-input')
    owner_role=source.scope_gate(args.role,stage_sha256=args.stage_sha256,source_sha256=args.source_sha256,
                                 commissioning_grade=args.commissioning_grade,
                                 commissioning_grade_sha256=args.commissioning_grade_sha256)
    need(owner_role==args.commissioning_grade_sha256,'identical-independent-source-role-guard')
    worker,rows=source.load_worker(args.worker,args.worker_sha256,stage_sha256=args.stage_sha256,
                                   role=args.role,commissioning_grade_sha256=args.commissioning_grade_sha256)
    need(worker['source_sha256']==args.source_sha256 and worker['role']==args.role and
         worker['commissioning_grade_sha256']==args.commissioning_grade_sha256,'exact-keyless-source-and-prior-binding')
    return grade_with_owner(args,source,worker,rows)


def source_members(path,stage):
    raw=base.authenticated(path,stage,24_576,'pinned-manifest')
    names={}
    for line in raw.decode('ascii').splitlines():
        stamp,name=line.split('  ',1)
        p=Path(name)
        need(pin(stamp) and not p.is_absolute() and '..' not in p.parts and name not in names and p.as_posix()==name,
             'closed-source-stage-members')
        names[name]=stamp
    return names


def assembled_grade_stage(root,stage_pin,source_pin):
    manifest=source_members(root/'E642_STAGE.sha256',stage_pin)
    roster={f'source/{name}' for name in NEED_GRADE | {'E642_GRADE.sha256','source_e642.py','E642_SOURCE.sha256'}}
    need(roster<=set(manifest) and manifest['source/E642_SOURCE.sha256']==source_pin and
         manifest['source/inherited_grade_e632.py']==INHERITED and manifest['source/PROSPECTIVE_E638.md']==PROTOCOL
         and manifest['source/REGISTRATION_E638.json']==REGISTRATION,'complete-owner-grade-and-frozen-source-pins')
    for member in sorted(roster):
        f=root/member
        need(f.resolve(strict=True)==f,'canonical-pinned-code-members')
        base.authenticated(f,manifest[member],262_144,'assembled-owner-grade-member')
    grade_pin=manifest['source/E642_GRADE.sha256']
    own=source_members(root/'source/E642_GRADE.sha256',grade_pin)
    need(own=={name:manifest[f'source/{name}'] for name in NEED_GRADE},'independent-standalone-owner-grade-seal')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--role',choices=ROLES,required=True)
    for name in ('worker','owner','scores','tokenizer','e632-safe','output'):
        p.add_argument('--'+name,type=Path,required=True)
    for name in ('stage','source','worker','owner-receipt','technical','score','menu-logits'):
        p.add_argument('--'+name+'-sha256',required=True)
    p.add_argument('--commissioning-grade',type=Path)
    p.add_argument('--commissioning-grade-sha256')
    args=p.parse_args()
    try:
        assembled_grade_stage(HERE.parent,args.stage_sha256,args.source_sha256)
        import source_e642 as source

        parent=args.output.parent
        need(args.output.is_absolute() and parent.resolve(strict=True)==parent and not args.output.exists()
             and not args.output.is_symlink() and stat.S_IMODE(parent.stat().st_mode)==0o700 and
             parent.stat().st_uid==os.geteuid(),'fresh-owner-only-aggregate-output')
        raw=canonical(work(args,source))
        fd=os.open(args.output,os.O_CREAT|os.O_EXCL|os.O_WRONLY|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'wb') as out:
            out.write(raw)
            out.flush()
            os.fsync(out.fileno())
        print(sha256(raw).hexdigest())
    except base.Rejected as exc:
        raise SystemExit(f'e642-grade-{exc}') from None
    except (ValueError,TypeError,OSError,KeyError,AttributeError,IndexError,OverflowError,BadZipFile,EOFError):
        raise SystemExit('e642-grade-fail-closed') from None


if __name__=='__main__':
    main()
