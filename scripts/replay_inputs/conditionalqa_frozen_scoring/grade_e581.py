"""Calibrate on original dev, or grade held ranks after full blind authentication."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from math import fsum
from pathlib import Path
from time import perf_counter
import zipfile

import numpy as np

import common_e580 as c
import score_e580 as score


DRAWS = 20_000
SEED = 574097
MODES = {'calibration':c.DEV,'held':c.HELD}
COMMON = {'handoff','handoff_sha256','materializer_stage_sha256','rank','rank_sha256','gold'}
HELD_EXTRAS = {'calibration','calibration_sha256'}
KS = (3,5,10)


def rank_auth(config,scope,role):
    directory=Path(config['rank'])
    src,widths=score.source_header(config['handoff'],config['handoff_sha256'],config['materializer_stage_sha256'],role)
    rank=c.record(directory/'rank.safe.json',config['rank_sha256'],private=True)
    fixed={}
    if role==c.HELD:
        w=score.calibration_record(config['calibration'],config['calibration_sha256'],scope)
        fixed={'fit_sha256':c.FIT,'matrix_sha256':c.MATRICES,'e495_stage_sha256':c.E495,
               'calibration_sha256':config['calibration_sha256'],'hybrid_dense_weight':w}
    rows,width=src['census']['requests'],src['census']['candidate_occurrences']
    c.check(rank,{**scope,**fixed,'study':c.RANK,'role':role,'status':'complete','release_id':src['release_id'],
                  'rows':rows,'candidate_occurrences':width,'short_bank_endpoints':src['census']['full_bank_width_below_five_endpoints'],
                  'arms':list(c.ARMS[role]),'no_gold_or_pairs_opened':True,'no_other_query_used_for_scoring':True,
                  'repeat_and_compatible_bits_exact':True},'exact_complete_rank_before_owner_key')
    expected={k:src[k] for k in ('source_safe_sha256','blind_receipt_sha256','tokens_sha256','request_index_sha256','lexical_terms_sha256')}
    expected.update({'handoff_sha256':config['handoff_sha256'],'materializer_stage_sha256':config['materializer_stage_sha256']})
    pins=rank['source_pins']
    c.check(pins,expected,'exact_rank_and_source_commitments')
    c.require(set(pins)==set(expected)|{'features_sha256','encoding_receipt_sha256'} and all(c.is_pin(v) for v in pins.values())
              and c.is_pin(rank['ranking_sha256']) and 0<rank['rank_cpu_seconds']<900,'required_rank_custody_fields')
    arr=c.npz(c.read(directory/score.PRIVATE_RANK,rank['ranking_sha256'],c.CAP,private=True),score.RANK_FIELDS)
    vals,ranks,ptr,refs,ids=(arr[k] for k in ('scores','ranked_ordinals','candidate_indptr','candidate_reference','request_ids'))
    c.require(vals.dtype==np.float64 and vals.shape==(len(c.ARMS[role]),width) and np.isfinite(vals).all() and
              ranks.dtype==np.int32 and ranks.shape==vals.shape and score.vector_offsets(ptr,rows,width,1) and
              Counter(map(int,np.diff(ptr)))=={w:2*n for w,n in widths.items()} and refs.dtype==np.int32 and refs.shape==(width,) and
              (refs>=0).all(),'exact_rank_array_shape_and_pointer')
    score.check_ids(ids,rows)
    c.require(np.array_equal(score.stable(vals,ptr),ranks),'independent_stable_full_rank_recompute')
    return src,rank,arr


def owner_pairs(key,src,arr):
    fields={'study':c.GOLD,'role':src['role'],'release_id':src['release_id'],'source_safe_sha256':src['source_safe_sha256'],
            'token_receipt_sha256':src['blind_receipt_sha256'],'tokens_sha256':src['tokens_sha256'],
            'request_index_sha256':src['request_index_sha256']}
    c.check(key,fields,'separate_authenticated_e572_gold')
    c.require(set(key)==set(fields)|{'pairs'},'exact_owner_grading_key_fields')
    pairs=key['pairs']
    nc,ns,_=c.SCOPES[src['role']]
    c.require(type(pairs) is list and len(pairs)==nc,'exact_one_pair_per_source_component')
    ptr,refs,ids=(arr[k] for k in ('candidate_indptr','candidate_reference','request_ids'))
    seen,pairids,banks=set(),set(),set()
    joined=[]
    for x in pairs:
        c.require(type(x) is dict and set(x)=={'pair','members','candidate_bank_width','keyed_original_tagged_bank','strong',
              'nonadjacent','different_section'} and c.is_pin(x['pair']) and x['pair'] not in pairids and
              c.is_pin(x['keyed_original_tagged_bank']) and x['keyed_original_tagged_bank'] not in banks and
              type(x['candidate_bank_width']) is int and all(type(x[k]) is bool for k in ('strong','nonadjacent','different_section'))
              and type(x['members']) is list and len(x['members'])==2 and
              (x['strong'] or not (x['nonadjacent'] or x['different_section'])),'exact_opaque_component_fields')
        pairids.add(x['pair'])
        banks.add(x['keyed_original_tagged_bank'])
        ords,labels,b = [],[],[]
        for member in x['members']:
            c.require(type(member) is dict and set(member)=={'request','support_ordinals','ordinal'} and
                      type(member['ordinal']) is int,'exact_owner_endpoint_fields')
            i=member['ordinal']
            c.require(0<=i<len(ids) and i not in seen and c.is_pin(member['request']) and
                      bytes(ids[i]).hex()==member['request'],'unique_authentic_opaque_endpoint_join')
            seen.add(i)
            values=member['support_ordinals']
            width=ptr[i+1]-ptr[i]
            c.require(type(values) is list and values and all(type(v) is int for v in values) and
                      values==sorted(set(values)) and min(values)>=0 and max(values)<width==x['candidate_bank_width'],
                      'exact_source_ordered_support_inside_bank')
            ords.append(i)
            labels.append(set(values))
            b.append(refs[ptr[i]:ptr[i+1]])
        a,d=labels
        ex=(a-d,d-a)
        c.require(ords[0]<ords[1] and np.array_equal(b[0],b[1]) and all(ex) and (not x['strong'] or min(map(len,ex))>=2),
                  'same_complete_occurrence_bank_and_both_exclusive_sets')
        joined.append((ords,labels,ex,x))
    c.require(seen==set(range(len(ids))) and sum(x[-1]['strong'] for x in joined)==ns and [x['pair'] for x in pairs]==sorted(pairids),
               'complete_frozen_owner_pair_cover_and_order')
    if src['role']==c.HELD:
        c.require(sum(x[-1]['nonadjacent'] for x in joined)==300 and sum(x[-1]['different_section'] for x in joined)==135,
                  'exact_e570_shape_strata')
    if 'endpoints_support_fits_at_5' in src['census']:
        actual={'endpoints_support_fits_at_3':sum(len(g)<=3 for _,pair,_,_ in joined for g in pair),
                'endpoints_support_fits_at_5':sum(len(g)<=5 for _,pair,_,_ in joined for g in pair),
                'both_support_sets_fit_at_5':sum(max(map(len,pair))<=5 for _,pair,_,_ in joined),
                'pair_union_fits_at_5':sum(len(pair[0]|pair[1])<=5 for _,pair,_,_ in joined)}
        c.check(src['census'],actual,'exact_owner_support_feasibility_census')
    return joined


def endpoints(vals,ranks,support):
    idx=sorted(support)
    places=np.flatnonzero(np.isin(ranks,idx))+1
    c.require(len(places)==len(idx),'exact_full_rank_contains_all_support_once')
    maximum=float(vals.max())
    result={'ap':float(np.mean(np.arange(1,len(idx)+1)/places)),
            'positive_nll':float(maximum + np.log(np.exp(vals-maximum).sum()) - vals[idx].mean())}
    for k in KS:
        n=int((places <= min(k,len(vals))).sum())
        result[f'recall_at_{k}']=n/len(idx)
        result[f'complete_at_{k}']=n==len(idx)
    return result


def row_exact(first,second,ex):
    a,b=map(sorted,ex)
    left=(first[a].min(),first[b].max())
    right=(second[b].min(),second[a].max())
    raw=left[0]>left[1] and right[0]>right[1]
    raw_margin_zero=left[0]==left[1] or right[0]==right[1]
    any_raw_cross_tie=bool(set(first[a]).intersection(first[b]) or set(second[a]).intersection(second[b]))
    def delta(i):
        return Fraction(float(first[i]))-Fraction(float(second[i]))
    da={delta(i) for i in a}
    db={delta(i) for i in b}
    gap=min(da)-max(db)
    return {'raw_strict':bool(raw),'raw_bottleneck_tie':bool(raw_margin_zero),'raw_any_exclusive_tie':any_raw_cross_tie,
            'direction':gap>0,'direction_bottleneck_tie':gap==0,'direction_any_exclusive_tie':bool(da&db),
            'either_full_inventory_score_tie':len(set(first))!=len(first) or len(set(second))!=len(second)}


def absolute(columns,ranks,ptr,joined):
    out={}
    for arm,vals,ordinals in zip(columns[0],columns[1],ranks,strict=True):
        rows=[]
        for (i,j),(a,b),ex,shape in joined:
            lo,hi=ptr[i:i+2]
            left=vals[lo:hi]
            r1=ordinals[lo:hi]
            lo,hi=ptr[j:j+2]
            right=vals[lo:hi]
            r2=ordinals[lo:hi]
            ra,rb=endpoints(left,r1,a),endpoints(right,r2,b)
            row=row_exact(left,right,ex)
            for k in ra:
                row['endpoint_'+k]=(float(ra[k])+float(rb[k]))/2
            for k in KS:
                both=ra[f'complete_at_{k}'] and rb[f'complete_at_{k}']
                row[f'both_complete_at_{k}']=both
                row[f'raw_strict_and_both_complete_at_{k}']=row['raw_strict'] and both
            rows.append(row)
        out[arm]=rows
    return out


def compute_grid(ca,bm,ptr,joined):
    grid=[]
    labels={i:g for (i,j),(a,b),_,_ in joined for i,g in ((i,a),(j,b))}
    for w in c.WEIGHTS:
        h=score.hybrid(ca,bm,ptr,w)
        ranking=score.stable(h.reshape(1,-1),ptr)[0]
        grid_results=[endpoints(h[lo:hi],ranking[lo:hi],labels[i])
                      for i,(lo,hi) in enumerate(zip(ptr[:-1],ptr[1:],strict=True))]
        grid.append({'dense_weight':w,'map':fsum(x['ap'] for x in grid_results)/len(grid_results),
                     'complete5':fsum(x['complete_at_5'] for x in grid_results)/len(grid_results),
                     'positive_nll':fsum(x['positive_nll'] for x in grid_results)/len(grid_results)})
    best=min(grid,key=lambda a:(-a['map'],-a['complete5'],a['positive_nll'],abs(a['dense_weight']-.50),a['dense_weight']))
    return grid,best['dense_weight']


def paired(rows):
    contrasts=(('directional','ordinary','direction'),('directional','swapped','direction'),
               ('directional','ordinary','endpoint_complete_at_5'),('directional','ordinary','raw_strict_and_both_complete_at_5'))
    vals=np.asarray([[float(a[field])-float(b[field]) for a,b in zip(rows[top],rows[bottom],strict=True)]
                     for top,bottom,field in contrasts],np.float64)
    n=vals.shape[1]
    rng=np.random.Generator(np.random.PCG64(SEED))
    out=np.empty((len(contrasts),DRAWS),np.float64)
    for start in range(0,DRAWS,512):
        stop=min(start+512,DRAWS)
        idx=rng.integers(n,size=(stop-start,n),dtype=np.int32)
        out[:,start:stop]=vals[:,idx].mean(axis=-1)
    report=[]
    for i,(top,bottom,metric) in enumerate(contrasts):
        v=Fraction(int((vals[i]*2).sum()),2*n)
        l,h=map(float,np.quantile(out[i],[.025,.975],method='linear'))
        primary=i<2
        report.append({'arm':top,'comparator':bottom,'metric':metric,'components':n,'estimate':float(v),
                       'exact_estimate':[v.numerator,v.denominator],'interval_95':[l,h],
                       'practical_5pp_ruled_out':h<.05 if primary else None,
                       'gate_passed':bool(v>=Fraction(1,20) and l>0 if primary else l>=-.03)})
    return report


def summarize(stats, joined):
    n=len(joined)
    def aggregate(indices):
        return {arm:{k:fsum(values[i][k] for i in indices)/len(indices) for k in values[0]}
                for arm,values in stats.items()} if len(indices) else {}
    strata={
        'strong':lambda a,b,s:s['strong'],
        'strong_nonadjacent':lambda a,b,s:s['nonadjacent'],
        'strong_different_section':lambda a,b,s:s['different_section'],
        'both_supports_individually_fit_at_five':lambda a,b,s:max(len(a),len(b))<=5,
        'either_support_above_five':lambda a,b,s:max(len(a),len(b))>5,
        'union_at_most_five':lambda a,b,s:len(a|b)<=5,
        'union_above_five':lambda a,b,s:len(a|b)>5,
        'full_bank_below_five':lambda a,b,s:s['candidate_bank_width']<5}
    detail={}
    for name,keep in strata.items():
        idx=[i for i,(_,span,_,x) in enumerate(joined) if keep(*span,x)]
        detail[name]={'pairs':len(idx),'endpoints':2*len(idx),'arms':aggregate(idx)}
    result={'pairs':n,'endpoints':2*n,'arms':aggregate(range(n)),'strata':detail}
    if 'directional' in stats:
        ci=paired(stats)
        result.update({'paired_interval_draws':DRAWS,'paired_interval_seed':SEED,'paired_comparisons':ci,
                       'primary_direction_passed':all(x['gate_passed'] for x in ci[:2]),
                       'both_availability_guards_passed':all(x['gate_passed'] for x in ci[2:]),
                       'overall_practical_transfer_gate_passed':all(x['gate_passed'] for x in ci)})
    return result


def run(config,scope,role,output):
    started=perf_counter()
    c.require(set(config)==COMMON|(HELD_EXTRAS if role==c.HELD else set()),'exact_owner_grade_configuration')
    src,rank,arr=rank_auth(config,scope,role)
    joined=owner_pairs(c.record(config['gold'],src['owner_gold_key_sha256'],private=True,cap=3*c.MIB),src,arr)
    ptr,values,ranked=arr['candidate_indptr'],arr['scores'],arr['ranked_ordinals']
    report=summarize(absolute((c.ARMS[role],values),ranked,ptr,joined),joined)
    info={**scope,'study':c.GRADE,'role':role,'status':'complete','source_safe_sha256':src['source_safe_sha256'],
          'handoff_sha256':config['handoff_sha256'],'rank_sha256':config['rank_sha256'],'ranking_sha256':rank['ranking_sha256'],
          'gold_opened_only_after_complete_rank_authentication':True,'pairs':len(joined),'endpoints':2*len(joined),
          'strong_pairs':sum(x[-1]['strong'] for x in joined),'original_publisher_test_opened':False,
          'aggregate':report,'owner_rows_emitted':False,'no_label_conditioned_capacity_oracles':True}
    if role==c.DEV:
        grid,w=compute_grid(*values,ptr,joined)
        info.update({'phase':'calibration','held_gold_or_scores_opened':False,'grid':grid,'selected_dense_weight':w,
                     'dev_materializer_stage_sha256':config['materializer_stage_sha256']})
        filename='calibration.safe.json'
    else:
        info.update({'phase':'held','calibration_sha256':config['calibration_sha256'],'fit_sha256':c.FIT,
                     'matrix_sha256':c.MATRICES,'rank_native_exact_dyadic_stored_score_direction':True})
        filename='aggregate.safe.json'
    c.require(perf_counter()-started<900,'bounded_owner_grade_time')
    return c.release(output,filename,info)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=tuple(MODES),required=True)
    p.add_argument('--stage-sha256',required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        print(run(c.record(a.config,None,private=True),c.stage(a.stage_sha256),MODES[a.phase],a.output))
    except (TypeError,ValueError,KeyError,OSError,OverflowError,zipfile.BadZipFile):
        raise SystemExit('e581-exact-owner-grade-admission-stop') from None


if __name__=='__main__':
    main()
