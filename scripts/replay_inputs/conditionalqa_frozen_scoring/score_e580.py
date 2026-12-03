"""Blind score single ConditionalQA queries after exact provenance admission."""
from argparse import ArgumentParser
from collections import Counter
from importlib import import_module
from math import fsum, log1p
from pathlib import Path
import inspect
import sys
from time import perf_counter
import zipfile

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import common_e580 as c


PRIVATE_RANK = 'ranking.private.npz'
RANK_FIELDS = {'scores','ranked_ordinals','candidate_indptr','candidate_reference','request_ids'}
TOKEN_FIELDS = {'query_sequence_indptr','query_tokens','query_reference','candidate_sequence_indptr','candidate_tokens',
                'candidate_reference','candidate_kind','candidate_indptr'}
LEXICAL_FIELDS = {'query_word_indptr','query_words','candidate_word_sequence_indptr','candidate_words',
                  'candidate_word_reference','candidate_indptr'}
MODELS = {'calibration': c.DEV, 'held': c.HELD}
COMMON = {'handoff','handoff_sha256','materializer_stage_sha256','blind','encoding','encoding_sha256'}
HELD_EXTRAS = {'calibration','calibration_sha256','e495_stage','fit'}
FIXED_GOLD = {'owner_grading_key_write_after_blind_token_seal': True, 'hpg_or_external_transfer_authorized': False,
              'publisher_official_test_question_member_opened': False,'new_model_fit_or_scoring_authorized': False}


def source_header(path, pin, stage, role):
    src = c.record(path,pin,private=True)
    pairs,strong,source = c.SCOPES[role]
    c.check(src,{'study':c.SOURCE_STUDY,'role':role,'stage_sha256':stage,'source_safe_sha256':source,
                 'status':'owner_materialization_complete','raw_request_text_written_to_disk_by_stage':False,
                 'numeric_arrays_are_owner_restricted_content':True,**FIXED_GOLD},'exact_materializer_source')
    c.require(c.is_pin(stage) and (role != c.HELD or stage == c.E572),'exact_role_materializer_stage')
    c.check(src,{'e570_exact_selection_rejoined':True},'exact_e570_component_roster_replayed')
    if role == c.DEV:
        c.check(src,{'e566_exact_selection_rejoined':True,'e570_combined_graph_safe_sha256':c.E570,
                     'selected_dev_shared_component_pairs':0,'selected_cross_role_components':0},
                'exact_combined_source_development_lineage')
    path_fields = ('blind_receipt_sha256','owner_gold_key_sha256','tokens_sha256','request_index_sha256','lexical_terms_sha256')
    c.require(all(c.is_pin(src[k]) for k in path_fields) and bool(src['release_id']),'exact_private_role_object_commitments')
    frame = src['census']
    c.check(frame,{'strict_pairs':pairs,'strong_pairs':strong,'requests':2*pairs},'exact_source_pair_roster')
    width_record = frame['full_bank_width_pairs']
    c.require(type(width_record) is dict and all(k.isascii() and k.isdigit() and str(int(k))==k for k in width_record),
              'exact_canonical_candidate_width_keys')
    widths = {int(k): v for k,v in width_record.items()}
    c.require(bool(widths) and all(1 <= w <= c.MAX_WIDTH and type(m) is int and m > 0 for w,m in widths.items()) and
              sum(widths.values())==pairs and 2*sum(w*n for w,n in widths.items())==frame['candidate_occurrences'] and
              frame['candidate_occurrences'] <= c.MAX_ROWS,'registered_widths_and_total_work_cap')
    below = sum(n for w,n in widths.items() if w < 5)
    c.check(frame,{'full_bank_width_below_five_pairs':below,'full_bank_width_below_five_endpoints':2*below},'exact_short_bank_source_count')
    return src,widths


def vector_offsets(ptr, n, size, minimum):
    return ptr.dtype==np.int64 and ptr.shape==(n+1,) and ptr[0]==0 and ptr[-1]==size and (np.diff(ptr)>=minimum).all()


def checked_tokens(tokens, receipt):
    rows, total = receipt['questions'],receipt['candidate_instances']
    ptr, qref,kref,kind = (tokens[k] for k in ('candidate_indptr','query_reference','candidate_reference','candidate_kind'))
    c.require(vector_offsets(ptr,rows,total,1) and qref.dtype==kref.dtype==np.int32 and qref.shape==(rows,) and
              kref.shape==(total,) and kind.dtype==np.uint8 and kind.shape==(total,) and not kind.any(),
              'exact_blind_token_occurrence_shape_and_all_text_types')
    refs = {}
    for role, label, ref, prefix in (('query','query',qref,(23032,1024)),('candidate','passage',kref,(6019,1024))):
        n=receipt['unique_'+label+'_tokens']
        vec,ind=tokens[role+'_tokens'],tokens[role+'_sequence_indptr']
        c.require(vec.dtype==np.int32 and vec.shape==(receipt[label+'_unique_token_total'],) and
                  vector_offsets(ind,n,len(vec),4) and np.max(np.diff(ind))<=8192 and
                  (vec>0).all() and (vec<30522).all() and (ref>=0).all() and (ref<n).all() and
                  (vec[ind[:-1]]==101).all() and (vec[ind[1:]-1]==102).all() and
                  (vec[ind[:-1]+1]==prefix[0]).all() and (vec[ind[:-1]+2]==prefix[1]).all(),
                  'exact_pinned_e5_token_sequences_and_reference_ranges')
        c.require(int((np.diff(ind)>512).sum())==receipt['long_'+label+'_sequences'],'exact_overlength_census')
        refs[label]=n
    return ptr,qref,kref,refs


def check_ids(ids, rows):
    values = [bytes(r) for r in ids]
    c.require(ids.dtype==np.uint8 and ids.shape==(rows,32) and values==sorted(set(values)),'opaque_unique_sorted_request_ids')


def encoding_header(directory,pin,role,src,n):
    doc=c.record(directory/'encoding.safe.json',pin)
    c.check(doc,{'study':'kam-finqa-frozen-e5-encoded-e419-v2','role':role,'source_receipt_sha256':src['blind_receipt_sha256'],
                 'input_token_sha256':src['tokens_sha256'],'encoder_revision':c.E5,'dtype':'FP32','dimension':384,
                 'native_ranked_or_any_labels_opened':False},'exact_e419_role_receipt')
    c.require(doc['cuda_device'] is None and doc['max_vram_bytes'] is None and isinstance(doc['torch_version'],str)
              and bool(doc['torch_version']) and 0 < doc['application_wall_s'] and c.is_pin(doc['features_sha256']),
              'owner_local_e419_cpu_only')
    canary=doc['canary']
    c.check(canary,{'same_shape_repeat_exact':True,'duplicate_exact':True},'exact_e419_canary')
    c.require(0<=canary['padding_max_abs']<=3e-5 and canary['different_input_delta']>1e-5 and
              all(doc[a]['logical_sequences']==n[a] and doc[a]['physical_chunks']>=n[a] and
                  doc[a]['padded_token_slots']>=doc[a]['real_tokens']>0 for a in n),'e419_exact_geometry_and_padding_canary')
    return doc


def numeric_bm25(terms, ptr, vocab):
    qr,pq,ki,pk,refs=(terms[k] for k in ('query_word_indptr','query_words','candidate_word_sequence_indptr',
                                        'candidate_words','candidate_word_reference'))
    c.require(np.array_equal(terms['candidate_indptr'],ptr) and terms['candidate_indptr'].dtype==np.int64 and
              pq.ndim==pk.ndim==1 and pq.dtype==pk.dtype==refs.dtype==np.int32 and
              vector_offsets(qr,len(ptr)-1,len(pq),0) and vector_offsets(ki,len(ki)-1,len(pk),0) and
              refs.shape==(ptr[-1],) and (refs>=0).all() and (refs<len(ki)-1).all() and
              all((v>=0).all() and (v<vocab).all() for v in (pq,pk)), 'exact_numeric_bm25_lexical_geometry')
    bags=[Counter(pk[lo:hi]) for lo,hi in zip(ki[:-1],ki[1:],strict=True)]
    sizes=[sum(d.values()) for d in bags]
    out=np.empty(ptr[-1],np.float64)
    for i,(lo,hi) in enumerate(zip(ptr[:-1],ptr[1:],strict=True)):
        words=sorted(set(pq[qr[i]:qr[i+1]]))
        sub=refs[lo:hi]
        n=hi-lo
        avg=max(1.,fsum(sizes[r] for r in sub)/n)
        freq=Counter(t for t in words for r in sub if bags[r][t])
        w={t:log1p((n-freq[t]+.5)/(freq[t]+.5)) for t in words}
        for j,r in enumerate(sub,lo):
            den=.3+.9*sizes[r]/avg
            out[j]=fsum(w[t]*2.2*bags[r][t]/(bags[r][t]+den) for t in words)
    c.require(np.isfinite(out).all() and (out>=0).all(),'finite_original_bm25')
    return out


def blind_panel(config,role):
    src,widths=source_header(config['handoff'],config['handoff_sha256'],config['materializer_stage_sha256'],role)
    directory=Path(config['blind'])
    tok=c.record(directory/'token-receipt.safe.json',src['blind_receipt_sha256'],private=True)
    c.check(tok,{'study':c.SOURCE_STUDY,'role':role,'source_safe_sha256':src['source_safe_sha256'],
                 'questions':src['census']['requests'],'candidate_instances':src['census']['candidate_occurrences'],
                 'tokenizer_sha256':c.TOKENIZER,'long_input_policy_sha256':c.LONG,'encoder_revision':c.E5,
                 'gold_or_model_scores_opened':False,'no_truncation':True,'table_rows':0,
                 'native_raw_files_or_gold_key_opened_by_blind_process':False,
                 'all_lexical_and_e5_occurrence_offsets_match':True,'lexical_word_dictionary_emitted':False,
                 **{k:src[k] for k in ('tokens_sha256','request_index_sha256','lexical_terms_sha256')}},'exact_blind_role_receipt')
    tokens=c.npz(c.read(directory/'tokens.private.npz',src['tokens_sha256'],c.CAP,private=True),TOKEN_FIELDS)
    ptr,qref,kref,ns=checked_tokens(tokens,tok)
    counts=Counter(map(int,np.diff(ptr)))
    c.require(counts=={w:2*n for w,n in widths.items()},'exact_held_bank_width_distribution')
    ids=c.npz(c.read(directory/'request-index.private.npz',src['request_index_sha256'],c.MIB,private=True),{'request_ids'})['request_ids']
    check_ids(ids,len(qref))
    ep=Path(config['encoding'])
    erec=encoding_header(ep,config['encoding_sha256'],role,src,ns)
    feature=c.npz(c.read(ep/'features.private.npz',erec['features_sha256'],c.CAP,private=True),{'query','passage'})
    for kind,a in feature.items():
        c.require(a.dtype==np.float32 and a.shape==(ns[kind],384) and np.isfinite(a).all() and
                  np.max(np.abs(np.linalg.norm(a,axis=1)-1.))<2e-6,'exact_frozen_normalized_e5_features')
    terms=c.npz(c.read(directory/'lexical-terms.private.npz',src['lexical_terms_sha256'],c.CAP,private=True),LEXICAL_FIELDS)
    c.require(len(terms['candidate_word_sequence_indptr'])==tok['lexical_passage_sequence_count']+1,
              'exact_lexical_sequence_denominator')
    lex=numeric_bm25(terms,ptr,tok['lexical_term_count'])
    pins={key:src[key] for key in ('source_safe_sha256','blind_receipt_sha256','tokens_sha256','request_index_sha256','lexical_terms_sha256')}
    pins.update({'features_sha256':erec['features_sha256'],'encoding_receipt_sha256':config['encoding_sha256'],
                 'handoff_sha256':config['handoff_sha256'],'materializer_stage_sha256':config['materializer_stage_sha256']})
    return feature['query'][qref],feature['passage'][kref],ptr,kref,ids,lex,pins,src['release_id']


def stock_source(directory):
    folder=Path(directory)
    raw=c.read(folder/'E495_STAGE.sha256',c.E495,16384)
    for line in raw.decode('ascii').splitlines():
        pin,file=line.split('  ',1)
        c.require(not Path(file).is_absolute() and '..' not in Path(file).parts,'exact_e495_source_member')
        c.read(folder/file,pin,c.MIB)
    sys.path.insert(0,str(folder))
    try:
        custody=import_module('custody_e495')
        owner=import_module('owner_e495')
        c.require(all(Path(x.__file__).resolve()==folder/(x.__name__+'.py') for x in (custody,owner)),
                  'exact_e495_module_location')
        custody.verify_stage(c.E495)
        core=custody.core()
    finally:
        sys.path.remove(str(folder))
    return core,owner


def narrow_and_verify(legacy, query, keys, ptr, matrices):
    src=inspect.getsource(legacy)
    before='np.all(np.diff(indptr) >= 5)'
    after='np.all(np.diff(indptr) >= 1)'
    changed=src.replace(before,after)
    c.require(src.count(before)==1 and src.count(after)==0 and changed.replace(after,before)==src,'one_mechanical_width_change')
    namespace=dict(legacy.__globals__)
    exec(compile(changed,'<E492 exact positive width overlay>','exec',dont_inherit=True),namespace)
    score=namespace['blind_scores']
    value=score(query,keys,ptr,matrices)
    again=score(query,keys,ptr,matrices)
    sizes=np.diff(ptr)
    if np.any(sizes<5):
        padded=np.maximum(sizes,5)
        target=np.r_[0,np.cumsum(padded,dtype=np.int64)]
        pkeys=np.zeros((target[-1],keys.shape[1]),dtype=keys.dtype)
        compatible=np.repeat(sizes>=5,sizes)
        pmap=np.concatenate([np.arange(p,p+w) for p,w in zip(target[:-1],sizes,strict=True)])
        pkeys[pmap]=keys
        check=legacy(query,pkeys,target,matrices)
    else:
        pmap=np.arange(len(keys))
        compatible=np.ones(len(keys),np.bool_)
        check=legacy(query,keys,ptr,matrices)
    for arm in c.MODEL:
        x=value[arm].view(np.uint64)
        c.require(np.array_equal(x,again[arm].view(np.uint64)) and
                  np.array_equal(x[compatible],check[arm].view(np.uint64)[pmap[compatible]]),'e492_repeat_and_compatible_row_score_bits')
    return value


def zero_scores(query, keys, ptr):
    x=np.ascontiguousarray(query,dtype=np.float64)
    k=np.ascontiguousarray(keys,dtype=np.float64)
    z=x+x@np.zeros((x.shape[1],x.shape[1]),np.float64)
    return np.concatenate([20.*(k[lo:hi]@z[i]) for i,(lo,hi) in enumerate(zip(ptr[:-1],ptr[1:],strict=True))])


def stable(scores,ptr):
    return np.concatenate([np.argsort(-scores[:,lo:hi],axis=1,kind='stable').astype(np.int32)
                           for lo,hi in zip(ptr[:-1],ptr[1:],strict=True)],axis=1)


def hybrid(cosine, lexical, ptr, weight):
    c.require(weight in c.WEIGHTS,'registered_e441_hybrid_weight')
    def minmax(x):
        z=x.copy()
        for a,b in zip(ptr[:-1],ptr[1:],strict=True):
            row=z[a:b]
            lo,hi=row.min(),row.max()
            row[:]=(row-lo)/(hi-lo) if lo < hi else 0.
        return z
    return 20.*(weight*minmax(cosine)+(1.-weight)*minmax(lexical))


def calibration_record(path,pin,scope):
    cal=c.record(path,pin,private=True)
    c.check(cal,{'study':c.GRADE,'phase':'calibration','role':c.DEV,'source_safe_sha256':c.E566,
                 'pairs':49,'strong_pairs':45,'endpoints':98,'held_gold_or_scores_opened':False,**scope},'complete_dev_only_calibration')
    c.require(all(c.is_pin(cal[k]) for k in ('rank_sha256','handoff_sha256','dev_materializer_stage_sha256')),
              'exact_calibration_generation_and_rank_commitments')
    grid=cal['grid']
    c.require(isinstance(grid,list) and len(grid)==len(c.WEIGHTS) and
              all(type(x) is dict and set(x)=={'dense_weight','map','complete5','positive_nll'} and
                  x['dense_weight']==w and all(0.<=x[a]<=1. for a in ('map','complete5')) and
                  -1e-12<=x['positive_nll']<1.e6 for x,w in zip(grid,c.WEIGHTS,strict=True)),
              'exact_e441_full_calibration_grid')
    pick=min(grid,key=lambda a:(-a['map'],-a['complete5'],a['positive_nll'],abs(a['dense_weight']-.50),a['dense_weight']))
    c.require(cal['selected_dense_weight']==pick['dense_weight'],'recomputed_frozen_e441_calibration')
    return pick['dense_weight']


def run(config, scope, role, out):
    begin=perf_counter()
    c.require(set(config)==COMMON|(HELD_EXTRAS if role==c.HELD else set()),'exact_gold_free_rank_configuration')
    if role==c.HELD:
        w=calibration_record(config['calibration'],config['calibration_sha256'],scope)
        core,parent=stock_source(config['e495_stage'])
        fit,matrices,_=parent.read_fit(c.E495,config['fit'],c.FIT,core,want_projectors=False)
        c.require(fit['matrix_sha256']==c.MATRICES,'exact_bound_e495_five_matrices')
    with threadpool_limits(limits=2):
        c.require(all(0<x['num_threads']<=2 for x in threadpool_info()),'bounded_two_cpu_rank_threads')
        q,k,ptr,kref,ids,bm25,pins,release_id=blind_panel(config,role)
        if role==c.HELD:
            legacy=core[2]
            c.require(c.digest(Path(legacy.__file__).read_bytes())==c.PIPE,'exact_inherited_E492_single_query_kernel')
            values=narrow_and_verify(legacy.blind_scores,q,k,ptr,matrices)
            values['bm25']=bm25
            values['hybrid_mash_0p95']=hybrid(values['zero'],bm25,ptr,.95)
            values['hybrid_dev']=hybrid(values['zero'],bm25,ptr,w)
        else:
            z=zero_scores(q,k,ptr)
            c.require(np.array_equal(z.view(np.uint64),zero_scores(q,k,ptr).view(np.uint64)),'exact_dev_repeat_bits')
            values={'zero':z,'bm25':bm25}
    c.require(tuple(values)==c.ARMS[role],'frozen_rank_arm_order')
    scores=np.stack(tuple(values.values()))
    ranks=stable(scores,ptr)
    raw=c.archive(scores=scores,ranked_ordinals=ranks,candidate_indptr=ptr,candidate_reference=kref,request_ids=ids)
    c.require(len(raw)<=c.CAP and perf_counter()-begin<900,'bounded_rank_time_and_disk')
    fixed={'fit_sha256':c.FIT,'matrix_sha256':c.MATRICES,'e495_stage_sha256':c.E495,
           'calibration_sha256':config['calibration_sha256'],'hybrid_dense_weight':w} if role==c.HELD else {}
    info={**scope,**fixed,'study':c.RANK,'status':'complete','role':role,'release_id':release_id,'rows':len(q),
          'candidate_occurrences':len(k),'short_bank_endpoints':int((np.diff(ptr)<5).sum()),'arms':list(c.ARMS[role]),
          'no_gold_or_pairs_opened':True,'no_other_query_used_for_scoring':True,'repeat_and_compatible_bits_exact':True,
          'ranking_sha256':c.digest(raw),'source_pins':pins,'rank_cpu_seconds':perf_counter()-begin}
    return c.release(out,'rank.safe.json',info,**{PRIVATE_RANK:raw})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--phase',choices=tuple(MODELS),required=True)
    p.add_argument('--stage-sha256',required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        config=c.record(a.config,None,private=True)
        print(run(config,c.stage(a.stage_sha256),MODELS[a.phase],a.output))
    except (ValueError,KeyError,OSError,TypeError,ImportError,zipfile.BadZipFile,OverflowError):
        raise SystemExit('e580-exact-blind-rank-admission-stop') from None


if __name__=='__main__':
    main()
