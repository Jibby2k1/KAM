"""End-to-end generated receipts, scorer, and owner grade. No data or model opens."""
from argparse import ArgumentParser
import ast
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from math import fsum, log1p
import re
import stat
import tempfile
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import common_e580 as c
import score_e580 as score
import grade_e581 as grade


def reject(action, why):
    try:
        action()
    except ValueError as failure:
        assert str(failure)==why
    else:
        raise AssertionError(why)


def write(path, payload):
    path.write_bytes(payload)
    path.chmod(0o600)
    return c.digest(payload)


def role_setup(root,role,tokenizer,token_source):
    pairs,strong,source=c.SCOPES[role]
    loc=root/role
    loc.mkdir(mode=0o700)
    blind_dir,features = loc/'blind',loc/'features'
    blind_dir.mkdir(mode=0o700)
    features.mkdir(mode=0o700)
    requests,owner=[],[]
    sizes={}
    synth_nonce='generated-only-release'
    for i in range(pairs):
        width=12 if i%19==0 else (8 if i<strong else 4)
        sizes[width]=sizes.get(width,0)+1
        bank=[f'generated {i} example document includes unit {j} option alpha delta' for j in range(width)]
        bank[-1]=''
        members=[]
        for j in range(2):
            locid=i+j*pairs
            hid=locid.to_bytes(32,'big').hex()
            gold=[0,2] if j==0 else [1,3]
            if i>=strong:
                gold=[j]
            if width==12:
                gold=([0,2,4,6,8,10] if j==0 else [1,3,5,7,9,11]) if i<strong else [j]
            req={'request':hid,'query':f'generated context {i} side {j}\n\nWhat unit is {j}?','bank':bank}
            requests.append(req)
            members.append({'request':hid,'ordinal':locid,'support_ordinals':gold})
        owner.append({'pair':i.to_bytes(32,'big').hex(),'members':members,'strong':i<strong,
                      'nonadjacent':i<min(300,strong),'different_section':i<min(135,strong),
                      'keyed_original_tagged_bank':c.digest(c.wire(['generated-bank',i])),
                      'candidate_bank_width':width})
    requests.sort(key=lambda r:r['request'])
    role_wire={'study':c.SOURCE_STUDY,'role':token_source.ROLE,'requests':requests}
    tok,ids,lex,meta=token_source.build_payload(tokenizer,role_wire,len(requests))
    paths={k:write(blind_dir/name,c.archive(**raw)) for k,raw,name in (
        ('tokens_sha256',tok,'tokens.private.npz'),('request_index_sha256',ids,'request-index.private.npz'),
        ('lexical_terms_sha256',lex,'lexical-terms.private.npz'))}
    wire={'study':c.SOURCE_STUDY,'role':role,'source_safe_sha256':source,'gold_or_model_scores_opened':False,
          'native_raw_files_or_gold_key_opened_by_blind_process':False,'long_input_policy_sha256':c.LONG,
          'tokenizer_sha256':c.TOKENIZER,'encoder_revision':c.E5,**paths,**meta}
    blind_pin=write(blind_dir/'token-receipt.safe.json',c.wire(wire))
    rgen=np.random.default_rng(580031)
    arrays={}
    for k in ('query','passage'):
        n=meta['unique_'+k+'_tokens']
        x=rgen.normal(size=(n,384))
        arrays[k]=(x/np.linalg.norm(x,axis=1,keepdims=True)).astype(np.float32)
    fpin=write(features/'features.private.npz',c.archive(**arrays))
    encoder={'study':'kam-finqa-frozen-e5-encoded-e419-v2','role':role,'source_receipt_sha256':blind_pin,
             'input_token_sha256':paths['tokens_sha256'],'encoder_revision':c.E5,'dtype':'FP32','dimension':384,
             'native_ranked_or_any_labels_opened':False,'features_sha256':fpin,'application_wall_s':.12,
             'cuda_device':None,'max_vram_bytes':None,'torch_version':'generated-mock-no-torch',
             'canary':{'same_shape_repeat_exact':True,'duplicate_exact':True,'padding_max_abs':2e-6,'different_input_delta':.2},
             **{k:{'logical_sequences':len(v),'real_tokens':len(v)*5,'padded_token_slots':len(v)*16,'physical_chunks':len(v)}
                for k,v in arrays.items()}}
    epin=write(features/'encoding.safe.json',c.wire(encoder))
    gold={'study':c.GOLD,'role':role,'release_id':synth_nonce,'source_safe_sha256':source,
          'token_receipt_sha256':blind_pin,'tokens_sha256':paths['tokens_sha256'],
          'request_index_sha256':paths['request_index_sha256'],'pairs':owner}
    g=loc/'gold.private.json'
    gp=write(g,c.wire(gold))
    census={'strict_pairs':pairs,'strong_pairs':strong,'requests':2*pairs,'candidate_occurrences':int(tok['candidate_indptr'][-1]),
            'full_bank_width_pairs':{str(w):n for w,n in sizes.items()},'full_bank_width_below_five_pairs':sizes[4],
            'full_bank_width_below_five_endpoints':2*sizes[4]}
    materializer=c.E572 if role==c.HELD else 'e'*64
    source_info={**score.FIXED_GOLD,'study':c.SOURCE_STUDY,'role':role,'stage_sha256':materializer,'source_safe_sha256':source,
                 'status':'owner_materialization_complete','e570_exact_selection_rejoined':True,
                 'raw_request_text_written_to_disk_by_stage':False,'numeric_arrays_are_owner_restricted_content':True,
                 'blind_receipt_sha256':blind_pin,'owner_gold_key_sha256':gp,'census':census,
                 'release_id':synth_nonce,**paths}
    if role==c.DEV:
        source_info.update({'e566_exact_selection_rejoined':True,'e570_combined_graph_safe_sha256':c.E570,
                            'selected_dev_shared_component_pairs':0,'selected_cross_role_components':0})
    safe=loc/'handoff.safe.json'
    sp=write(safe,c.wire(source_info))
    share={'handoff':str(safe),'handoff_sha256':sp,'materializer_stage_sha256':materializer}
    sr={**share,'blind':str(blind_dir),'encoding':str(features),'encoding_sha256':epin}
    gr={**share,'gold':str(g)}
    return sr,gr,requests


@contextmanager
def generated_fit(core):
    old=score.stock_source
    rng=np.random.default_rng(580113)
    matrices={'zero':np.zeros((384,384),np.float64)}
    matrices.update({arm:rng.normal(0,.001,(384,384)) for arm in c.MODEL[1:]})
    def read(stage,root,pin,parent,*,want_projectors):
        assert stage==c.E495 and pin==c.FIT and parent is core and want_projectors is False and root=='generated-only-stand-in'
        return {'matrix_sha256':c.MATRICES},matrices,None
    score.stock_source=lambda f:(core,SimpleNamespace(read_fit=read))
    try:
        yield
    finally:
        score.stock_source=old


def exact_and_paired():
    x=np.asarray([2.**55,2.**55])
    y=np.asarray([0.,1.])
    assert (x-y)[0]==(x-y)[1]
    out=grade.row_exact(x,y,({0},{1}))
    assert out['direction'] and not out['direction_bottleneck_tie'] and not out['raw_strict']
    tied=grade.row_exact(x,x,({0},{1}))
    assert tied['direction_bottleneck_tie'] and tied['raw_bottleneck_tie']
    vals=np.asarray([4.,3.,2.,1.])
    assert np.array_equal(score.stable(np.array([[1.,7.,7.,1.]]),np.array([0,4],np.int64)),[[1,2,0,3]])
    assert grade.endpoints(vals,np.arange(4),{0,1,2,3})['complete_at_5']
    assert not grade.endpoints(vals,np.arange(4),{0,1,2,3})['complete_at_3']
    arm_stats={}
    fields=('direction','endpoint_complete_at_5','raw_strict_and_both_complete_at_5')
    for name,values in [('directional',[1.,1.,0.,1.]),('ordinary',[0.,1.,1.,.5]),('swapped',[0.,0.,0.,.5])]:
        arm_stats[name]=[dict.fromkeys(fields,x) for x in values]
    observed=grade.paired(arm_stats)
    rng=np.random.Generator(np.random.PCG64(grade.SEED))
    draw=rng.integers(4,size=(grade.DRAWS,4),dtype=np.int32)
    for j,(comparator,field) in enumerate((('ordinary',fields[0]),('swapped',fields[0]),('ordinary',fields[1]),('ordinary',fields[2]))):
        d=np.asarray([a[field]-b[field] for a,b in zip(arm_stats['directional'],arm_stats[comparator],strict=True)])
        f=Fraction(float(d.mean()))
        assert observed[j]['exact_estimate']==[f.numerator,f.denominator]
        assert np.array_equal(observed[j]['interval_95'],np.quantile(d[draw].mean(1),[.025,.975]))
    return True


def check_reference(e451, blind, refs, joined, grid, chosen):
    def exact(file,pin,names,env):
        raw=c.read(e451/file,pin,c.MIB)
        tree=ast.parse(raw)
        selected=[fn for fn in tree.body if isinstance(fn,ast.FunctionDef) and fn.name in names]
        assert {fn.name for fn in selected}==names
        exec(compile(ast.Module(body=selected,type_ignores=[]),'<pinned E441 reference>','exec'),env)
        return env
    def stable_sorted(scores,ptr):
        return np.asarray([i for lo,hi in zip(ptr[:-1],ptr[1:],strict=True)
                           for i in sorted(range(hi-lo),key=lambda i:-scores[lo+i])],np.int32)
    original=exact('lexical_e441.py','5ce5933ee15d2775c984d291bfcf25cbc4b2fb3bc9074cd74c60b727c62c8a87',
                   {'lexical_scores'},{'Counter':Counter,'WORD':re.compile(r'[\w]+'),'fsum':fsum,'log1p':log1p})
    values=blind['scores']
    exp=np.array([a for row in refs for a in original['lexical_scores'](row['query'],row['bank'])],np.float64)
    assert np.array_equal(exp.view(np.uint64),values[1].view(np.uint64))
    old=exact('model_e441.py','5fd1b389e6bde9e0cdc83834824a3d49cae19ec5a2e21f77f08d03a6e68891ee',
              {'hybrid','row_metrics','select_hybrid','minmax'}, {'need':c.require,'WEIGHTS':c.WEIGHTS,'np':np,
                                                                  'fsum':fsum,'stable_ranks':stable_sorted})
    supports={i:sorted(z) for idx,banks,_,_ in joined for i,z in zip(idx,banks,strict=True)}
    oracle=SimpleNamespace(offsets=blind['candidate_indptr'],supports=[supports[i] for i in range(len(supports))])
    assert old['select_hybrid'](*values,oracle)==(grid,chosen)


def run(token_stage,tokenizer_path,e495,e451):
    token_file=token_stage/'blind_tokens_e572.py'
    lock=c.read(token_stage/'E572_STAGE.sha256',c.E572,16384).decode('ascii').splitlines()
    pin,=tuple(x.split('  ',1)[0] for x in lock if x.endswith('  blind_tokens_e572.py'))
    c.read(token_file,pin,c.MIB)
    spec=spec_from_file_location('exact_blind_source',token_file)
    token_source=module_from_spec(spec)
    spec.loader.exec_module(token_source)
    tokenizer=token_source.tokenizer(tokenizer_path)
    core,_=score.stock_source(e495)
    scope={'stage_sha256':'a'*64,'protocol_sha256':c.digest((c.ROOT/'PROSPECTIVE_E580_E581.md').read_bytes()),
           'e574_prospect_sha256':c.E574}
    with tempfile.TemporaryDirectory() as tmp,threadpool_limits(limits=2):
        tmp=Path(tmp).resolve()
        d_rank,d_grade,generated_queries=role_setup(tmp,c.DEV,tokenizer,token_source)
        dr=tmp/'dev-rank'
        d_grade.update({'rank':str(dr),'rank_sha256':score.run(d_rank,scope,c.DEV,dr)})
        cal=tmp/'calibration'
        cp=grade.run(d_grade,scope,c.DEV,cal)
        calp=cal/'calibration.safe.json'
        sealed=score.calibration_record(calp,cp,scope)
        assert sealed in c.WEIGHTS
        devsource,_,devblind=grade.rank_auth(d_grade,scope,c.DEV)
        devjoined=grade.owner_pairs(c.record(d_grade['gold'],devsource['owner_gold_key_sha256']),devsource,devblind)
        check_reference(e451,devblind,generated_queries,devjoined,c.record(calp,cp)['grid'],sealed)
        h_rank,h_grade,_=role_setup(tmp,c.HELD,tokenizer,token_source)
        share={'calibration':str(calp),'calibration_sha256':cp}
        h_rank.update({**share,'fit':'generated-only-stand-in','e495_stage':'generated-source-override'})
        hr=tmp/'held-rank'
        bad_rank={**h_rank,'calibration_sha256':'b'*64,'encoding':'prohibited-path-for-gate-test'}
        reject(lambda:score.run(bad_rank,scope,c.HELD,hr),'exact_sha256_input')
        assert not hr.exists()
        with generated_fit(core):
            hp=score.run(h_rank,scope,c.HELD,hr)
        h_grade.update({**share,'rank':str(hr),'rank_sha256':hp})
        out=tmp/'held-grade'
        holds=c.record(hr/'rank.safe.json',hp)
        target=hr/score.PRIVATE_RANK
        original=target.read_bytes()
        write(target,original+b'generated tamper')
        no_key={**h_grade,'gold':str(tmp/'nonexistent-gold')}
        reject(lambda:grade.run(no_key,scope,c.HELD,out),'exact_sha256_input')
        write(target,original)
        assert not out.exists()
        final=grade.run(h_grade,scope,c.HELD,out)
        summary=c.record(out/'aggregate.safe.json',final)
        vals=summary['aggregate']
        assert summary['pairs']==401 and vals['endpoints']==802 and summary['strong_pairs']==374
        assert vals['strata']['strong_nonadjacent']['pairs']==300 and vals['strata']['strong_different_section']['pairs']==135
        assert vals['strata']['full_bank_below_five']['pairs']>0 and vals['strata']['either_support_above_five']['pairs']>0
        assert holds['short_bank_endpoints']==2*vals['strata']['full_bank_below_five']['pairs']
        assert not summary['owner_rows_emitted'] and {p.name for p in out.iterdir()}=={'aggregate.safe.json'}
        assert all(stat.S_IMODE(p.stat().st_mode)==0o600 for p in (out/'aggregate.safe.json',hr/score.PRIVATE_RANK))
    return {'generated_only':True,'passed':True,'mock_dev_pairs':49,'mock_held_pairs':401,'mock_held_endpoints':802,
            'old_width_score_bits_verified_short_bank_min5_and_rank_ties':True,'stored_dyadic_direction_and_independent_paired_bootstrap':exact_and_paired(),
            'tampered_blind_rank_stops_before_gold_path':True,'bad_calibration_stops_before_held_encoding_path':True,
            'actual_e495_code_fixed_matrix_interface_with_generated_weights':True,'held_grade_aggregate_only':True,
            'pinned_E441_BM25_and_entire_calibration_grid_exact':True}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ('e572-stage','tokenizer','e495-stage','e451-source'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    print(c.wire(run(args.e572_stage,args.tokenizer,args.e495_stage,args.e451_source)).decode('ascii'),end='')


if __name__=='__main__':
    main()
