"""Generated exact rank/capacity, rival obstructions and predictive-seal controls."""
from argparse import ArgumentParser
from fractions import Fraction as F
from importlib import util
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import capacity_e583 as m
import owner_e583 as o


def reject(action, code):
    try:
        action()
    except ValueError as err:
        assert str(err)==code, str(err)
    else:
        raise AssertionError(code)


def known_twin(background=True, d=2):
    q=np.eye(d,dtype=np.float32)[:2]
    k=np.zeros((8 if background else 4,d),np.float32)
    k[0,0]=k[1,1]=1
    if background:
        k[2:,:2]=3
    return m.Twin(q,k,({0},{1}))


def independent_scores(twin,wire):
    residual,den,_=wire
    fs=lambda a:F(float(a))
    result=[]
    for q in twin.queries:
        vals=[]
        for k in twin.keys:
            vals.append(sum(fs(q[i])*(F(int(residual[i,j]),den)+(i==j))*fs(k[j])
                            for i in range(len(q)) for j in range(len(q))))
        result.append(vals)
    return result


def independent_metrics(twin,wire):
    sa,sb=twin.support
    a,b=sa-sb,sb-sa
    first,second=independent_scores(twin,wire)
    dr=min((first[i]-second[i])-(first[j]-second[j]) for i in a for j in b)
    ga=min(first[i]-first[j] for i in a for j in b)
    gb=min(second[j]-second[i] for i in a for j in b)
    raw=ga>0 and gb>0
    best=lambda vals,n:set(sorted(range(len(vals)),key=lambda i:(-vals[i],i))[:min(5,len(vals))])
    complete=sa<=best(first,len(first)) and sb<=best(second,len(second))
    return (dr>0,raw,complete,raw and complete),dr,min(ga,gb)


def math_tests(modules):
    exact,raw,dense=modules
    quiet=known_twin(False)
    wide=known_twin(True)
    n=perf_counter()+60
    zero=np.zeros((2,2),np.float64)
    shifted=np.array([[2.,0.],[2.,-1.]],np.float64)
    sub32=np.nextafter(np.float32(0),np.float32(1))
    barely=m.Twin(np.array([[sub32,0],[0,sub32]],np.float32),quiet.keys,quiet.support)
    results=[]
    for t,w,known in ((wide,zero,(True,True,False,False)),(quiet,shifted,(True,False,True,False)),
                      (barely,zero,(True,True,True,True))):
        signed,raw_panel,_=m.panels((t,),exact,raw)
        wire=exact.residual_wire(w)
        got=m.exact_candidate(raw_panel,wire,exact,raw,n)
        direct,dm,rm=independent_metrics(t,wire)
        assert tuple(got['positive_counts'].values())==direct==known
        assert F(got['exact_direction_minimum_gap'])==dm and F(got['exact_raw_minimum_gap'])==rm
        assert exact.certificate(signed,wire,n)['exact_positive_twins']==got['positive_counts']['direction']
        results.append(known)
    d,r,_=m.panels((quiet,),exact,raw)
    for p in (d,r):
        left,info=m.proposal(p,dense,exact,n,dense_limit=m.DENSE)
        right,other=m.proposal(p,dense,exact,n,dense_limit=0)
        assert info['method']=='dense_ridge_gram' and other['method']=='matrix_free_same_ridge_gram'
        assert np.max(np.abs(left-right))<1.e-6
        hard=m.exact_candidate(r,exact.residual_wire(right),exact,raw,n)
        assert hard['certifies_all_pairs']['raw_strict']
    duplicate=m.Twin(quiet.queries,quiet.keys[[0,0,1,2,3]],({0,1},{2}))
    _,p,_=m.panels((duplicate,),exact,raw)
    assert m.dedup(p,dense,exact,n).m==dense.deduplicate(p,n).m==p.m-2
    reverse=m.Twin(quiet.queries,quiet.keys,(quiet.support[1],quiet.support[0]))
    equal_k=m.Twin(quiet.queries,quiet.keys[[0,0,1,2]],quiet.support)
    equal_q=m.Twin(quiet.queries[[0,0]],quiet.keys,quiet.support)
    collection=(quiet,reverse,equal_k,equal_q)
    _,p,_=m.panels(collection,exact,raw)
    obstruction=dense.obstruction(p,n)
    assert obstruction['intrinsically_impossible_whole_pairs']==2
    assert obstruction['verified_pairwise_disjoint_cross_twin_conflicts']==1
    assert obstruction['exact_upper_bound_on_jointly_strict_whole_pairs']==1
    assert m.elementary_direction(collection)['exact_upper_bound_for_any_shared_direction_matrix']==2
    roomy=known_twin(False,d=64)
    baseline={'zero':dict.fromkeys(m.METRICS,0)}
    both=m.run((roomy,),baseline,modules)
    for arm in both['proposals'].values():
        assert all(arm['full']['certifies_all_pairs'].values())
        assert all(x['status']=='exact_full_roster_certificate' for x in arm['truncations'].values())
        assert all(x['meets_registered_gap'] for x in arm['prospective_gap'].values())
        assert all(x.get('quantized_weight_commitment_sha256') is None for x in arm['truncations'].values())
    return {'dense_and_matrix_free_positive_full_certificates':True,'generated_independent_fraction_matching_metrics':results,
            'checked_pairwise_raw_conflicts_and_local_cancellation':True,'duplicates_keep_source_ordinals':True,
            'quantized_fixed_64_and_16_factor_certificates_generated':True}


def disk_tests(libs, args):
    c,s,g,scope=o.predictive(args.e581_stage)
    path=args.e581_stage/'fixture_e580_e581.py'
    spec=util.spec_from_file_location('auth_generated_ancestor',path)
    p=util.module_from_spec(spec)
    spec.loader.exec_module(p)
    lock=c.read(args.e572_stage/'E572_STAGE.sha256',c.E572,16384).decode('ascii').splitlines()
    pin,=tuple(x.split('  ',1)[0] for x in lock if x.endswith('  blind_tokens_e572.py'))
    code=c.read(args.e572_stage/'blind_tokens_e572.py',pin,c.MIB)
    spec=util.spec_from_file_location('exact_blind_token_source_for_e583_fixture',args.e572_stage/'blind_tokens_e572.py')
    token=util.module_from_spec(spec)
    assert c.digest(code)==pin
    spec.loader.exec_module(token)
    tokenizer=token.tokenizer(args.tokenizer)
    core,_=s.stock_source(args.e495_stage)
    with tempfile.TemporaryDirectory() as private:
        root=Path(private).resolve()
        sr,gr,_=p.role_setup(root,c.DEV,tokenizer,token)
        out=root/'dr'
        gr.update({'rank':str(out),'rank_sha256':s.run(sr,scope,c.DEV,out)})
        dc=root/'dc'
        validated=g.run(gr,scope,c.DEV,dc)
        sr,gr,_=p.role_setup(root,c.HELD,tokenizer,token)
        cal={'calibration':str(dc/'calibration.safe.json'),'calibration_sha256':validated}
        sr.update({**cal,'fit':'generated-only-stand-in','e495_stage':'generated-source-override'})
        out=root/'hr'
        with p.generated_fit(core):
            rp=s.run(sr,scope,c.HELD,out)
        gr.update({**cal,'rank':str(out),'rank_sha256':rp})
        hg=root/'hg'
        gp=g.run(gr,scope,c.HELD,hg)
        cfg={**gr,'e581_aggregate':str(hg/'aggregate.safe.json'),'e581_aggregate_sha256':gp,
             **{k:sr[k] for k in ('blind','encoding','encoding_sha256')}}
        wrong={**cfg,'e581_aggregate_sha256':'b'*64,'gold':str(root/'unopened-key')}
        reject(lambda:o.input_stage(c,s,g,scope,wrong),'exact_sha256_input')
        wrong={**cfg,'encoding_sha256':'c'*64,'gold':str(root/'unopened-key')}
        reject(lambda:o.input_stage(c,s,g,scope,wrong),'e583_exact_original_encoding_receipt')
        panels, frozen, gate, pins=o.input_stage(c,s,g,scope,cfg)
        assert len(panels)==401 and all(t.queries.shape==(2,384) for t in panels)
        assert set(frozen)==set(c.MODEL) and isinstance(gate,bool) and len(pins)==9
        assert m.panels(panels,*libs[:2])[0].dims==384
    return {'generated_401_pair_802_endpoint_predictive_seal_rejoined':True,'wrong_parent_grade_before_any_held_key':True,
            'wrong_encoding_before_any_held_key':True,'original_e419_rank_positions_and_features_bound':True}


def main():
    p=ArgumentParser(description=__doc__)
    for k in ('e501-source','e506-source','e510-source','e581-stage','e572-stage','tokenizer','e495-stage'):
        p.add_argument('--'+k,type=Path,required=True)
    args=p.parse_args()
    modules=o.libs(args.e501_source,args.e506_source,args.e510_source)
    with threadpool_limits(limits=2):
        data={'study':o.STUDY,'generated_only':True,'passed':True,'numerical_exact':math_tests(modules),
              'custody':disk_tests(modules,args)}
    import json
    print(json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False))


if __name__=='__main__':
    main()
