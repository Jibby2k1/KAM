"""Independent generated MultiRC-shaped fixture. Reads no native inputs or checkpoints."""
from argparse import ArgumentParser
from dataclasses import replace
from fractions import Fraction
from json import loads
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from e424_features import Corpus, Scope
from e424_io import Stop, digest, encode
from grade_e441 import Rated, aggregate, vectors, verify_arrays, verify_twins
from lexical_e441 import lexical_scores
from model_e441 import SCHEDULE, arms, fit_models, hybrid, matched_null, position_bins, score
from rank_stage_e441 import reopen_selection, save_rank, save_selection, validate_selection


SHORT = replace(SCHEDULE, rank=4, dimension=12, batch=4, rates=(.001,.003), ages=(1,3))


def hex_pin(text):
    return digest(text.encode())


def corpus(role, seed, groups):
    gen = np.random.default_rng(seed)
    widths = np.repeat(np.arange(groups)%3+9,2)
    offsets = np.r_[0,np.cumsum(widths)].astype(np.int64)
    queries = gen.normal(size=(len(widths),SHORT.dimension)).astype(np.float32)
    keys = gen.normal(size=(int(widths[::2].sum()),SHORT.dimension)).astype(np.float32)
    for z in (queries,keys):
        z /= np.linalg.norm(z,axis=1,keepdims=True)
    start = np.r_[0,np.cumsum(widths[::2])]
    kref = np.concatenate([np.tile(np.arange(a,b,dtype=np.int32),2) for a,b in zip(start[:-1],start[1:],strict=True)])
    qref = np.arange(len(queries),dtype=np.int32)
    sc = Scope(role,hex_pin('owner'),hex_pin(role),len(queries),groups,candidates=len(kref))
    support = tuple(t for _ in range(groups) for t in [(0,2),(1,2)])
    group_ids = tuple(hex_pin(f'{role}-{i}') for i in range(groups) for _ in range(2))
    pins = {"source_safe_sha256":sc.source,"blind_input_sha256":sc.wire,"owner_label_receipt_sha256":hex_pin(role+'-label')}
    corpus = Corpus(sc,queries,keys,qref,kref,np.zeros(len(kref),dtype=np.uint8),offsets,group_ids,support,pins)
    return corpus,gen.integers(0,7,len(kref)).astype(np.float64)


def assert_stops(operation):
    try:
        operation()
    except Stop:
        return
    raise AssertionError('unexpectedly completed adversarial fixture')


def reference_ranks(scores, offsets):
    return np.array([[i for a,b in zip(offsets[:-1],offsets[1:],strict=True)
                      for i in sorted(range(b-a),key=lambda i:(-scores[m,a+i],i))]
                     for m in range(len(scores))],dtype=np.int32)


def run():
    f, _ = corpus('fit',418,5)
    d, dlex = corpus('tuning',419,3)
    e, elex = corpus('official-test',420,2)
    assert not set(f.groups)&set(d.groups)
    for s in SHORT.seeds:
        null,audit=matched_null(f,s)
        expect=[sorted(position_bins(n)[list(g)]) for n,g in zip(f.sizes,f.supports,strict=True)]
        found=[sorted(position_bins(n)[list(g)]) for n,g in zip(f.sizes,null,strict=True)]
        assert expect==found and audit['positive_positions']==20
        assert audit['exact_overlap_positions']==sum(len(set(a)&set(b)) for a,b in zip(null,f.supports,strict=True))
    truth, states = result = fit_models(f,d,dlex,'cpu',SHORT)
    assert truth['choices']['true']==truth['choices']['permuted']
    assert 0<truth['hybrid_dense_weight']<1
    assert len(truth['tuning_grid'])==3*5*2*2
    source = {'roles':{p.scope.role:{'blind_sha256':p.scope.wire,'questions':p.scope.questions} for p in (f,d)},
              'support_pins':{p.scope.role:{'support_receipt_sha256':p.pins['owner_label_receipt_sha256']} for p in (f,d)}}
    blind = replace(e,groups=None,supports=None)
    scores,ranks=score(blind,elex,truth,states,'cpu',SHORT)
    assert np.array_equal(ranks,reference_ranks(scores,e.offsets))
    assert verify_arrays(scores,ranks,e.offsets,e.qref,e.kref,SHORT)==0
    assert np.array_equal(scores[2],hybrid(scores[0],elex,e.offsets,truth['hybrid_dense_weight']))
    assert_stops(lambda:score(e,elex,truth,states,'cpu',SHORT))
    with TemporaryDirectory() as tmp:
        home=Path(tmp).resolve()
        stage=hex_pin('stage')
        path=home/'selection'
        wanted=save_selection(path,f.scope.source,stage,result,{'fit':f.pins,'tuning':d.pins},'cpu',0.,SHORT)
        readback, reloaded=reopen_selection(path,wanted,stage,source,f.scope.source,SHORT)
        for k in states:
            for v in states[k]:
                assert np.array_equal(reloaded[k][v].view(np.uint32),states[k][v].view(np.uint32))
        again=score(blind,elex,readback,reloaded,'cpu',SHORT)
        assert np.array_equal(scores.view(np.uint64),again[0].view(np.uint64)) and np.array_equal(ranks,again[1])
        readback['native_development_or_test_opened']=True
        assert_stops(lambda:validate_selection(readback,source,f.scope.source,stage,SHORT))
        readback['native_development_or_test_opened']=False
        readback['matched_training_exposure'][0]['queries_exposed']-=1
        assert_stops(lambda:validate_selection(readback,source,f.scope.source,stage,SHORT))
        rank_out=home/'rank'
        rp=save_rank(rank_out,scores,ranks,blind,stage,wanted,f.scope.source,'cpu',0.,SHORT)
        rr=(rank_out/'rank.safe.json').read_bytes()
        assert digest(rr)==rp and loads(rr)['native_gold_opened'] is False
    candidate=np.zeros_like(scores)
    i = next(i for i,row in enumerate(arms(SHORT)) if row['arm']=='true')
    for row in range(2):
        off = e.offsets[row]
        candidate[i,off+row]=3
        candidate[i,off+2]=2
    ranks=reference_ranks(candidate,e.offsets)
    damage=ranks.copy()
    damage[0,:2]=[1,0]
    assert_stops(lambda:verify_arrays(candidate,damage,e.offsets,e.qref,e.kref,SHORT))
    assert verify_arrays(candidate,ranks,e.offsets,e.qref,e.kref,SHORT)==0
    entries=[{'document':hex_pin(f'generated-doc{j}'),'component':e.groups[2*j],
              'question_ordinals':[2*j,2*j+1],'candidate_width':int(e.sizes[2*j])} for j in range(2)]
    assert len(verify_twins(entries,e.offsets,e.groups,e.supports))==2
    same_support=(e.supports[0],)*2+e.supports[2:]
    assert_stops(lambda:verify_twins(entries,e.offsets,e.groups,same_support))
    vs,us=vectors(Rated({},candidate,ranks,e.offsets),e.supports)
    assert np.array_equal(us,[3,3])
    assert np.array_equal(vs['strict_exclusive'][i],[1,0])
    assert np.array_equal(vs['joint3'][i],[1,0])
    assert np.array_equal(vs['both_complete3'][0],[1,1])
    assert np.array_equal(vs['exact_any_cross_exclusive_tie'][0],[1,1])
    assert abs(vs['macro_ap'][0,0]-float((Fraction(1,1)+Fraction(2,3)+Fraction(1,2)+Fraction(2,3))/4))<1e-15
    small=aggregate(vs,us,'generated',0,draws=256,schedule=SHORT)
    assert small['paired_comparisons']['true_minus_hybrid']['strict_exclusive']['mean']==.1
    assert small['independent_test_source_admission'] is False
    bm = lexical_scores('amber', ('amber port', 'blue gate'))
    assert np.array_equal(bm, [np.log1p(1.),0.])
    return {'generated_only':True,'five_seed_matched_null_and_exposure':True,
            'hybrid_both_coordinates_active_and_train_tuning_only':True,
            'checkpoint_exact_bitwise_scores_and_ordinals_after_reopen':True,
            'blind_rank_rejects_owner_label_objects':True,'selection_rejects_held_role_or_short_exposure':True,
            'raw_query_blind_invariance_and_stable_original_ordinals':True,
            'strict_tie_exclusion_ap_and_joint_match_fraction_reference':True,
            'bm25_matches_hand_reference':True,'all_passed':True}


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    wire=encode(run())
    if a.output is not None:
        with a.output.open('xb') as f:
            f.write(wire)
    else:
        print(wire.decode().strip())


if __name__=='__main__':
    main()
