"""Generated E450 wire, shared fitting, blind rankings and owner-strata fixture."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import custody_e451 as c
import grade_e451 as grade
import lexical_e451 as lexical
import rank_e451 as rank


def private(home,name,data):
    p=home/name
    return c.io.write_new(p,data),p


def documents(home,role,g):
    folder=home/role
    folder.mkdir(mode=0o700)
    for name in ('tokens','features','labels','twins'):
        (folder/name).mkdir(mode=0o700)
    groups=[c.digest(c.io.encode((role,'group',i))) for i in range(g)]
    raw=[]
    labels=[]
    joins=[]
    strata=[]
    width=10
    for i,gid in enumerate(groups):
        doc=c.digest(c.io.encode((role,'document',i)))
        candidates=[f'Generated sentence {i} with {k} words.' for k in range(width)]
        questions=[f'Which generated # {i}{word}?' for word in ('amber','violet')]
        gold=([0,2],[1,2]) if not i%2 else ([0,2,4,6],[1,3,5,6])
        raw.append({'document':doc,'sentences':candidates,'questions':questions})
        labels.extend([{'ordinal':2*i+j,'component':gid,'support_ordinals':k} for j,k in enumerate(gold)])
        joins.append({'document':doc,'component':gid,'question_ordinals':[2*i,2*i+1],'candidate_width':width})
        strata.append({'component':gid,'question_ordinals':[2*i,2*i+1],'union_cardinality':len(set(gold[0])|set(gold[1])),
                       'individual_support_cardinalities':list(map(len,gold))})
    blind,reader=private(folder,'reader.private.json',c.io.encode({'study':c.BLIND_STUDY,'role':role,'documents':raw}))
    support,_=private(folder/'labels','role-labels.private.jsonl',b''.join(map(c.io.encode,labels)))
    support_pin,_=private(folder/'labels','owner-labels.safe.json',c.io.encode({'study':c.LABEL_STUDY,'role':role,
                           'blind_input_sha256':blind,'labels_sha256':support,'questions':2*g,'components':g}))
    shape={'documents':g,'questions':2*g,'components':g,'candidate_instances':2*g*width,
           'twins':g if role in c.HELD else 0,'blind_sha256':blind}
    shape.update({f'endpoint_support_fits_at_{k}':sum(len(r['support_ordinals'])<=k for r in labels) for k in (3,5)})
    pins={'support_receipt_sha256':support_pin}
    if role in c.HELD:
        tw,_=private(folder/'twins','role-twins.private.json',c.io.encode({'study':c.LABEL_STUDY,'role':role,
                       'blind_sha256':blind,'labels_sha256':support,'twins':joins}))
        st,_=private(folder/'twins','role-strata.private.json',c.io.encode({'study':c.LABEL_STUDY,'role':role,
                       'held_twin_key_sha256':tw,'strata':strata}))
        pins.update(held_twin_key_sha256=tw,held_twin_strata_sha256=st)
        shape['union_at_most_5']=sum(d['union_cardinality']<=5 for d in strata)
        shape['union_above_5']=g-shape['union_at_most_5']
    return folder,reader,shape,pins


def token_files(folder,role,count,total,shape,handoffsha):
    n,width=shape['questions'],total//shape['questions']
    k=count*width
    def wire(size,base):
        return np.column_stack([np.full(size,101,np.int32),np.full(size,1006,np.int32),
                                np.arange(base,base+size,dtype=np.int32),np.full(size,102,np.int32)]).ravel()
    numeric={'query_tokens':wire(n,900),'query_sequence_indptr':np.arange(n+1,dtype=np.int64)*4,
             'query_reference':np.arange(n,dtype=np.int32),'candidate_tokens':wire(k,1200),
             'candidate_sequence_indptr':np.arange(k+1,dtype=np.int64)*4,
             'candidate_reference':np.repeat(np.arange(k,dtype=np.int32).reshape(count,width),2,axis=0).ravel(),
             'candidate_indptr':np.arange(n+1,dtype=np.int64)*width,'candidate_kind':np.zeros(total,dtype=np.uint8)}
    payload,_=private(folder/'tokens','tokens.private.npz',c.rank0.numeric_archive(numeric))
    receipt={'study':c.BLIND_STUDY,'protocol_sha256':c.E450_PROTOCOL,'source_safe_sha256':handoffsha,'role':role,
              'source_capacity_sha256':c.E448_CAPACITY,'tokens_sha256':payload,'questions':n,'candidate_instances':total,
              'unique_query_tokens':n,'unique_passage_tokens':k,'query_unique_token_total':4*n,'passage_unique_token_total':4*k,
              'blind_input_sha256':shape['blind_sha256'],'encoder_revision':c.custody0.E5_REVISION,'tokenizer_sha256':c.custody0.E5_TOKENIZER,
              'long_input_policy_sha256':c.custody0.E5_POLICY,'table_rows':0,'long_query_sequences':0,'long_passage_sequences':0,
              'no_truncation':True,'source_archive_opened_by_token_process':False,'gold_or_model_scores_opened':False}
    tr,_=private(folder/'tokens','token-receipt.safe.json',c.io.encode(receipt))
    return tr,payload,n,k


def numeric_files(folder, reader, handoff, hs, role, shape, gen):
    tr,toks,n,k=token_files(folder,role,shape['components'],shape['candidate_instances'],shape,hs)
    q,kx=[gen.normal(size=(v,384)) for v in (n,k)]
    q,kx=[(v/np.linalg.norm(v,axis=1,keepdims=True)).astype(np.float32) for v in (q,kx)]
    f,_=private(folder/'features','features.private.npz',c.rank0.numeric_archive({'query':q,'passage':kx}))
    enc={'study':'kam-finqa-frozen-e5-encoded-e419-v2','role':role,'source_receipt_sha256':tr,'input_token_sha256':toks,
         'encoder_revision':c.custody0.E5_REVISION,'dtype':'FP32','dimension':384,'features_sha256':f,
         'canary':{'same_shape_repeat_exact':True,'duplicate_exact':True},'native_ranked_or_any_labels_opened':False,
         'query':{'logical_sequences':n},'passage':{'logical_sequences':k}}
    es,_=private(folder/'features','encoding.safe.json',c.io.encode(enc))
    bm=lexical.produce(SimpleNamespace(handoff=handoff,handoff_sha256=hs,e450_stage_sha256=c.E450_STAGE,role=role,
                          blind=reader,tokens=folder/'tokens',token_receipt_sha256=tr,output=folder/'lexical'))
    opts={'tokens':folder/'tokens','token_sha256':tr,'features':folder/'features','encoding_sha256':es,
          'lexical':folder/'lexical','lexical_sha256':bm}
    if role in c.TRAIN:
        opts['labels']=folder/'labels'
    return opts


def fail(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError('generated mismatched custody or role accepted')


def run(home):
    sizes={'fit':4,'tuning':3,'official-development':2,'official-test':3}
    entries={role:documents(home,role,g) for role,g in sizes.items()}
    shapes={role:r[2] for role,r in entries.items()}
    pins={role:r[3] for role,r in entries.items()}
    hsha,hand=private(home,'handoff.safe.json',c.io.encode({'study':c.BLIND_STUDY,'protocol_sha256':c.E450_PROTOCOL,
        'stage_sha256':c.E450_STAGE,'source_capacity_sha256':c.E448_CAPACITY,'source_graph_sha256':c.E448_GRAPH,
        'source_sha256':c.E443_ARCHIVE,'roles':shapes,'support_pins':pins,'literal_val_verification_only':True,
        'literal_held_roles_reused_in_fit_or_tuning':False,'canonical_original_article_id_attested':False,
        'paper_split_performance_claim_admitted':False,'native_rows_or_ids_exported':0,'models_scored':0}))
    source=c.handoff(hand,hsha,c.E450_STAGE)
    fail(lambda:c.handoff(hand,hsha,'1'*64))
    rng=np.random.default_rng(451043)
    role_inputs={role:numeric_files(x[0],x[1],hand,hsha,role,x[2],rng) for role,x in entries.items()}
    fit,_=c.read_numeric('fit',role_inputs['fit'],source,hsha)
    tune,lx=c.read_numeric('tuning',role_inputs['tuning'],source,hsha)
    short=replace(rank.SCHEDULE,batch=4,rates=(.003,),ages=(1,3))
    note,states=c.fit0.fit_models(fit,tune,lx,'cpu',short)
    args=SimpleNamespace(output=home/'selection',handoff_sha256=hsha,e450_stage_sha256=c.E450_STAGE,
                         stage_sha256=c.digest(b'generated'),device='cpu')
    args.selection=args.output
    args.selection_sha256=rank.write_selection(args,fit,tune,note,states,0.,short)
    selected,readback=rank.selected(args,source,args.selection,args.selection_sha256,with_weights=True,schedule=short)
    for key,data in states.items():
        assert all(np.array_equal(w.view(np.uint32),readback[key][name].view(np.uint32)) for name,w in data.items())
    for role in ('official-development','official-test'):
        args.role=role
        args.output=home/('rank-'+role)
        folder=entries[role][0]
        args.rank=args.output
        args.tokens=folder/'tokens'
        args.labels=folder/'labels'
        args.twins=folder/'twins'/'role-twins.private.json'
        args.strata=folder/'twins'/'role-strata.private.json'
        blind,lx=c.read_numeric(role,role_inputs[role],source,hsha)
        fail(lambda:c.read_numeric(role,{**role_inputs[role],'labels':args.labels},source,hsha))
        scores,ranks=c.fit0.score(blind,lx,selected,readback,'cpu',short)
        args.rank_sha256=rank.write_rank(args,blind,scores,ranks,0.,short)
        rated=grade.open_rank(args,source,selected,short)
        assert np.array_equal(rated.scores.view(np.uint64),scores.view(np.uint64))
        supports,widths,union,_=grade.open_key(args,source,rated)
        out=grade.summarize(role,rated,supports,widths,union,schedule=short,draws=1024)
        all_=out['role_summaries']['all_endpoints']
        assert all_['feasibility']['endpoints']==2*sizes[role]
        assert all_['feasibility']['endpoint_support_arity_fits']['5']==2*sizes[role]
        assert all_['feasibility']['both_endpoint_arities_fit']['5']==sizes[role]
        assert all_['feasibility']['shared_support_union_fits']['5']==(sizes[role]+1)//2
        assert out['role_summaries']['support_union_above_5']['feasibility']['components']==1
        assert (out['primary_decision'] is None)==(role=='official-development')
        if role=='official-test':
            check={'paired_comparisons':{'true_minus_hybrid':{
                'strict_exclusive':{'mean':.10,'crossed_component_fit_seed_95':[.02,.19],'positive_paired_seeds':4},
                'joint5':{'crossed_component_fit_seed_95':[-.03,.19]},
                'macro_complete5':{'crossed_component_fit_seed_95':[-.03,.19]}}}}
            assert grade.practical(check)['passed']
            check['paired_comparisons']['true_minus_hybrid']['joint5']['crossed_component_fit_seed_95'][0]=-.0301
            assert not grade.practical(check)['passed']
    return {'all_passed':True,'generated_only':True,'actual_train_counts_below_caps_accepted':True,
            'exact_E450_schema_and_inherited_BM25_numeric_roundtrip':True,
            'fresh_seed_fit_exact_reload_and_blind_full_ranks':True,'opposite_literal_role_scope_never_used_for_training':True,
            'strict_strata_both_support_sets_feasible_even_union_above5':True,'registered_joint_and_ordinary_safeguard':True,
            'primary_test_gate_not_evaluated_on_verification_val':True,'held_owner_gold_refused_by_numeric_rank':True}


if __name__=='__main__':
    training={'fit':(6,10,3),'tuning':(4,10,2)}
    with TemporaryDirectory() as d,patch.dict(c.TRAIN,training),patch.dict(c.HELD,{'official-development':2,'official-test':3}):
        print(c.io.encode(run(Path(d).resolve())).decode().strip())
