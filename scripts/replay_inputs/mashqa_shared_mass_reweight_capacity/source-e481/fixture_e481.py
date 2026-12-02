"""Independent generated checks for selective decoding, exact cap replay and gate outputs."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import capacity_e481 as e


def blocked(fn):
    try:
        fn()
    except (ValueError,KeyError,IndexError):
        return
    raise AssertionError('invalid E481 fixture case was admitted')


def selective(arc):
    contents={'prefix':{'secret':{'answers':['NEVER-DECODE-OUTSIDE-DATA']}},'data':[
        {'truth':'NEVER-DECODE-TRAIN-ENTRY-ZERO','embedded':['{','\\]"']},
        {'truth':'GENERATED-AUTHORIZED-ONE','nested':{'items':['[literal]', 7]}},
        {'truth':'NEVER-DECODE-TRAIN-ASSESSMENT','nested':{'x':'⛵'}},
        {'truth':'GENERATED-AUTHORIZED-THREE','nested':[1,2]}],
        'suffix':[[3],{'guard':'NEVER-DECODE-METADATA'}]}
    raw=json.dumps(contents,ensure_ascii=False)
    vals=[]
    class Guard:
        @staticmethod
        def raw_decode(s,i):
            x,j=arc.DECODE.raw_decode(s,i)
            vals.append(type(x).__name__)
            if isinstance(x,dict):
                assert x['truth'].startswith('GENERATED-AUTHORIZED-')
            return x,j
    wrapper=SimpleNamespace(WS=arc.WS, DECODE=Guard, skip_undecoded=arc.skip_undecoded)
    out=e.selected_entries(raw,{1,3},4,wrapper)
    assert out=={1:contents['data'][1],3:contents['data'][3]}
    assert vals==['str','str','dict','dict','str']
    blocked(lambda:e.selected_entries(raw,{1,3},5,wrapper))
    blocked(lambda:e.selected_entries(raw+' trailing',{1,3},4,wrapper))
    blocked(lambda:e.selected_entries(raw,{4},4,wrapper))
    return len(out)


def generated_pool(m):
    old=m.original
    import count_mashqa_e443 as source
    docs,groups,originals=[],[],{}
    for i in range(1000):
        inventory=tuple(f'Generated candidate slot {j} for source {i}. ' for j in range(8))
        offsets=tuple((sum(map(len,inventory[:j])), len(text)) for j,text in enumerate(inventory))
        qs=[]
        wording=tuple(f'Generated distinct question {k} under inventory {i}?' for k in range(5))
        gold=((0,1,4),(1,2,3,4),(4,),(0,1,4),(1,2,3,4))
        for k,(word,g) in enumerate(zip(wording,gold,strict=True)):
            qs.append(source.Question(('str',f'generated-source-{i}-{k}'),source.normalized_article(word),
                                      frozenset(g),'mapped_answer','literal_join'))
        document=source.Document('train',i,None,''.join(inventory),offsets,inventory,tuple(qs))
        docs.append(document)
        originals['train',i]=wording
        if m.train.gate.fit_role(m.train.gate.component_key(docs,[i]))=='tuning':
            groups.append([i])
        if len(groups)==4:
            break
    assert len(groups)==4
    return docs,groups,originals


def role_gate(m):
    io=m.contract.io
    def pin(field):
        return e.digest(field.encode())
    rows=sorted([{'component':pin('fit-a'),'role':'fit','members':[pin('fit-member')]},
                 {'component':pin('tune-a'),'role':'tuning','members':[pin('tune-member')]},
                 {'component':pin('assessment-a'),'role':'unused-strict','members':[pin('hidden-member')]}],
                key=lambda x:x['component'])
    prior={'fit':({pin('fit-a')},),'tuning':({pin('tune-a')},)}
    sealed=b''.join(io.encode(x) for x in rows)
    with patch.object(m.contract,'ROLE_COUNTS',{'fit':1,'tuning':1,'unused-strict':1}), \
         patch.object(m.contract,'PURE_DOCUMENTS',3),patch.object(e,'ORIGINAL_GROUPS',1), \
         patch.object(m.custody,'e461_receipt'):
        exact,sel=e.membership(m,{},sealed,prior)
        assert exact==rows and sel=={pin('tune-a')}
        bad={**prior,'tuning':({pin('assessment-a')},)}
        blocked(lambda:e.membership(m,{},sealed,bad))
        swapped=[({**r,'members':[pin('fit-member')]} if r['role']=='tuning' else r) for r in rows]
        blocked(lambda:e.membership(m,{},b''.join(io.encode(x) for x in swapped),prior))


def run(m,tokenizer):
    open_count=selective(m.original.source.old.arc)
    role_gate(m)
    docs,groups,originals=generated_pool(m)
    nonce=b'generated-e481-role-fixture-1234'
    assert len(nonce)==32
    cutoff=8
    old=m.original
    by_ordinal,_=old.select(docs,groups,originals,None,budget={'tuning':(cutoff,cutoff,1)},held_counts={})
    files,shape,pins=old.products({'tuning':by_ordinal['tuning']},nonce)
    q=m.old476.io.lines(files['support-roles/tuning/role-labels.private.jsonl'],cutoff)
    assert shape['tuning']['components']==len(groups)
    used={'tuning':({row['component'] for row in q},files['support-roles/tuning/owner-labels.safe.json'],
                     files['support-roles/tuning/role-labels.private.jsonl'])}
    scopes,n=e.capped_and_full(m,docs,groups,originals,nonce,shape['tuning'],pins['tuning'],used,
                                cap=cutoff,upper=20)
    blocked(lambda:e.capped_and_full(m,docs,groups,originals,nonce,{**shape['tuning'],'questions':cutoff+1},pins['tuning'],used,
                                   cap=cutoff,upper=20))
    got=e.assess(m,tokenizer,scopes,nonce)
    known,expanded=[len(arr) for arr,_ in got]
    assert known<expanded==4 and n==20
    with patch.object(e,'CAP',cutoff),patch.object(e,'ORIGINAL_GROUPS',4),patch.object(e,'UPPER',20):
        baseline={'source_counts':{'tuning':got[0][1]}}
        with patch.object(e,'FLOOR',4):
            clean=e.reduction(got,baseline,'f'*64,len(groups),n)
            assert clean['source_admitted_for_separate_fit_bridge'] and clean['fit_admitted_by_this_command'] is False
        with patch.object(e,'FLOOR',5):
            none=e.reduction(got,baseline,'f'*64,len(groups),n)
            assert none['status']=='insufficient-within-original-tuning-capacity' and not none['source_admitted_for_separate_fit_bridge']
        f={**got[0][1],'source_normalized_commitment_sha256':'8'*64}
        blocked(lambda:e.reduction(got,{'source_counts':{'tuning':f}},'f'*64,len(groups),n))
    return {'study':e.STUDY,'protocol_sha256':e.PROTOCOL,'generated_only':True,'passed':True,
            'exact_real_e5_tokenizer_sha256':m.original.engine.E5_TOKENIZER,'authorized_entries_decoded':open_count,
            'unauthorized_generated_entry_decodes':0,'original_tune_groups_verified':4,
            'generated_cap_tune_endpoints':cutoff,'generated_full_tune_endpoints':n,
            'generated_cap_informative':known,'generated_full_informative':expanded,
            'assessment_role_substitution_rejected':True,'reused_membership_rejected':True,
            'changed_original_support_or_normalized_digest_rejected':True,
            'count_only_positive_and_negative_checked':True,'native_archive_or_scores_opened':False}


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for arg in ('parents','e476-stage','e466-stage','tokenizer'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    m=e.modules(a)
    print(m.old476.io.encode(run(m,m.original.engine.tokenizer(a.tokenizer))).decode().strip())
