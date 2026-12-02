"""Count eligible shared-evidence twins inside the exact old E450 tuning groups."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace


ROOT=Path(__file__).resolve().parent
STUDY='kam-mashqa-e481-fixed-tuning-component-capacity-v1'
PROTOCOL='1709f3fa274e342297f64f25821073663d17b15d61724bc08438f488903053e3'
E476_STAGE='754ab83a52eeccae72d0c3a2b58d5c5140d158f43c324ea367b5ff6c7127b996'
E476_STOP='e40e3449b5b62204301f5710dd309c62c19f9a0ce47d861da718d22e7c92445e'
E466_STAGE='8bb7a5b60a2e0c9046b9441da5afd3257913de719ef300e5c8f0261b394515e2'
E466_COMMON='ae9effea5907d054c415337c2fb48819a3ca5078930c98b65def284b7b1dbe9a'
SOURCES={'PROSPECTIVE_E481.md','capacity_e481.py','fixture_e481.py','README.md','GENERATED_E481.safe.json'}
ORIGINAL_GROUPS=383
CAP,UPPER=1000,3007
FLOOR=64


def need(x,cause):
    if not x:
        raise ValueError('e481 '+cause)


def digest(raw):
    return sha256(raw).hexdigest()


def source_manifest(root,filename,pin,roster=None):
    p=root/filename
    need(root==root.resolve() and p==p.resolve() and p.is_file(),'absolute canonical source root')
    raw=p.read_bytes()
    need(digest(raw)==pin,'exact source manifest pin')
    out={}
    for line in raw.decode('ascii').splitlines():
        h,name=line.split('  ',1)
        f=root/name
        need(name not in out and f.is_relative_to(root) and f==f.resolve() and f.is_file() and digest(f.read_bytes())==h,
             'exact source bytes')
        out[name]=h
    need(roster is None or set(out)==set(roster),'exact source files')
    return out


def load(root,name,pinned):
    f=root/(name+'.py')
    need(f==f.resolve() and f.is_file() and digest(f.read_bytes())==pinned,'fixed parent import bytes')
    sys.path.insert(0,str(root))
    try:
        m=import_module(name)
        need(Path(m.__file__).resolve()==f,'fixed parent module import')
        return m
    finally:
        sys.path.remove(str(root))


def modules(a):
    s476=source_manifest(a.e476_stage,'E476_STAGE.sha256',E476_STAGE)
    source=load(a.e476_stage,'stage_e476',s476['stage_e476.py'])
    old,parents=source.modules()
    source.check_stage(E476_STAGE,parents)
    s466=source_manifest(a.e466_stage,'E466_STAGE.sha256',E466_STAGE)
    need(s466['common_e466.py']==E466_COMMON,'pinned data custody parent')
    c=load(a.e466_stage,'common_e466',E466_COMMON)
    c.stage(E466_STAGE)
    custody=load(a.e466_stage,'materialize_e466',s466['materialize_e466.py'])
    train=c.replay_parent(a.parents)
    return SimpleNamespace(contract=c,custody=custody,original=train.gate.old,train=train,old476=old,stage476=source)


def selected_entries(source,entry_ids,native_count,parser):
    """Only call the decoder on independently authorized entry objects."""
    need(type(source) is str and entry_ids and all(type(i) is int and 0<=i<native_count for i in entry_ids),
         'bounded exact authorized train entry ordinals')
    def space(i):
        return parser.WS.match(source,i).end()

    def delimiter(i,sign):
        j=space(i)
        need(j<len(source) and source[j]==sign,'frozen aggregate train JSON envelope')
        return space(j+1)

    i=delimiter(0,'{')
    seen,entries=set(),None
    while i<len(source) and source[i]!='}':
        key,end=parser.DECODE.raw_decode(source,i)
        need(type(key) is str and key not in seen,'unique aggregate train envelope fields')
        seen.add(key)
        i=delimiter(end,':')
        if key!='data':
            i=space(parser.skip_undecoded(source,i))
        else:
            i=delimiter(i,'[')
            entries={}
            pos=0
            while i<len(source) and source[i]!=']':
                need(source[i]=='{' and pos<native_count,'exact train array entry bounds')
                end=parser.skip_undecoded(source,i)
                if pos in entry_ids:
                    row,decoded=parser.DECODE.raw_decode(source,i)
                    need(decoded==end and type(row) is dict,'exact selected entry decoding span')
                    entries[pos]=row
                pos+=1
                i=space(end)
                if i<len(source) and source[i]!=']':
                    i=delimiter(i,',')
                    need(i<len(source) and source[i]== '{','exact nonempty entry after comma')
            need(pos==native_count and set(entries)==set(entry_ids),'exact selected entry coverage')
            i=delimiter(i,']')
        if i<len(source) and source[i]!='}':
            i=delimiter(i,',')
            need(i<len(source) and source[i]=='"','exact train envelope key after comma')
    need(delimiter(i,'}')==len(source) and entries is not None,'complete exact train source envelope')
    return entries


def membership(m,receipt,raw,used):
    c=m.contract
    m.custody.e461_receipt(receipt)
    rows=m.custody.ordered_jsonl(raw)
    roles=Counter()
    entries=set()
    expected=set()
    fit=set()
    for row in rows:
        h=row['component']
        role=row['role']
        ids=row['members']
        need(set(row)=={'component','role','members'} and role in c.ROLE_COUNTS
             and type(ids) is list and len(ids)>0 and ids==sorted(set(ids)) and all(c.io.pin(x) for x in ids)
             and entries.isdisjoint(ids),'exact E461 literal train-membership roster')
        entries.update(ids)
        roles[role]+=1
        if role=='tuning':
            expected.add(h)
        if role=='fit':
            fit.add(h)
    need(roles==c.ROLE_COUNTS and len(entries)==c.PURE_DOCUMENTS and expected==used['tuning'][0]
         and fit==used['fit'][0] and len(expected)==ORIGINAL_GROUPS and fit.isdisjoint(expected),
         'same original role components without fit or unused components')
    return rows,expected


def decode_tune(m,archive,graph,capacity,rows,allowed,nonce):
    old=m.original
    with old.source.old.arc.authenticated_zip(archive) as z:
        headers=old.source.old.bound_roles(z)
        local={'train':headers['train']}
        docs,titles,urls,counts=old.source.projections(z,local)
        need(counts=={'train':graph['source_roles']['train']} and all(d.role=='train' for d in docs)
             and len({d.entry for d in docs})==len(docs),'exact original label-free train source projection')
        groups,_=old.source.make_groups(docs,titles,urls)
        joined=m.custody.join_membership(m.train,docs,groups,rows,nonce)
        need(graph['graph']['component_role_counts']['train']==len(rows)
             and capacity['capacity_passed'] is True,'exact original pure-train graph and capacity receipt')
        tuning=[joined[h] for h in sorted(allowed)]
        need(all(m.train.gate.fit_role(m.train.gate.component_key(docs,part))=='tuning' for part in tuning),
             'same fixed E450 tuning hash assignment')
        entries={docs[i].entry for group in tuning for i in group}
        raw=old.source.old.role_bytes(z,local['train'])
        chosen=selected_entries(raw.decode('utf-8'),entries,len(docs),old.source.old.arc)
    originals={}
    for i in sorted(j for group in tuning for j in group):
        d=docs[i]
        item=chosen[d.entry]
        result=m.train.gate.parse_role('train',{'data':[item]}, {})
        need(len(result)==1,'single exact tuning source document inventory')
        fresh=replace(result[0],entry=d.entry)
        need(m.train.projection_matches(d,fresh),'exact label-free to authorized annotation alignment')
        docs[i]=fresh
        originals['train',d.entry]=[q['question'] for q in item['paragraphs'][0]['qas']]
    return docs,tuning,originals,len(entries)


def capped_and_full(m,docs,tuning,originals,nonce,original_shape,original_pins,authorized,cap=CAP,upper=UPPER):
    old=m.original
    need(all(docs[j].role=='train' for group in tuning for j in group),'literal train tuning source only')
    pool=old.TRAIN_BUDGET['tuning']
    # Original min-row floor remains active on production. The fixture uses a small literal geometry.
    small=(min(pool[1],cap),min(pool[2],len(tuning)))
    roles=lambda limit:old.select(docs,tuning,originals,None,budget={'tuning':(limit,*small)},held_counts={})
    selected,census=roles(cap)
    expanded,other=roles(upper)
    local_pool=census['tuning']
    need(census==other and cap<=local_pool<=upper,'exact within-original-component endpoint bounds')
    renders=[]
    for roster in (selected,expanded):
        files,shapes,pins=old.products({'tuning':roster['tuning']},nonce)
        renders.append((files,shapes['tuning'],pins['tuning']))
    names=('support-roles/tuning/owner-labels.safe.json','support-roles/tuning/role-labels.private.jsonl')
    bases,shape,pins=renders[0]
    need(shape==original_shape and pins==original_pins and tuple(bases[name] for name in names)==authorized['tuning'][1:],
         'replay original capped E450 tuning blind text and support commitments')
    need(renders[1][1]['questions']==local_pool and renders[1][1]['components']==len(authorized['tuning'][0]),
         'complete expanded endpoints in only old components')
    return renders,local_pool


def assess(m,tokenizer,renders,nonce):
    io=m.old476.io
    old476=m.old476
    path='blind-roles/tuning/reader.private.json'
    labels='support-roles/tuning/role-labels.private.jsonl'
    result=[]
    for blobs,shape,_ in renders:
        wrapper=io.stable_json(blobs[path])
        arrays,info=m.original.token_arrays(tokenizer,wrapper,'tuning',shape)
        ptr=arrays['candidate_indptr']
        qref=arrays['query_reference']
        kref=arrays['candidate_reference']
        ledger,_=old476.e472.fingerprint_inventory_rows(wrapper,ptr,qref,kref,nonce,'tuning')
        docs,norm=m.stage476.physical_normalized(old476,wrapper,ptr,ledger,nonce)
        keys=io.lines(blobs[labels],len(qref))
        need(all(row['ordinal']==i and len(row['support_ordinals'])>0 for i,row in enumerate(keys))
             and info['no_truncation'] is True and info['gold_or_model_scores_opened'] is False,
             'exact label-free source token and separately held support coordinates')
        groups=tuple(v['component'] for v in keys)
        supports=tuple(tuple(v['support_ordinals']) for v in keys)
        cohort=SimpleNamespace(scope=SimpleNamespace(role='tuning',questions=len(qref)),qref=qref,kref=kref,offsets=ptr,
                               groups=groups,supports=supports)
        chosen,note=old476.w.proposed(cohort,docs,norm)
        result.append((chosen,{**note,'source_label_data_sha256':digest(blobs[labels]),
                               'exact_document_role_sha256':digest(io.encode(docs)),
                               'source_normalized_commitment_sha256':digest(norm.tobytes())}))
    return result


def stopcheck(m,old):
    expected=m.stage476.base(m.old476,E476_STAGE,'provision')
    need(all(old[k]==v for k,v in expected.items()) and old['decision']=='insufficient_informative_training_twins'
         and old['source_admitted'] is False and old['fit_numeric_weights_sha256'] is None
         and old['no_native_held_opened'] is True and old['source_floor_components']=={'fit':200,'tuning':64}
         and (old['source_counts']['fit']['eligible_components'],old['source_counts']['tuning']['eligible_components'])==(235,50)
         and (old['source_counts']['fit']['ordinary_endpoints'],old['source_counts']['fit']['original_components'])==(5600,2533),
         'exact retained E476 negative and original fit counts')


def reduction(counts,old,stage,private_source_parsed,local_pool):
    (old_cohort,rec),(new_cohort,expanded)=counts
    need(rec==old['source_counts']['tuning'] and rec['ordinary_endpoints']==CAP
         and rec['original_components']==expanded['original_components']==ORIGINAL_GROUPS,
         'exact old 50 informative cap, normalized commitment and disjoint tuning cut')
    smaller={x.component for x in old_cohort}
    larger={x.component for x in new_cohort}
    need(smaller<=larger and expanded['ordinary_endpoints']==local_pool>=CAP,'old admissible components remain admissible')
    pass_=len(larger)>=FLOOR
    return {'study':STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':stage,'retained_e476_stop_sha256':E476_STOP,
            'status':'source-admitted' if pass_ else 'insufficient-within-original-tuning-capacity',
            'source_admitted_for_separate_fit_bridge':pass_,'fit_admitted_by_this_command':False,
            'model_or_score_opens':0,'only_literal_train_member_decompressed':True,
            'released_source_records':0,'official_dev_test_decompressed':0,'assessment_source_annotations_decoded':0,
            'original_capped_tune_components':ORIGINAL_GROUPS,'original_capped_tune_rows':CAP,'original_tune_informative':len(smaller),
            'expanded_tune_components':ORIGINAL_GROUPS,'expanded_tune_rows':local_pool,'expanded_tune_informative':len(larger),
            'additional_informative_components':len(larger-smaller),'added_tune_rows':local_pool-CAP,
            'expanded_tune_source_documents_with_annotations_decoded':private_source_parsed,
            'full_precap_pool_upper_bound':UPPER,'informative_component_floor':FLOOR,'fixed_original_fit_rows':5600,
            'fixed_original_fit_components':2533,'retained_original_fit_informative':235,'fixed_assessment_components':772,
            'row_specific_artifacts_emitted':False,'held_model_or_criteria_changed':False}


def produce(a,m):
    c=m.contract
    io=c.io
    old_path=a.e476_stop
    old=io.strict_json(io.read(old_path,E476_STOP,128*1024,private=True))
    stopcheck(m,old)
    handoff,nonce,used=m.train.gate.get_used(a.e450_handoff,a.owner_nonce)
    need(handoff['train_capped_endpoint_pool']['tuning']==UPPER and
         handoff['roles']['tuning']['components']==ORIGINAL_GROUPS and handoff['roles']['tuning']['questions']==CAP
         and handoff['roles']['fit']['questions']==5600 and handoff['roles']['fit']['components']==2533,
         'fixed original E450 source sizes')
    seed=io.strict_json(io.read(a.e461_receipt,c.E461_PROJECTION,128*1024,private=True))
    raw=io.read(a.e461_membership,seed['pure_train_member_ledger_sha256'],2*1024**2,private=True)
    members,allowed=membership(m,seed,raw,used)
    graph=io.strict_json(io.read(a.e448_graph,c.GRAPH,128*1024))
    capacity=io.strict_json(io.read(a.e448_capacity,c.CAPACITY,128*1024))
    docs,tune,originals,count=decode_tune(m,a.archive,graph,capacity,members,allowed,nonce)
    slices,size=capped_and_full(m,docs,tune,originals,nonce,handoff['roles']['tuning'],handoff['support_pins']['tuning'],used)
    token=m.original.engine.tokenizer(a.tokenizer)
    cases=assess(m,token,slices,nonce)
    note=reduction(cases,old,a.stage_sha256,count,size)
    note.update({'e450_handoff_sha256':c.E450_HANDOFF,'e461_projection_sha256':c.E461_PROJECTION,
                 'archive_sha256':c.ARCHIVE,'e448_graph_sha256':c.GRAPH,'e448_capacity_sha256':c.CAPACITY,
                 'tokenizer_sha256':m.original.engine.E5_TOKENIZER,'e474_protocol_sha256':m.old476.w.PROTOCOL})
    m.old476.io.fresh_owner(a.output)
    return m.old476.io.write_new(a.output/'capacity.safe.json',m.old476.io.encode(note))


def main():
    p=ArgumentParser(description=__doc__)
    for key in ('parents','e476-stage','e476-stop','e466-stage','archive','e450-handoff','owner-nonce','e461-receipt',
                'e461-membership','e448-graph','e448-capacity','tokenizer','output'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--stage-sha256',required=True)
    try:
        a=p.parse_args()
        need(all(v.is_absolute() and v.parent==v.parent.resolve() for v in vars(a).values() if isinstance(v,Path)),
             'all input paths absolute and canonical')
        manifests=source_manifest(ROOT,'E481_STAGE.sha256',a.stage_sha256,SOURCES)
        need(manifests['PROSPECTIVE_E481.md']==PROTOCOL,'original prospective bytes')
        m=modules(a)
        print(produce(a,m))
    except (OSError,ValueError,TypeError,IndexError,KeyError,ImportError,RuntimeError) as exc:
        msg=str(exc)
        raise SystemExit(msg if msg.startswith('e481 ') else 'e481 original source or private role validation stopped') from None


if __name__=='__main__':
    main()
