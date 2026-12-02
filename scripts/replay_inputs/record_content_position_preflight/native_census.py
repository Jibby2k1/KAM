"""Run E238 mechanics on development only after a training-member role graph."""
from argparse import ArgumentParser
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

from native_render import materialize
from source_geometry import annotated_template,article_shingles,benchmark_groups,digest_key,require,source_span,terms
from source_identity import TOKENS,article_identity,scan
from source_transport import file_digest


HERE=Path(__file__).resolve().parent
NATIVE_SHA='be40993957aa752d2a355c76fba5b66bae9455a7522158a3b2e1a0f7e6f21b11'
IDAUDIT_SHA='31805796266973e1cedacaf5ea45df6e517d6c6dc9b40cdf85657e8e07f19c14'
PRIOR_SHA='94f544832cf369bb71bf6e4736e463ff1567d426e5e89684318990de6d045303'


def checked(path,pin):
    x=path.read_bytes()
    require(sha256(x).hexdigest()==pin,'Exact role and source commitment disagreed')
    return json.loads(x)


def write(path,obj):
    b=(json.dumps(obj,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode()
    with path.open('xb') as f:
        f.write(b)
    path.chmod(0o600)
    return sha256(b).hexdigest()


def without_answers(raw,qcount):
    """Produce a graph-only JSON object without decoding any gold value."""
    edits=[]
    stack=[]
    prior=None
    begin=None
    expect=False
    for m in TOKENS.finditer(raw):
        c=raw[m.start()]
        if c==34 and tuple(stack)==(123,91,123) and prior in (123,44) and m.group()==b'"answers"':
            expect=True
        elif expect and c!=58:
            require(c==91,'Documented answer payload is not an array')
            begin=m.start()
            expect=False
        if c in (91,123):
            stack.append(c)
        elif c in (93,125):
            require(stack and stack.pop()==(91 if c==93 else 123),'Wrong source geometry of answer masking')
            if c==93 and begin is not None and tuple(stack)==(123,91,123):
                edits.append((begin,m.end()))
                begin=None
        prior=c
    require(len(edits)==qcount and begin is None and not stack,'Could not scrub each answer array before graph syntax and text decode')
    projected=bytearray(raw)
    for left,right in reversed(edits):
        projected[left:right]=b'[]'
    return json.loads(projected)


def open_member(archive,member):
    z=ZipFile(archive)
    return z,z.open(member)


def historical_query_hash(text):
    return sha256(' '.join(re.findall(r'\w+',text.casefold())).encode()).hexdigest()


def source_graph(archive,member,pool,spec,blocked_question_hashes):
    selected=set(pool)
    location={}
    q_members={}
    qs={}
    art={}
    exact={}
    qexact={}
    evidence_reason=Counter()
    z,d=open_member(archive,member)
    with z,d:
        for i,raw in enumerate(d):
            pid,pub,n=article_identity(raw)
            if pid not in selected:
                continue
            row=without_answers(raw,n)
            require(row['idx']==pid and row['source']==pub and len(row['qas'])==n and all(q['answers']==[] for q in row['qas']),
                    'Graph materialization contained answer payload')
            text=row['passage']['text']
            location[pid]=i
            art[pid]=article_shingles(text,spec['article_word_shingle_width'])
            exact[pid]=digest_key('E238/exact-working-doc',terms(text))
            try:
                names=[source_span(text,e)[2] for e in row['passage']['entities']]
            except (TypeError,ValueError,KeyError):
                evidence_reason['article_candidate_span_error']+=1
                names=[]
            for q in row['qas']:
                pair=(pid,q['idx'])
                require(pair not in q_members,'Duplicate same-passage released query index')
                q_members[pair]=pid
                qs[pair]=annotated_template(q['query'],names)
                qexact[pair]=digest_key('E238/exact-working-query',terms(q['query']))
                if historical_query_hash(q['query']) in blocked_question_hashes:
                    evidence_reason['prior_registered_same_normalized_query']+=1
    require(set(art)==selected and set(location)==selected,'Source graph omitted registered IDs')
    groups=benchmark_groups(art,q_members,qs,spec,article_exact=exact,query_exact=qexact)
    require(sum(len(g) for role in groups.values() for g in role)==len(pool),'Bad source components')
    role_locs={k:{location[pid]:pid for g in v for pid in g} for k,v in groups.items()}
    require(not (set(role_locs['development'])&set(role_locs['held'])),'Cross-role source index collision')
    report={'groups':{k:len(v) for k,v in groups.items()},
            'articles':{k:sum(map(len,v)) for k,v in groups.items()},
            'largest_component':max(len(g) for v in groups.values() for g in v),
            'component_size_histogram':dict(Counter(str(len(g)) for v in groups.values() for g in v)),
            'source_groups_private_commitment':digest_key('E238/private-roles-v1',groups),
            'graph_projected_question_count':len(q_members),'graph_counts':dict(evidence_reason),
            'graph_processed_answer_values':False}
    return groups,role_locs['development'],report


def loaded_public_refs(path):
    data=checked(path,PRIOR_SHA)
    x=data['identity_disjointness_checks']['question_surface_sha256']
    require(x['maximum_cross_group_overlap']==0 and x['distinct_in_public_union']==968,'Wrong prior publicly projected source scope')
    inventory={}
    all_refs=set()
    for n in ('qasper-open-selection.json','qasper-abstention-manifest.json','qasper-sufficiency-manifest.json'):
        target=path.parent/n
        pin=data['input_artifact_sha256'][n]
        old=checked(target,pin)
        cases=old['cohorts'] if n=='qasper-open-selection.json' else old['cases']
        all_refs.update(r['question_surface_sha256'] for set_ in cases.values() for r in set_)
        inventory[n]=pin
    require(len(all_refs)==968,'Wrong exact prior aggregate question hash inventory')
    return all_refs,inventory


def pick_development(archive,member,groups,devlines,tok,lock,blocked):
    pool={}
    z,d=open_member(archive,member)
    with z,d:
        for lineno,wire in enumerate(d):
            if lineno not in devlines:
                continue
            row=json.loads(wire)
            require(row['idx']==devlines[lineno],'Development membership was not the graph-projected role')
            pool[row['idx']]=row
    require(set(pool)==set(devlines.values()),'Wrong private development line projection')
    salt=lock['roster']['within_role_salt']
    counters=Counter()
    article_outcomes=Counter()
    source=Counter()
    reviewed=[]
    for g in sorted(groups,key=lambda value:digest_key(salt,{'group':value})):
        chosen=None
        for pid in sorted(g,key=lambda value:digest_key(salt,{'article':value})):
            row=pool[pid]
            row_hits=[]
            qas=sorted(row['qas'],key=lambda q:digest_key(salt,{'article':pid,'query':q['idx']}))
            for q in qas:
                if historical_query_hash(q['query']) in blocked:
                    stage,item='prior_registered_same_normalized_query',None
                else:
                    stage,item=materialize(row,q,tok,lock['render'])
                counters[stage]+=1
                row_hits.append(stage=='admitted')
                if chosen is None and item is not None:
                    chosen={'internal_component_sha256':digest_key('E238/private-component-review',g),
                            'private_publisher_article':pid,'private_publisher_query':q['idx'],'publisher':row['source'],**item}
            article_outcomes['articles_with_at_least_one_mechanical_candidate']+=int(any(row_hits))
        if chosen is not None:
            source[chosen['publisher'].casefold()]+=1
            reviewed.append(chosen)
    return reviewed,{'reasons_per_query':dict(counters),'all_development_queries':sum(counters.values()),**article_outcomes,
                     'independent_provisional_development_components':len(reviewed),
                     'provisional_development_components_by_release_source':dict(source)}


def main(a):
    import time
    from tokenizers import Tokenizer

    start=time.monotonic()
    lock=checked(HERE/'SOURCE_LOCK.json',a.source_lock_sha256)
    identity=checked(a.identity_receipt,IDAUDIT_SHA)
    require(identity['training_member_sha256']==NATIVE_SHA and identity['source_archive_sha256']==lock['archive']['sha256'],
            'Identity scope is not the prior exact training pass')
    require(file_digest(a.tokenizer)==lock['render']['tokenizer_sha256'] and
            file_digest(a.tokenizer.with_name('tokenizer_config.json'))==lock['render']['tokenizer_config_sha256'],
            'Wrong frozen tokenizer')
    pool,again=scan(a.archive,lock)
    require(again==identity,'Independently replayed identity receipt changed')
    block,history=loaded_public_refs(a.prior_reference)
    member=lock['archive']['allowed_native_member']
    groups,devlines,graph=source_graph(a.archive,member,pool,lock['roster'],block)
    require(graph['groups']['development']>=lock['roster']['admitted_floor']['development'],
            'Pre-body role capacity insufficient')
    tok=Tokenizer.from_file(str(a.tokenizer))
    qualified,census=pick_development(a.archive,member,groups['development'],devlines,tok,lock,block)
    goal=lock['roster']
    private_cap=min(len(qualified),goal['review_cap']['development'])
    possible=private_cap>=goal['admitted_floor']['development']
    a.out.mkdir(mode=0o700)
    private_pin=None
    if possible:
        rows=qualified[:private_cap]
        private_pin=write(a.out/'development-review-material-private.json',{'scope':'development-only custodian role and evidence data',
            'rows':rows,'held_rows_present':False})
    plan=write(a.out/'whole-candidate-roles-private.json',{'groups':groups,'role_records_only':True,'native_source_text_or_answer_values':False})
    receipt={'status':'development-geometry-floor-possible-review-required' if possible else 'mechanical-development-floor-stop',
             'source_lock_sha256':a.source_lock_sha256,'exact_archive_sha256':lock['archive']['sha256'],
             'train_identity_receipt_sha256':IDAUDIT_SHA,'complete_training_member_sha256':NATIVE_SHA,
             'algorithm_source_sha256':{n:file_digest(HERE/n) for n in ('CENSUS_ALGORITHM.md','native_census.py','native_render.py','source_identity.py','source_geometry.py')},
             'prior_exact_normalized_projected_question_keys':len(block),'historical_public_reference_hashes':history,
             'matched_recorded_exposure_scope':'public QASPER question fingerprints only plus no named ReCoRD/CNN-DM corpus use in tracked KAM catalog',
             'base_or_unverified_historical_exposure_unknown':True,'no_missing_global_history_claimed':True,
             'role_graph':graph,'mechanical_development':census,'minimum_review_certified_independent_dev':goal['admitted_floor']['development'],
             'materialized_dev_mechanical_cases_for_review':private_cap if possible else 0,'review_material_private_sha256':private_pin,
             'private_group_plan_sha256':plan,'human_or_model_outcomes_inspected':False,
             'held_story_geometry_or_semantics_opened':False,'held_labels_decoded':False,'official_validation_or_test_opened':False,
             'interpretation':'development geometry capacity applies to the deterministic filler construction, before blinded semantic review',
             'one_cpu_thread_elapsed_s':round(time.monotonic()-start,3)}
    print(write(a.out/'mechanical-dev-safe.json',receipt))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for n in ('archive','identity-receipt','tokenizer','prior-reference','out'):
        p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--source-lock-sha256',required=True)
    main(p.parse_args())
