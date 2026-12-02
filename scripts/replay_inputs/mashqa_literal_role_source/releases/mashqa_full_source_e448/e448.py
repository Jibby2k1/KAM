"""Frozen private full-role MASH-QA qualification with separate source/label phases."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import sys

HERE=Path(__file__).resolve().parent
E443=HERE.parent/'mashqa_evidence_source_e443'/'exact_transport_v1'
sys.path.insert(0,str(E443))
import archive_census_e443 as arc
from acquire_e443 import PIN, need, json_raw, raw_write
from count_mashqa_e443 import PUBLISHED, graph, normalized_article, parse_role, select_pair

PROTOCOL_SHA='9b593eb88735b65c271364a9d4c0cd468e34cc1595947e2a840dde5512586dcc'
NAMES={role:f'{name}_webmd_squad_v2_full.json' for role,name in
       (('train','train'),('development','val'),('test','test'))}
SIZES={'train':62963121,'development':7587364,'test':7443715}
REG=re.compile(rb'(?<=[{,])\s*"(paragraphs|title|context|sent_starts|question|url|article_id|article_url)"\s*:')
ADMIT=80


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def bound_roles(archive):
    arc.validate_members(archive)
    roles={}
    for info in archive.infolist():
        for role,name in NAMES.items():
            if PurePosixPath(info.filename).name==name:
                need(not info.is_dir() and role not in roles and info.file_size==SIZES[role],
                     'unexpected_full_role_member_identity')
                roles[role]=info
    need(set(roles)==set(NAMES),'unordered_full_role_members_missing')
    return roles


def role_bytes(archive,info):
    with archive.open(info) as stream:
        raw=stream.read(info.file_size+1)
    need(len(raw)==info.file_size,'unexpected_full_role_actual_bytes')
    return raw


def source_projection(raw,role):
    prev=arc.PICKED[2].get('title','__absent__')
    try:
        arc.PICKED[2]['title']=None
        payload,metadata=arc.decode_test_source(raw.decode('utf-8'))
    finally:
        if prev=='__absent__':
            del arc.PICKED[2]['title']
        else:
            arc.PICKED[2]['title']=prev
    documents=arc.test_docs(payload)
    count={key.decode():value for key,value in Counter(m[1] for m in REG.finditer(raw)).items()}
    titles=[normalized_article(item['title']) for item in payload['data']
            if isinstance(item.get('title'),str) and item['title'].strip()]
    rows=sum(len(doc.q) for doc in documents)
    contexts=len(documents)
    entries=len(payload['data'])
    need(count.get('question',0)==rows and count.get('context',0)==contexts
         and count.get('paragraphs',0)==entries and count.get('sent_starts',0)==contexts
         and count.get('title',0)==metadata.get('level_2_title',0),'independent_full_member_schema_census_disagrees')
    return {
        'questions':rows,'paper_questions':PUBLISHED[role], 'exact_paper_questions':rows==PUBLISHED[role],
        'contexts':contexts,'entries':entries,'invalid_original_sentence_inventories':sum(d.coordinates is None for d in documents),
        'nonempty_titles':len(titles),'unique_normalized_titles':len(set(titles)),
        'metadata_presence_by_scope':dict(metadata),'independent_structural_key_counts':count,
        'original_title_and_candidate_contents_exported':0,
    }


def envelope(archive,roles):
    counters={role:source_projection(role_bytes(archive,roles[role]),role) for role in NAMES}
    gate=all(count['exact_paper_questions'] for count in counters.values())
    return {'study':'kam-e448-full-mashqa-geometry-source-v1','phase':'A','archive_sha256':PIN,'protocol_sha256':PROTOCOL_SHA,
            'roles':counters,'paper_question_total':sum(PUBLISHED.values()),
            'archive_questions_total':sum(c['questions'] for c in counters.values()),
            'truth_values_decoded':0,'scientific_gate':'allow-phase-b' if gate else 'stopped-paper-role-count-mismatch'}


def reduce_pairs(documents,titles):
    component,near=graph(documents)
    by_title={}
    for i,title in enumerate(titles):
        if title:
            component.connect(i,by_title.setdefault(title,i))
    groups=defaultdict(list)
    for i,document in enumerate(documents):
        groups[component.find(i)].append(document)
    by_role={role:Counter() for role in NAMES}
    clean_widths=Counter()
    disjoint_strict=0
    for group in groups.values():
        scope={d.role for d in group}
        for role in scope:
            by_role[role]['document_components']+=1
            by_role[role]['cross_role_components']+=len(scope)>1
        inventory=defaultdict(list)
        for d in group:
            if d.coordinates is not None:
                inventory[(d.role,d.context,d.coordinates,d.sentences)].extend(d.q)
        eligible=defaultdict(list)
        for (role,ctx,coords,positions),qs in inventory.items():
            best,stats=select_pair(role,ctx,coords,positions,qs)
            by_role[role].update(stats)
            if best is not None:
                eligible[role].append(best)
        for role,values in eligible.items():
            by_role[role]['strict_components_before_role_reservation']+=1
            by_role[role]['strict_components_touching_other_roles']+=len(scope)>1
        if scope=={'test'} and eligible['test']:
            disjoint_strict+=1
            _,budget,both=min(eligible['test'])
            clean_widths[f'support_union_{budget}']+=1
            clean_widths['both_multisentence']+=both
            clean_widths['support_union_fits_at_3']+=budget<=3
            clean_widths['support_union_fits_at_5']+=budget<=5
    return {'total_components':len(groups), 'near_duplicate_matches':near,
            'all_role_counts':{role:dict(count) for role,count in by_role.items()},
            'test_role_clean_strict_document_components':disjoint_strict,
            'test_selected_twin_union_profile':dict(clean_widths),'gate_minimum_test_document_components':ADMIT,
            'strict_source_capacity_gate':disjoint_strict>=ADMIT}


def grade(archive,roles,receipt_path,pin):
    need(sha(receipt_path)==pin,'phase_a_proof_digest_rejected')
    receipt=json.loads(receipt_path.read_bytes())
    need(receipt==envelope(archive,roles) and receipt['scientific_gate']=='allow-phase-b',
         'phase_a_proof_or_paper_totals_rejected')
    documents=[]
    titles=[]
    coordinate_status={}
    for role in NAMES:
        p=json.loads(role_bytes(archive,roles[role]))
        current=parse_role(role,p,{})
        need(sum(len(d.q) for d in current)==PUBLISHED[role],'role_changed_at_annotated_parse')
        documents.extend(current)
        local_titles=[normalized_article(item['title']) if isinstance(item.get('title'),str) else '' for item in p['data']]
        titles.extend(local_titles[d.entry] for d in current)
        coordinate_status[role]={
            'invalid_candidate_inventories':sum(d.coordinates is None for d in current),
            'answer_labels':dict(Counter(q.status for d in current for q in d.q)),
            'answer_to_mapped_text_relation':dict(Counter(q.literal for d in current for q in d.q if q.literal)),
        }
    context={'study':'kam-e448-full-mashqa-geometry-source-v1','phase':'B','archive_sha256':PIN,'protocol_sha256':PROTOCOL_SHA,
             'phase_a_receipt_sha256':pin,'coordinate_status':coordinate_status,'canonical_original_article_id_proven':False,
             'prior_reservations_scope':'no named MASH-QA/WebMD source exposure found in public KAM audit; private ledgers not searched',
             'native_rows_or_ids_exported':0,'models_scored':0}
    try:
        context.update(reduce_pairs(documents,titles))
    except ValueError as e:
        need(str(e)=='strict_near_duplicate_exact_comparison_budget','unexpected_exact_component_error')
        context.update(strict_source_capacity_gate=False, stop='exact_graph_comparison_budget')
    return context


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--source-receipt',type=Path)
    p.add_argument('--source-receipt-sha')
    a=p.parse_args()
    need(sha(HERE/'PROSPECTIVE_E448.md')==PROTOCOL_SHA,'protocol_changed')
    need((a.source_receipt is None)==(a.source_receipt_sha is None),'source_receipt_and_pin_must_be_together')
    a.output.mkdir(mode=0o700)
    try:
        with arc.authenticated_zip(a.archive) as archive:
            roles=bound_roles(archive)
            result=(envelope(archive,roles) if a.source_receipt is None else
                    grade(archive,roles,a.source_receipt,a.source_receipt_sha))
        raw_write(a.output/'aggregate.safe.json',json_raw(result))
    except Exception as err:
        raw_write(a.output/'stop.safe.json',json_raw({'status':'source-audit-stop','exception_family':type(err).__name__}))
        raise SystemExit('Source audit stopped; see safe status receipt.') from None


if __name__=='__main__':
    main()
