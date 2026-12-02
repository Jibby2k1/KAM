"""Count exact source annotations over literal MASH-QA archive filename roles."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'mashqa_full_source_e448'))
import e448 as old
from acquire_e443 import PIN, need, json_raw, raw_write
from count_mashqa_e443 import graph, normalized_article, parse_role, select_pair

PROTOCOL='10e1bd08128499908a52d9e1f056fb59082e56bb52b15f13839a0cdc38a3762d'
PARENT='a1c444011a48d1a5994c3cbaf24a22035d2871b8000b4719c83b18a0a3755564'
COUNTS={'train':(27728,4532),'development':(3587,521),'test':(3493,521)}


def url_key(value):
    if not isinstance(value,str) or not value or not value.isascii() or any(not 32<ord(c)<127 for c in value):
        return None
    try:
        u=urlsplit(value)
        host=u.hostname
        default={'https':443,'http':80}.get(u.scheme)
        if (default is None or u.port not in (None,default) or u.username is not None or not host
                or not (host=='webmd.com' or host.endswith('.webmd.com')) or not u.path.startswith('/')):
            return None
        return host.removeprefix('www.'),u.path,u.query
    except ValueError:
        return None


def projected_documents(payload, role):
    # The inherited redaction parser names its source role test by construction.
    return [replace(doc, role=role) for doc in old.arc.test_docs(payload)]


def projections(archive,roles):
    all_docs=[]
    titles=[]
    urls=[]
    public={}
    for role,info in roles.items():
        raw=old.role_bytes(archive,info)
        summary=old.source_projection(raw,role)
        additions=((old.arc.PICKED[2],'title'),(old.arc.PICKED[6],'url'))
        need(all(key not in fields for fields,key in additions),'non_label_projection_keys_changed')
        for fields,key in additions:
            fields[key]=None
        try:
            p,_=old.arc.decode_test_source(raw.decode('utf-8'))
        finally:
            for fields,key in additions:
                del fields[key]
        documents=projected_documents(p,role)
        questions=sum(len(d.q) for d in documents)
        need((questions,len(documents))==COUNTS[role] and questions==summary['questions']
             and len(p['data'])==summary['entries']==len(documents),'release_file_non_gold_count_failed')
        c=Counter()
        by_entry=[]
        for e in p['data']:
            count=Counter()
            for para in e['paragraphs']:
                for row in para['qas']:
                    value=row.get('url')
                    count['source_url_present']+=('url' in row)
                    count['source_url_nonempty_text']+=isinstance(value,str) and bool(value.strip())
                    key=url_key(value)
                    count['source_url_valid_webmd']+=key is not None
            keys={url_key(row.get('url')) for para in e['paragraphs'] for row in para['qas']}
            keys.discard(None)
            by_entry.append(keys)
            count['entry_with_one_normalized_valid_url']+=(len(keys)==1)
            count['entry_with_multiple_normalized_valid_urls']+=(len(keys)>1)
            count['entry_with_no_normalized_valid_url']+=not keys
            c.update(count)
        canon=[normalized_article(e['title']) if isinstance(e.get('title'),str) else '' for e in p['data']]
        all_docs.extend(documents)
        titles.extend(canon[d.entry] for d in documents)
        urls.extend(by_entry[d.entry] for d in documents)
        public[role]={**dict(c),'exact_unique_normalized_valid_qa_urls':len(set().union(*by_entry)),
                      'source_rows':questions,'source_contexts':len(documents),
                      'invalid_original_sentence_inventories':summary['invalid_original_sentence_inventories']}
    return all_docs,titles,urls,public


def make_groups(documents,titles,urls):
    need(set(d.role for d in documents)<=set(COUNTS) and len(documents)==len(titles)==len(urls),
         'non_label_graph_input_shape_changed')
    ds,near=graph(documents)
    buckets={}
    joins=Counter()
    for i,title in enumerate(titles):
        if title:
            j=buckets.setdefault(('title',title),i)
            if ds.find(i)!=ds.find(j):
                ds.connect(i,j)
                joins['title_component_merges']+=1
    for i,sites in enumerate(urls):
        for site in sorted(sites):
            j=buckets.setdefault(('qa_url',site),i)
            if ds.find(i)!=ds.find(j):
                ds.connect(i,j)
                joins['qa_url_component_merges']+=1
    groups=defaultdict(list)
    for i,_ in enumerate(documents):
        groups[ds.find(i)].append(i)
    scopes=Counter('+'.join(sorted({documents[i].role for i in indices})) for indices in groups.values())
    safe={'all_components':len(groups),'component_role_counts':dict(scopes),'exact_near_duplicate_matches':near,
          'component_merges':dict(joins),'largest_component_contexts':max(map(len,groups.values()))}
    return list(groups.values()),safe


def pairs(documents,groups):
    by_role={role:Counter() for role in COUNTS}
    held_width=Counter()
    held=0
    for ids in groups:
        scope={documents[i].role for i in ids}
        inventories=defaultdict(list)
        for i in ids:
            d=documents[i]
            if d.coordinates is not None:
                inventories[(d.role,d.context,d.coordinates,d.sentences)].extend(d.q)
        eligible=defaultdict(list)
        for (role,txt,coords,sentences),questions in inventories.items():
            best,statistics=select_pair(role,txt,coords,sentences,questions)
            by_role[role].update(statistics)
            if best is not None:
                eligible[role].append(best)
        for role in eligible:
            by_role[role]['eligible_components_before_role_reservations']+=1
            by_role[role]['eligible_components_touching_another_role']+=len(scope)>1
        if scope=={'test'} and eligible['test']:
            held+=1
            _,budget,both=min(eligible['test'])
            held_width[f'union_{budget}']+=1
            held_width['both_multi_sentence']+=both
            held_width['union_fits_at_3']+=budget<=3
            held_width['union_fits_at_5']+=budget<=5
    return {'held_strict_clean_components':held,'held_support_union_profile':dict(held_width),
            'strict_pair_stages_by_literal_role':{role:dict(count) for role,count in by_role.items()},
            'capacity_passed':held>=80,'capacity_floor':80}


def exact_annotation_parse(archive,roles,source_docs):
    result=[]
    status_by_role={}
    for role,info in roles.items():
        p=json.loads(old.role_bytes(archive,info))
        rows=parse_role(role,p,{})
        result.extend(rows)
        counts=Counter(q.status for doc in rows for q in doc.q)
        need(sum(counts.values())==COUNTS[role][0],'native_annotation_denominator_changed')
        status_by_role[role]={'label_statuses':dict(counts),'native_literal_mapping_statuses':dict(
            Counter(q.literal for doc in rows for q in doc.q if q.literal))}
    need(len(source_docs)==len(result),'annotation_source_doc_alignment_changed')
    for source,full in zip(source_docs,result,strict=True):
        need((source.role,source.entry,source.context,source.coordinates,source.sentences)==
             (full.role,full.entry,full.context,full.coordinates,full.sentences)
             and [(q.source_id,q.normalized) for q in source.q]==[(q.source_id,q.normalized) for q in full.q],
             'annotation_source_query_alignment_changed')
    return result,status_by_role


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--e448-source-receipt',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    need(old.sha(ROOT/'PROSPECTIVE_FILE_ROLES.md')==PROTOCOL and old.sha(a.e448_source_receipt)==PARENT,
         'preregistered_or_parent_hash_changed')
    old_scope=json.loads(a.e448_source_receipt.read_bytes())
    need(old_scope['truth_values_decoded']==0 and old_scope['scientific_gate']=='stopped-paper-role-count-mismatch',
         'wrong_parent_e448_stop')
    a.output.mkdir(mode=0o700)
    base={'study':'kam-mashqa-literal-full-release-v2','source_sha256':PIN,'parent_e448_stop_sha256':PARENT,
          'protocol_sha256':PROTOCOL,'actual_native_examples_or_ids_exported':0,'model_scores':0,
          'paper_split_performance_claim_admitted':False,'canonical_original_article_identity_attested':False}
    try:
        with old.arc.authenticated_zip(a.archive) as archive:
            roles=old.bound_roles(archive)
            docs,titles,urls,public=projections(archive,roles)
            for role,value in public.items():
                old_cell=old_scope['roles'][role]
                need(value['source_rows']==old_cell['questions'] and value['source_contexts']==old_cell['contexts']
                     and value['source_url_present']==old_cell['independent_structural_key_counts']['url'],
                     'non_label_parent_counts_changed')
            need(Counter(d.role for d in docs)=={role:count for role,(_,count) in COUNTS.items()},
                 'non_label_document_role_footprint_changed')
            groups,geometry=make_groups(docs,titles,urls)
            source_receipt=a.output/'source-before-annotation.safe.json'
            raw_write(source_receipt,json_raw({**base,'source_roles':public,'graph':geometry,'truth_values_decoded':0}))
            native,label_status=exact_annotation_parse(archive,roles,docs)
        seal={**base,'source_before_annotation_sha256':old.sha(source_receipt),
              'annotation_alignment_and_scope_exact':True,'author_native_annotation_statuses':label_status,**pairs(native,groups)}
        raw_write(a.output/'capacity.safe.json',json_raw(seal))
    except Exception as err:
        raw_write(a.output/'stop.safe.json',json_raw({'status':'source-audit-stop','exception_family':type(err).__name__,
                  'annotations_phase_may_have_started':(a.output/'source-before-annotation.safe.json').exists()}))
        raise SystemExit('Source audit stopped; see safe status receipt.') from None


if __name__=='__main__':
    main()
