"""Owner-local count-only MASH-QA induced train audit. No held member reads."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mashqa_e450_handoff'))
import handoff_e450 as old
from count_mashqa_e443 import PUBLISHED, digest, normalized_article, parse_role, select_pair, PAIR_SALT
from acquire_e443 import need, json_raw, raw_write

PROTOCOL='0cdcdc2d00f425db32ae3d3d20b7dfee957b24fa9c0e5f2093053c2b0905c3a9'
E450_STAGE='4015af5045de2eee8d79b2be8f65030baeb723e2aa1dab1aeab5f2141c7095f1'
E450_HANDOFF='667b8f230e404156c07ab741b2664c3709737e951c5025dc2d2585418169c0e8'
ACTUAL_ROLES=('fit','tuning')
STUDY='kam-e459-mashqa-unused-train-capacity-v1'


def file_pin(path,pin,*,private=False,cap=2_000_000):
    return old.engine.parent.read(path,pin,cap,private=private)


def train_source(archive,graph_receipt,capacity_receipt):
    graph=json.loads(file_pin(graph_receipt,old.ROLE_GRAPH))
    capacity=json.loads(file_pin(capacity_receipt,old.SOURCE))
    with old.source.old.arc.authenticated_zip(archive) as z:
        full_headers=old.source.old.bound_roles(z)
        train={'train':full_headers['train']}
        # The inherited source projector is invoked with exactly one member.
        docs,titles,urls,safe=old.source.projections(z,train)
        need(set(safe)=={'train'} and safe['train']==graph['source_roles']['train'],'exact_e448_train_geometry_changed')
        groups,stats=old.source.make_groups(docs,titles,urls)
        raw=json.loads(old.source.old.role_bytes(z,train['train']))
        native=parse_role('train',raw,{})
        originals={('train',i):[qa['question'] for qa in entry['paragraphs'][0]['qas']]
                   for i,entry in enumerate(raw['data'])}
        need(all(len(entry['paragraphs'])==1 for entry in raw['data']),'noncanonical_train_member_entry')
    status=dict(Counter(q.status for doc in native for q in doc.q))
    literal=dict(Counter(q.literal for doc in native for q in doc.q if q.literal))
    need(status==capacity['author_native_annotation_statuses']['train']['label_statuses']
         and literal==capacity['author_native_annotation_statuses']['train']['native_literal_mapping_statuses']
         and sum(status.values())==PUBLISHED['train'],'exact_e448_native_train_coordinate_labels_changed')
    need(len(native)==len(docs)==len(originals) and all(
        (a.role,a.entry,a.context,a.coordinates,a.sentences)==(b.role,b.entry,b.context,b.coordinates,b.sentences)
        and [q.source_id for q in a.q]==[q.source_id for q in b.q]
        and [q.normalized for q in a.q]==[normalized_article(w) for w in originals[(b.role,b.entry)]]
        for a,b in zip(docs,native,strict=True)),'train_native_label_free_projection_mismatch')
    return native,groups,originals,stats,graph['graph']['component_role_counts']['train']


def component_key(docs,group):
    return old.stable('native-component',sorted((docs[i].role,docs[i].entry,digest(docs[i].context)) for i in group))


def fit_role(component):
    h=old.stable('fit-tune-component',component)
    return 'tuning' if int(h[:16],16)%8==0 else 'fit'


def get_used(handoff_path,owner_nonce):
    handoff=json.loads(file_pin(handoff_path,E450_HANDOFF,private=True))
    need(handoff['study']==old.STUDY and handoff['stage_sha256']==E450_STAGE and
         handoff['source_graph_sha256']==old.ROLE_GRAPH and handoff['source_capacity_sha256']==old.SOURCE,
         'e450_train_role_handoff_not_exact')
    nonce=file_pin(owner_nonce,handoff['owner_nonce_sha256'],private=True,cap=32)
    need(len(nonce)==32,'e450_owner_nonce_not_exact')
    authorized={}
    root=handoff_path.parent/'support-roles'
    for role in ACTUAL_ROLES:
        info=root/role/'owner-labels.safe.json'
        table=root/role/'role-labels.private.jsonl'
        info_raw=file_pin(info,handoff['support_pins'][role]['support_receipt_sha256'],private=True)
        info_cell=json.loads(info_raw)
        wire=file_pin(table,info_cell['labels_sha256'],private=True)
        rows=[json.loads(raw) for raw in wire.splitlines()]
        groups=set()
        for i,row in enumerate(rows):
            need(set(row)=={'ordinal','component','support_ordinals'} and row['ordinal']==i
                 and old.engine.parent.pin(row['component']),'e450_train_support_ordinal_invalid')
            groups.add(row['component'])
        need(info_cell['study']==old.LABEL_STUDY and info_cell['role']==role and
             len(groups)==info_cell['components']==handoff['roles'][role]['components'] and
             len(rows)==info_cell['questions']==handoff['roles'][role]['questions'],'e450_used_counts_inconsistent')
        authorized[role]=(groups,info_raw,wire)
    need(authorized['fit'][0].isdisjoint(authorized['tuning'][0]),'original_e450_train_components_cross')
    return handoff,nonce,authorized


def authenticate_original_train_output(docs,groups,words,handoff,nonce,authorized):
    actual={}
    expected_keys={role:set() for role in ACTUAL_ROLES}
    used_groups=[]
    for group in groups:
        source_key=component_key(docs,group)
        key=old.private_id(nonce,'component',source_key)
        need(key not in actual,'source_induced_component_hmac_collision')
        actual[key]=group
        expected_role=fit_role(source_key)
        other='tuning' if expected_role=='fit' else 'fit'
        need(key not in authorized[other][0],'e450_assignment_role_mismatch')
        if key in authorized[expected_role][0]:
            expected_keys[expected_role].add(key)
            used_groups.append(group)
    for role in ACTUAL_ROLES:
        need(expected_keys[role]==authorized[role][0],'induced_train_source_cannot_authenticate_e450_used_components')

    # Rebuild exact fitted output using only actually admitted train components.
    known_roles,pools=old.select(docs,used_groups,words,None,held_counts={})
    files,shapes,pins=old.products(known_roles,nonce)
    cuts={}
    for role in ACTUAL_ROLES:
        info=files[f'support-roles/{role}/owner-labels.safe.json']
        original=files[f'support-roles/{role}/role-labels.private.jsonl']
        need((info,original)==authorized[role][1:] and shapes[role]==handoff['roles'][role]
             and pins[role]==handoff['support_pins'][role],'exact_e450_training_output_did_not_replay')
        cuts[role]=max(old.stable('fit-tune-endpoint',[group,identity,q.source_id,q.normalized])
                       for _,group,identity,_,pairs in known_roles[role] for q,_ in pairs)
        need(shapes[role]['questions']==old.TRAIN_BUDGET[role][0],'unfilled_train_quota_changes_bound')
    return expected_keys,cuts


def matchable(width,a,b):
    union=a|b
    relative=[min(4,5*i//width) for i in range(width)]
    ai={relative[i] for i in a-b}
    bi={relative[i] for i in b-a}
    neg_a={i for i,v in enumerate(relative) if i not in union and v in ai}
    neg_b={i for i,v in enumerate(relative) if i not in union and v in bi}
    return len(neg_a)>=2 and len(neg_b)>=2 and len(neg_a|neg_b)>=4


def one_inventory(context,coords,sentences,rows):
    exact,prior=select_pair('train',context,coords,sentences,[r[0] for r in rows])
    eligible=old.endpoint_rows(rows)
    identity=digest((context,coords))
    normalized=[normalized_article(sentence) for sentence in sentences]
    observed=0
    any_matched=False
    canonical=None
    for qa,qb in combinations((r[0] for r in eligible),2):
        a,b=qa.gold,qb.gold
        if (not a-b or not b-a or len(sentences)<6 or len(sentences)-len(a|b)<2 or max(len(a),len(b))<2
            or {normalized[i] for i in a-b}&{normalized[j] for j in b-a}):
            continue
        observed+=1
        both=matchable(len(sentences),a,b)
        any_matched|=both
        if exact is not None:
            qids=sorted((qa.source_id,qb.source_id),key=digest)
            tag=digest((PAIR_SALT,'train',identity,qids))
            if tag==exact[0]:
                need(canonical is None,'nonunique_train_original_pair_hash')
                canonical=both
    need(observed==prior['strict_pairs'] and ((exact is None)==(canonical is None)),
         'inherited_native_strict_pair_predicate_parity_failed')
    return identity,eligible,exact,canonical,any_matched,observed


def role_bounds(s,unknown,contaminated):
    need(0<=s<=unknown and 0<=contaminated<=unknown,'invalid_source_mixed_component_budget')
    return [max(0,s-contaminated),min(s,unknown-contaminated)]


def count(docs,groups,words,nonce,used,cuts,pure_count):
    roles={k:Counter() for k in (*ACTUAL_ROLES,'proven_mixed','unclassified')}
    unique_ranks=set()
    for group in groups:
        comp=component_key(docs,group)
        opaque=old.private_id(nonce,'component',comp)
        selected_role=fit_role(comp)
        inventories=defaultdict(list)
        for i in group:
            d=docs[i]
            if d.coordinates is not None:
                key=d.context,d.coordinates,d.sentences
                inventories[key].extend((q,word,d.entry,pos) for pos,(q,word) in enumerate(
                    zip(d.q,words[(d.role,d.entry)],strict=True)))
        chosen=[]
        any_matched=False
        eligible_before=False
        pair_total=0
        valid_endpoints=0
        for (context,coords,sentences),rows in inventories.items():
            ident,eligible,exact,canonical,matched,observed=one_inventory(context,coords,sentences,rows)
            for q,*_ in eligible:
                rank=old.stable('fit-tune-endpoint',[comp,ident,q.source_id,q.normalized])
                need(rank not in unique_ranks,'unexpected_endpoint_hash_rank_collision')
                unique_ranks.add(rank)
                eligible_before|=rank<cuts[selected_role]
            if exact is not None:
                chosen.append((exact,canonical))
            any_matched|=matched
            pair_total+=observed
            valid_endpoints+=len(eligible)
        role=selected_role if opaque in used[selected_role] else 'proven_mixed' if eligible_before else 'unclassified'
        stat=roles[role]
        stat['component_count']+=1
        stat['original_train_candidate_endpoints']+=valid_endpoints
        stat['strict_pair_options']+=pair_total
        stat['strict_component_count']+=bool(chosen)
        stat['canonical_strict_pair_has_matched_controls']+=bool(chosen and min(chosen)[1])
        stat['any_strict_pair_has_matched_controls']+=any_matched
    count_induced=len(groups)
    contamination=count_induced-pure_count
    unresolved_contamination=contamination-roles['proven_mixed']['component_count']
    unclear=roles['unclassified']
    bounds={name:role_bounds(unclear[name],unclear['component_count'],unresolved_contamination) for name in
            ('strict_component_count','canonical_strict_pair_has_matched_controls','any_strict_pair_has_matched_controls')}
    strict=bounds['strict_component_count']
    matched=bounds['any_strict_pair_has_matched_controls']
    need(all(roles[k]['component_count']==len(used[k]) for k in ACTUAL_ROLES)
         and sum(r['component_count'] for r in roles.values())==count_induced,'used_and_unused_component_partition_changed')
    return {'induced_train_components':count_induced,'historical_pure_train_components':pure_count,
            'induced_components_inside_full_mixed_components':contamination,
            'cutoff_proven_mixed_components':roles['proven_mixed']['component_count'],
            'unclassified_components_inside_full_mixed_components':unresolved_contamination,
            'unused_pure_train_components_exact':pure_count-sum(len(s) for s in used.values()),
            'held_free_untouched_capacity_intervals':bounds,
            'actual_component_scope_is_anonymous_and_unresolved':unresolved_contamination>0,
            'minimum_250_strict_capacity_certified':strict[0]>=250,
            'planning_400_strict_capacity_certified':strict[0]>=400,
            'minimum_250_matched_capacity_certified':matched[0]>=250,
            'planning_400_matched_capacity_certified':matched[0]>=400,
            'source_status_counts':{k:dict(c) for k,c in roles.items()}}


def main():
    p=ArgumentParser(description=__doc__)
    for flag in ('archive','e448-graph','e448-capacity','e450-handoff','e450-nonce','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args()
    need(sha256((HERE/'PROSPECTIVE_E459.md').read_bytes()).hexdigest()==PROTOCOL,'e459_protocol_changed')
    old.verify_stage(E450_STAGE)
    a.output.mkdir(mode=0o700)
    base={'study':STUDY,'protocol_sha256':PROTOCOL,'archive_sha256':old.source.PIN,
          'e448_graph_sha256':old.ROLE_GRAPH,'e448_capacity_sha256':old.SOURCE,'e450_handoff_sha256':E450_HANDOFF,
          'e450_stage_sha256':E450_STAGE,'owner_exported_rows_or_ids':0,'model_or_score_reads':0,
          'validation_or_test_members_opened':0,'opened_held_roles_in_any_stage':False}
    try:
        docs,groups,words,graph,pure=train_source(a.archive,a.e448_graph,a.e448_capacity)
        handoff,nonce,auth=get_used(a.e450_handoff,a.e450_nonce)
        used,cuts=authenticate_original_train_output(docs,groups,words,handoff,nonce,auth)
        out={**base,'exact_e450_fit_tuning_reader_support_and_receipt_replay':True,'train_induced_graph':graph,
             **count(docs,groups,words,nonce,used,cuts,pure)}
        raw_write(a.output/'census.safe.json',json_raw(out))
    except Exception as e:
        safe=str(e) if str(e).isidentifier() else 'sanitized_exception'
        raw_write(a.output/'stop.safe.json',json_raw({**base,'status':'source_stop','error':safe,'error_class':type(e).__name__}))
        raise SystemExit('E459 owner source audit stopped.') from None


if __name__=='__main__':
    main()
