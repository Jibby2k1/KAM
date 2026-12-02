"""Owner-only exact train component and assessment membership projection."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
E459=HERE.parent/'mashqa_unused_train_census_e459'
E459_SOURCE={'census_e459.py':'4f9d9d5ed429b3d71349729e9a6ca9f7c6c9c06f96545f79ff8df45ebd1fa7f2',
             'reconcile_e459.py':'0015fb7776e1ecd1d8d466b4c1182c6b60cfbea43428cbc1f5a180e68d57f5e7'}
if any(sha256((E459/name).read_bytes()).hexdigest()!=expected for name,expected in E459_SOURCE.items()):
    raise RuntimeError('E461 exact E459 source parents do not match')
sys.path.insert(0,str(E459))
import census_e459 as gate
import reconcile_e459 as reconcile
from count_mashqa_e443 import digest
from acquire_e443 import need, json_raw, raw_write

STUDY='kam-e461-owner-pure-train-membership-v1'
PROTOCOL='b864cff85d7bbebdaf5412c4b63389fdff30a92e84b838bdf064511a8cd933d8'
REFINED='befc003d5467ed34f5a10aabfda7f0859997922852581e089e4fadc38da64f70'
ROLE_COUNTS={'fit':2533,'tuning':383,'unused-strict':772,'unused-other':598}
SAFE_ROLES={'train','development','test'}

def pin(raw):
    return sha256(raw).hexdigest()


def verified(path,digest_hex):
    return json.loads(gate.file_pin(path,digest_hex))


def projection_matches(expected,actual):
    return ((expected.role,expected.entry,expected.context,expected.coordinates,expected.sentences)==
            (actual.role,actual.entry,actual.context,actual.coordinates,actual.sentences)
            and [(q.source_id,q.normalized) for q in expected.q]==[(q.source_id,q.normalized) for q in actual.q])


def pure_partition(full_docs,full_groups,train,induced_groups):
    joined=[]
    seen=set()
    mapped={(d.role,d.entry):i for i,d in enumerate(train)}
    need(len(mapped)==len(train) and all(d.role=='train' for d in train),'e461_train_entry_roster_not_unique')
    induced={tuple(sorted(group)) for group in induced_groups}
    for items in full_groups:
        need(items and all(type(i) is int and 0<=i<len(full_docs) and i not in seen for i in items)
             and len(items)==len(set(items)),'e461_full_document_partition_invalid')
        seen.update(items)
        roles={full_docs[i].role for i in items}
        need(roles<=SAFE_ROLES,'e461_unknown_full_source_role')
        if roles=={'train'}:
            opaque=[]
            for i in items:
                d=full_docs[i]
                train_idx=mapped.get((d.role,d.entry))
                need(train_idx is not None and projection_matches(d,train[train_idx]),'e461_train_source_inventory_changed')
                opaque.append(train_idx)
            g=tuple(sorted(opaque))
            need(g in induced,'e461_pure_group_changed_in_induced_graph')
            joined.append(g)
    need(len(seen)==len(full_docs) and len(set(joined))==len(joined),'e461_full_document_coverage_invalid')
    all_source_train=[d for d in full_docs if d.role=='train']
    need(len(all_source_train)==len(train) and set((d.role,d.entry) for d in all_source_train)==set(mapped) and
         all(projection_matches(d,train[mapped[(d.role,d.entry)]]) for d in all_source_train),
         'e461_full_and_induced_train_projection_changed')
    return joined


def safe_handle(nonce,tag,value):
    return gate.old.private_id(nonce,'e461/'+tag,value)


def held_free_rows(docs,groups,originals,nonce,used,expect=ROLE_COUNTS):
    members,twin_rows=[],[]
    audit=Counter()
    actual_role=Counter()
    seen_docs=set()
    for group in groups:
        source_key=gate.component_key(docs,group)
        component=gate.old.private_id(nonce,'component',source_key)
        if component in used['fit']:
            role='fit'
        elif component in used['tuning']:
            role='tuning'
        else:
            role='unused-other'
            inventories=defaultdict(list)
            for i in group:
                doc=docs[i]
                if doc.coordinates is not None:
                    item=(doc.context,doc.coordinates,doc.sentences)
                    inventories[item].extend((q,w,doc.entry,position) for position,(q,w) in enumerate(
                        zip(doc.q,originals[(doc.role,doc.entry)],strict=True)))
            choices=[]
            any_match=False
            for inventory,rows in inventories.items():
                ident,_,exact,matchable,has_alternative,_=gate.one_inventory(*inventory,rows)
                any_match|=has_alternative
                if exact is not None:
                    choices.append((exact,ident,matchable,inventory,rows))
            if choices:
                role='unused-strict'
                exact,ident,matchable,inventory,rows=min(choices,key=lambda x:(x[0],x[1]))
                best=gate.old.exact_winner('train',inventory,rows)
                need(best is not None and best[0]==exact,'e461_original_selected_strict_twin_does_not_replay')
                endpoints=best[1]
                x,y=(row[0].gold for row in endpoints)
                need(gate.matchable(len(inventory[2]),x,y)==matchable and len(x|y)==exact[1],
                     'e461_selected_control_geometry_mismatch')
                twin_rows.append({'component':component,'inventory':safe_handle(nonce,'inventory',[component,ident]),
                    'twin':safe_handle(nonce,'twin',[component,exact[0]]),
                    'endpoints':[safe_handle(nonce,'endpoint',[component,ident,row[0].source_id,row[2],row[3]])
                                 for row in endpoints],
                    'candidate_width':len(inventory[2]),'support_union_size':len(x|y),
                    'endpoint_support_widths':[len(x),len(y)],'canonical_position_match':matchable,
                    'any_strict_pair_position_match':any_match})
                audit['canonical_position_matches']+=matchable
                audit['any_strict_pair_position_matches']+=any_match
                audit['union_fits_at_5']+=len(x|y)<=5
                audit['both_endpoint_supports_fit_at_5']+=max(len(x),len(y))<=5
        opaque=sorted(safe_handle(nonce,'entry',[d.role,d.entry,digest(d.context)]) for d in (docs[i] for i in group))
        need(len(opaque)==len(set(opaque)) and not set(opaque)&seen_docs,'e461_duplicate_opaque_document_membership')
        seen_docs.update(opaque)
        members.append({'component':component,'role':role,'members':opaque})
        actual_role[role]+=1
    need(dict(actual_role)==expect,'e461_exact_pure_train_role_totals_changed')
    member_keys={r['component'] for r in members}
    need(len(member_keys)==len(members) and {r['component'] for r in twin_rows}==
         {r['component'] for r in members if r['role']=='unused-strict'}
         and all(len(set(r['endpoints']))==2 for r in twin_rows),'e461_opaque_assessment_membership_not_unique')
    return sorted(members,key=lambda r:r['component']),sorted(twin_rows,key=lambda r:r['component']),dict(audit)


def validate_output(members,twins,counts,expect=ROLE_COUNTS):
    role_map={m['component']:m['role'] for m in members}
    need(len(role_map)==len(members) and dict(Counter(role_map.values()))==expect and
         len({t['component'] for t in twins})==len(twins)==expect.get('unused-strict',0),
         'e461_ledger_counts_not_exact')
    check=Counter()
    ids=set()
    for row in members:
        need(set(row)=={'component','role','members'} and gate.old.engine.parent.pin(row['component']) and row['members'] and
             all(gate.old.engine.parent.pin(x) for x in row['members']) and not ids&set(row['members']),
             'e461_ledger_has_invalid_opaque_payload')
        ids.update(row['members'])
    for row in twins:
        need(set(row)=={'component','inventory','twin','endpoints','candidate_width','support_union_size',
             'endpoint_support_widths','canonical_position_match','any_strict_pair_position_match'} and
             role_map.get(row['component'])=='unused-strict' and
             all(gate.old.engine.parent.pin(row[key]) for key in ('component','inventory','twin')) and
             isinstance(row['endpoints'],list) and len(row['endpoints'])==2 and
             all(gate.old.engine.parent.pin(x) for x in row['endpoints']) and
             row['candidate_width']-row['support_union_size']>=2 and max(row['endpoint_support_widths'])>=2 and
             all(type(row[key]) is bool for key in ('canonical_position_match','any_strict_pair_position_match')) and
             (not row['canonical_position_match'] or row['any_strict_pair_position_match']),
             'e461_assessment_ledger_has_invalid_opaque_payload')
        check['canonical_position_matches']+=row['canonical_position_match']
        check['any_strict_pair_position_matches']+=row['any_strict_pair_position_match']
        check['union_fits_at_5']+=row['support_union_size']<=5
        check['both_endpoint_supports_fit_at_5']+=max(row['endpoint_support_widths'])<=5
    need(dict(check)==counts,'e461_ledger_exact_control_totals_changed')
    return len(ids)


def stage_identity(expected):
    manifest=(HERE/'E461_STAGE.sha256').read_bytes()
    need(pin(manifest)==expected,'e461_stage_digest_mismatch')
    names=set()
    for line in manifest.decode('ascii').splitlines():
        h,member=line.split('  ',1)
        p=(HERE/member).resolve()
        need(p.is_relative_to(HERE) and member not in names and pin(p.read_bytes())==h,'e461_stage_file_mismatch')
        names.add(member)
    need(names=={'PROSPECTIVE_E461.md','project_e461.py','fixture_e461.py','README.md','GENERATED.safe.json'},
         'e461_stage_manifest_scope')
    need(pin((HERE/'PROSPECTIVE_E461.md').read_bytes())==PROTOCOL,'e461_protocol_digest_mismatch')


def project(a):
    stage_identity(a.stage_sha256)
    gate.old.verify_stage(gate.E450_STAGE)
    expected_graph=verified(a.e448_graph,gate.old.ROLE_GRAPH)
    previous_census=verified(a.e459_census,reconcile.CENSUS)
    original_capacity=verified(a.e448_capacity,gate.old.SOURCE)
    refined=verified(a.e459_refined,REFINED)
    need(refined==reconcile.reconcile(previous_census,original_capacity),'e461_previous_train_receipt_not_exact')

    # This full-role process projects only the original nontruth fields of archived val/test.
    with gate.old.source.old.arc.authenticated_zip(a.archive) as z:
        all_headers=gate.old.source.old.bound_roles(z)
        full,titles,urls,source_roles=gate.old.source.projections(z,all_headers)
        outer,geometry=gate.old.source.make_groups(full,titles,urls)
    need(source_roles==expected_graph['source_roles'] and geometry==expected_graph['graph'],
         'e461_full_e448_source_graph_did_not_replay')

    train,induced,originals,induced_stats,pure_total=gate.train_source(a.archive,a.e448_graph,a.e448_capacity)
    need(induced_stats==previous_census['train_induced_graph'],'e461_train_induced_graph_did_not_replay')
    pure=pure_partition(full,outer,train,induced)
    need(len(pure)==pure_total==4286,'e461_pure_train_count_did_not_replay')
    old_handoff,nonce,auth=gate.get_used(a.e450_handoff,a.e450_nonce)
    used,_=gate.authenticate_original_train_output(train,pure,originals,old_handoff,nonce,auth)
    need({k:len(ids) for k,ids in used.items()}=={k:ROLE_COUNTS[k] for k in used},
         'e461_used_train_roles_changed')

    members,twins,counts=held_free_rows(train,pure,originals,nonce,used)
    docs=validate_output(members,twins,counts)
    known=refined['refined_matchable_untouched_pure_train_component_intervals']
    for member,result_key in (('canonical_strict_pair_has_matched_controls','canonical_position_matches'),
                              ('any_strict_pair_has_matched_controls','any_strict_pair_position_matches')):
        lo,hi=known[member]
        need(lo<=counts[result_key]<=hi,'e461_exact_matched_control_count_violates_prior_bounds')
    membership=b''.join(json_raw(row) for row in members)
    schedule=b''.join(json_raw(row) for row in twins)
    safe=json_raw({'study':STUDY,'protocol_sha256':PROTOCOL,'stage_sha256':a.stage_sha256,
        'archive_sha256':gate.old.source.PIN,'source_graph_sha256':gate.old.ROLE_GRAPH,'source_capacity_sha256':gate.old.SOURCE,
        'e450_train_handoff_sha256':gate.E450_HANDOFF,'e459_census_sha256':reconcile.CENSUS,'e459_refined_sha256':REFINED,
        'pure_train_member_ledger_sha256':pin(membership),'assessment_twin_ledger_sha256':pin(schedule),
        'exact_historical_full_role_graph':True,'exact_train_e450_roles':True,'pure_train_components':len(members),
        'pure_train_document_count':docs,'source_scope_counts':ROLE_COUNTS,'assessment_source_geometry':counts,
        'archived_val_test_truth_values_decoded':0,'native_text_label_or_ids_in_output':0,'model_score_reads':0})
    gate.old.engine.write_tree(a.output,{'owner-private/pure-train-members.private.jsonl':membership,
        'owner-private/assessment-twins.private.jsonl':schedule,'projection.safe.json':safe})
    print(pin(safe))


def main():
    p=ArgumentParser(description=__doc__)
    for flag in ('archive','e448-graph','e448-capacity','e450-handoff','e450-nonce','e459-census','e459-refined','output'):
        p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--stage-sha256',required=True)
    a=p.parse_args()
    try:
        project(a)
    except Exception as e:
        raise SystemExit(f'E461 source projection failed before owner inventory release ({type(e).__name__}).') from None


if __name__=='__main__':
    main()
