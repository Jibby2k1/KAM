"""Source-only exact Hall qualification for the fixed six Debian publication blocks."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import importlib.util
from itertools import combinations
import json
import lzma
import os
from pathlib import Path
import re

import networkx as nx

from acquire import PLAN_PIN, compressed_file, file_digest, write_json
from lock import MAIN, ROOT, pinned

REPLAY = MAIN.parent
PRIOR = ROOT.parent/'kam-debian-six-alternating-source'
BINARY = 'main/binary-amd64/Packages.xz'
SOURCE = 'main/source/Sources.xz'
DIRECT = re.compile(r'^(Package|Version|Architecture): ([^\n]+)\n?$')
ROLES = ('target', 'sham', 'auxiliary')


def dependency(plan):
    pins=plan['reference_receipt_sha256']
    source=PRIOR/'run.py'
    assert file_digest(source)==pins['prior_six_edge_roles_source']
    assert file_digest(MAIN/'audit_main.py')==pins['original_parser_source']
    spec=importlib.util.spec_from_file_location('registered_source_group_replay',source)
    prior=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    return prior


def transport(plan):
    ledger_path=ROOT/'transfer-ledger.json'
    ledger=json.loads(ledger_path.read_bytes())
    objects=plan['source_index_objects_by_sha256']
    new={key:row for key,row in objects.items() if row['location']=='authorized_new'}
    assert ledger['plan_sha256']==PLAN_PIN
    assert len(new)==len(ledger['verified_new_index_objects'])==16
    assert set(ledger['actual_request_ledger'])==set(new)==set(ledger['verified_new_index_objects'])
    all_response=0
    for digest,row in new.items():
        assert ledger['verified_new_index_objects'][digest]=={'bytes':row['bytes'],'exact_signed_checksum':True}
        calls=ledger['actual_request_ledger'][digest]
        assert [call['method'] for call in calls]==['HEAD','GET']
        assert all(call['exit_code']==0 and call['header_bytes']<=16000 for call in calls)
        assert calls[0]['body_bytes']==0 and calls[1]['status']==200 and calls[1]['body_bytes']==row['bytes']
        all_response+=sum(call['header_bytes']+call['body_bytes'] for call in calls)
    assert all_response==ledger['actual_response_header_and_body_bytes']<=ledger['hard_actual_header_and_body_cap_bytes']==178_000_000
    assert sum(row['bytes'] for row in new.values())==ledger['signed_compressed_payload_bytes']==174_979_840
    for digest,row in objects.items():
        path=compressed_file(digest,row)
        assert path.stat().st_size==row['bytes'] and file_digest(path)==digest
    return ledger


def source_protection(plan, prior):
    pins=plan['reference_receipt_sha256']
    bundle=pinned(MAIN/'snapshots/signed-budget.json',pins['original_signed_index_inventory'])
    schedule=pinned(MAIN/'plan.json',pins['original_main_plan'])['plan_time_groups']
    source=pinned(MAIN/'main-qualification.json',pins['original_main_source_receipt'])
    material=pinned(REPLAY/'fit-development/aggregate-receipt.json',pins['original_materialization_receipt'])
    index=prior.OpaqueIndexes(bundle['releases'])
    old_fit_dev, old_sizes=prior.fit_dev_exclusion(index,schedule,material['cohorts'])
    counts={}
    print('Verified protected fit and development observations.',flush=True)
    _,_,_,old_eval=prior.source_graph(index,schedule['evaluation'],[1,3,5,7,9,11],source['cohorts']['evaluation'])
    assert not old_eval & old_fit_dev
    assert prior.digest(sorted(old_eval))==material['source_component_protection']['evaluation']['protected_group_set_sha256']
    counts['fit_development_groups_before_added_source_identities_by_phase']=old_sizes
    counts['combined_fit_development_groups_before_added_source_identities']=len(old_fit_dev)
    counts['registered_evaluation_role_groups_before_added_source_identities']=len(old_eval)
    return index, old_fit_dev, old_eval, counts


def direct_versions(path):
    result=defaultdict(set)
    current={}
    with lzma.open(path,'rt',encoding='utf-8') as data:
        for raw in data:
            if raw in {'\n','\r\n'}:
                if current.get('Architecture')=='amd64':
                    result[current['Package']].add(current['Version'])
                current={}
                continue
            match=DIRECT.match(raw)
            if match:
                field, value=match.groups()
                assert field not in current
                current[field]=value
    if current.get('Architecture')=='amd64':
        result[current['Package']].add(current['Version'])
    return result


class Catalogs:
    def __init__(self, plan, index, parser):
        self.index=index
        self.parser=parser
        self.records=plan['source_index_objects_by_sha256']
        self.source_versions={}
        self.binary_counts={}
        self.state_counts={}
        for digest,row in sorted(self.records.items()):
            if row['index_path']!=SOURCE:
                continue
            path=compressed_file(digest,row)
            versions=set()
            with lzma.open(path,'rt',encoding='utf-8') as file:
                for source in parser.limited_paragraphs(file):
                    key=(source['Package'],source['Version'])
                    versions.add(key)
                    self.index.components.add(key[0],source)
            self.source_versions[digest]=versions

    @lru_cache(maxsize=8)
    def _binary(self,digest):
        path=compressed_file(digest,self.records[digest])
        stanzas=defaultdict(set)
        with lzma.open(path,'rt',encoding='utf-8') as file:
            for row in self.parser.limited_paragraphs(file):
                if row['Architecture']=='amd64':
                    stanzas[row['Package']].add((row['Version'],*self.parser.exact_source(row)))
        direct=direct_versions(path)
        assert stanzas.keys()==direct.keys()
        assert all(direct[key]=={t[0] for t in stanzas[key]} for key in stanzas)
        result={k:next(iter(options)) for k,options in stanzas.items() if len(options)==1}
        self.binary_counts[digest]={'checked_explicit_amd64_binary_version_sets': len(direct),
                                    'ambiguous_binary_version_or_source_keys': len(direct)-len(result)}
        return result

    @lru_cache(maxsize=8)
    def _state(self, binary, source):
        source_keys=self.source_versions[source]
        packages=self._binary(binary)
        result={package:(self.index.opaque(version),source_package)
                for package,(version,source_package,source_version) in packages.items()
                if (source_package,source_version) in source_keys}
        self.state_counts[binary,source]={
            'admitted_exact_source_binary_keys':len(result),
            'binary_keys_without_exact_source_version_excluded':len(packages)-len(result),
        }
        return result

    def state(self,endpoint):
        indexes=endpoint['indexes']
        return self._state(indexes[BINARY]['sha256'],indexes[SOURCE]['sha256'])


def inspect_block(block, catalogs, fit_dev, registered_roles):
    left,right=map(catalogs.state,block['sid_endpoints'])
    old_control,new_control=map(catalogs.state,block['alternate_endpoints'])
    group=catalogs.index.components.find
    target,sham={},{}
    counts=Counter()
    for package,(before,source) in left.items():
        current=right.get(package)
        if current is None or current[1]!=source or current[0]==before:
            continue
        family=group(source)
        counts['genuinely_changed_typed_sid_keys']+=1
        if family not in fit_dev:
            sham[package]=family
        if package not in old_control or old_control[package]!=new_control.get(package):
            continue
        counts['changed_sid_keys_with_stable_exact_control']+=1
        control,control_source=old_control[package]
        if group(control_source)!=family or control in {before,current[0]}:
            continue
        counts['stable_distinct_exact_control_with_same_source_family']+=1
        if family not in fit_dev:
            target[package]=family
    assert set(target)<=set(sham)
    assert all(target[key]==sham[key] for key in target)
    targets=set(target.values())
    shams=set(sham.values())
    auxiliary=set()
    for pre,post in ((left,right),(old_control,new_control)):
        auxiliary.update(group(pair[1]) for package,pair in pre.items() if post.get(package)==pair)
    auxiliary-=fit_dev|registered_roles
    assert not (targets|shams|auxiliary)&fit_dev
    assert not auxiliary&registered_roles
    counts.update(allowable_target_addresses=len(target),allowable_sham_addresses=len(sham),
                  allowable_target_families=len(targets),allowable_sham_families=len(shams),
                  available_stable_auxiliary_families_before_joint_assignment=len(auxiliary),
                  local_exact_role_ceiling_before_auxiliary_assignment=min(len(targets),len(shams)//2))
    return dict(zip(ROLES,(targets,shams,auxiliary))),dict(counts)


def subset_union_counts(options, slots):
    # Möbius/zeta subset accumulation gives N(S) = all families minus those
    # whose entire incidence mask lies in the complement of S.
    family_masks=defaultdict(int)
    for i,slot in enumerate(slots):
        for family in options[slot]:
            family_masks[family]|=1<<i
    full=(1<<len(slots))-1
    subsets=[0]*(full+1)
    for mask in family_masks.values():
        subsets[mask]+=1
    for i in range(len(slots)):
        width=1<<i
        for start in range(width,full+1,2*width):
            for index in range(start,start+width):
                subsets[index]+=subsets[index-width]
    assert subsets[-1]==len(family_masks)
    return [subsets[-1]-subsets[full ^ mask] for mask in range(full+1)]


def checked_subset(mask, count, options, slots):
    selected=[slot for i,slot in enumerate(slots) if mask & (1<<i)]
    neighbors=set().union(*(options[slot] for slot in selected))
    assert len(neighbors)==count
    return selected


def hall_bound(options,slots,background):
    counts=subset_union_counts(options,slots)
    mask_aux=sum(1<<i for i,(_,role) in enumerate(slots) if role=='auxiliary')
    pure_aux_failure=[]
    best=None
    for mask in range(1,len(counts)):
        number_aux=(mask&mask_aux).bit_count()
        number_roles=mask.bit_count()-number_aux
        available=counts[mask]-background*number_aux
        if not number_roles:
            if available<0:
                pure_aux_failure.append((available,mask))
            continue
        bound=available//number_roles
        if best is None or (bound,available,mask)<best:
            best=bound,available,mask
    assert best is not None
    if pure_aux_failure:
        _,mask=min(pure_aux_failure)
        selected=checked_subset(mask,counts[mask],options,slots)
        assert counts[mask]<len(selected)*background
        return None,{
            'slot_subsets_checked':len(counts)-1,'pure_auxiliary_hall_obstruction':True,
            'binding_slot_subset':selected,'binding_family_union_size':counts[mask],
            'binding_auxiliary_demand':len(selected)*background,'binding_role_slot_count':0,
        },counts
    bound,_,mask=best
    selected=checked_subset(mask,counts[mask],options,slots)
    role_slots=sum(role!='auxiliary' for _,role in selected)
    aux_demand=background*(len(selected)-role_slots)
    assert counts[mask] >= aux_demand + role_slots*bound
    assert counts[mask] < aux_demand + role_slots*(bound+1)
    return bound,{
        'slot_subsets_checked':len(counts)-1,'pure_auxiliary_hall_obstruction':False,
        'binding_slot_subset':selected,'binding_family_union_size':counts[mask],
        'binding_auxiliary_demand':aux_demand,'binding_role_slot_count':role_slots,
    },counts


def flow_assignment(options,slots,role_count,background):
    graph=nx.DiGraph()
    start,sink='start','sink'
    graph.add_nodes_from((start,sink))
    for slot in slots:
        capacity=background if slot[1]=='auxiliary' else role_count
        graph.add_edge(slot,sink,capacity=capacity)
        for family in sorted(options[slot]):
            node=('family',family)
            graph.add_edge(start,node,capacity=1)
            graph.add_edge(node,slot,capacity=1)
    value, paths=nx.maximum_flow(graph,start,sink,flow_func=nx.algorithms.flow.shortest_augmenting_path)
    assignment={slot:[] for slot in slots}
    for node,outgoing in paths.items():
        if not isinstance(node,tuple) or node[0]!='family':
            continue
        for slot,weight in outgoing.items():
            if weight:
                assert weight==1
                assignment[slot].append(node[1])
    for slot in slots:
        assignment[slot].sort()
    return value,assignment


def check_witness(assignment,options,slots,role_count,background,blocks,digest):
    used=set()
    roles, banks={},{}
    for slot in slots:
        assigned=assignment[slot]
        assert len(assigned)==len(set(assigned))==(background if slot[1]=='auxiliary' else role_count)
        assert set(assigned)<=options[slot] and not (used&set(assigned))
        used.update(assigned)
    for block in blocks:
        pairs=list(zip(assignment[block,'target'],assignment[block,'sham'],strict=True))
        assert len(pairs)==role_count and all(a!=b for a,b in pairs)
        roles[block]=pairs
        banks[block]=assignment[block,'auxiliary']
    return {
        'role_pairs_by_block':{block:len(roles[block]) for block in blocks},
        'stable_auxiliary_families_by_block':{block:len(banks[block]) for block in blocks},
        'distinct_global_role_and_auxiliary_family_count':len(used),
        'aggregate_role_pair_witness_count':len(blocks)*role_count,
        'maximum_single_block_role_share':1/len(blocks) if role_count else None,
        'maximum_minus_minimum_block_role_count':0,
        'role_groups_assignment_commitment_sha256':digest(roles),
        'auxiliary_groups_assignment_commitment_sha256':digest(banks),
        'independent_max_flow_membership_uniqueness_and_slot_demands_verified':True,
    }


def role_supply_upper_bound(options,slots,blocks,block_counts,background):
    eligible=set().union(*(options[slot] for slot in slots if slot[1]!='auxiliary'))
    all_families=set().union(*(options[slot] for slot in slots))
    # Reserve banks as cheaply as possible in terms of their consumption of
    # role-eligible families. Remaining role-eligible families give an upper
    # bound without assuming that all can satisfy target/sham balance.
    graph=nx.DiGraph()
    start='start'
    graph.add_node(start,demand=-background*len(blocks))
    for block in blocks:
        slot=(block,'auxiliary')
        graph.add_node(slot,demand=background)
        for family in sorted(options[slot]):
            node=('family',family)
            graph.add_edge(start,node,capacity=1,weight=int(family in eligible))
            graph.add_edge(node,slot,capacity=1,weight=0)
    spent,flow=nx.network_simplex(graph)
    selected={node[1] for node,assigned in flow[start].items() if assigned}
    assert len(selected)==background*len(blocks) and len(selected&eligible)==spent
    local=sum(c['local_exact_role_ceiling_before_auxiliary_assignment'] for c in block_counts.values())
    return {
        'sum_local_exact_role_ceilings_ignoring_shared_families':local,
        'distinct_globally_available_role_families':len(eligible),
        'distinct_globally_available_role_or_auxiliary_families':len(all_families),
        'all_auxiliary_banks_minimum_consumption_of_role_eligible_families':spent,
        'global_aggregate_role_case_upper_bound_under_fixed_banks':min(local,(len(eligible)-spent)//2),
        'global_aggregate_role_optimum_computed':False,
    }


def qualify():
    plan=pinned(ROOT/'plan.json',PLAN_PIN)
    ledger=transport(plan)
    print('Verified exact SHA-256 and length for every selected signed object, including all sixteen new indexes.',flush=True)
    prior=dependency(plan)
    import audit_main as parser
    index,old_fit,old_eval,exclusion=source_protection(plan,prior)
    catalogs=Catalogs(plan,index,parser)
    group=catalogs.index.components.find
    fit_dev={group(family) for family in old_fit}
    eval_roles={group(family) for family in old_eval}
    exclusion.update(combined_fit_development_groups_after_recoalescing=len(fit_dev),
                     registered_evaluation_role_groups_after_recoalescing=len(eval_roles),
                     recoalesced_protected_observation_and_old_evaluation_role_overlap=len(fit_dev&eval_roles))
    options,block_counts={},{}
    blocks=plan['fixed_blocks_in_capture_order']
    for block in blocks:
        availability,block_counts[block]=inspect_block(plan['block_signed_pins'][block],catalogs,fit_dev,eval_roles)
        options.update({(block,role):groups for role,groups in availability.items()})
        print(f'Computed source-only membership for {block}.',flush=True)
    slots=[(block,role) for block in blocks for role in ROLES]
    assert len(slots)==18
    d=plan['decision']
    goal=d['required_role_pairs_each_block']
    background=d['required_unique_background_families_each_block']
    balanced,hall,union_counts=hall_bound(options,slots,background)
    feasible=balanced is not None and balanced>=goal
    requested_slots=len(blocks)*(2*goal+background)
    goal_flow,goal_assignment=flow_assignment(options,slots,goal,background)
    assert (goal_flow==requested_slots)==feasible
    primary={
        'exact_maximum_common_role_cases_each_block_at_fixed_background':balanced,
        'hall_certificate':hall,
        'required_slot_count':requested_slots,
        'independent_max_flow_at_required_role_and_auxiliary_demands':goal_flow,
        'prespecified_source_gate_passed':feasible,
    }
    if balanced is not None:
        assert balanced>=0
        witness_flow,witness=flow_assignment(options,slots,balanced,background)
        assert witness_flow==len(blocks)*(2*balanced+background)
        primary['exact_balanced_witness']=check_witness(witness,options,slots,balanced,background,blocks,prior.digest)
        primary['aggregate_ceiling_diagnostics']=role_supply_upper_bound(options,slots,blocks,block_counts,background)
        assert primary['aggregate_ceiling_diagnostics']['global_aggregate_role_case_upper_bound_under_fixed_banks']>=len(blocks)*balanced
    if feasible:
        primary['gate_size_witness']=check_witness(goal_assignment,options,slots,goal,background,blocks,prior.digest)
        assert primary['gate_size_witness']['aggregate_role_pair_witness_count']==d['minimum_total_role_pairs']
    else:
        deficit=[]
        for mask in range(1,len(union_counts)):
            wanted=sum((background if slot[1]=='auxiliary' else goal) for i,slot in enumerate(slots) if mask & (1<<i))
            if wanted>union_counts[mask]:
                deficit.append((wanted-union_counts[mask],mask))
        missing,mask=max(deficit)
        obstruction=checked_subset(mask,union_counts[mask],options,slots)
        assert requested_slots-goal_flow==missing
        primary['deficiency_witness_at_registered_demands']={
            'slot_subset':obstruction,'eligible_family_union':union_counts[mask],
            'unavoidable_unfilled_slots':missing,
        }
    receipt={
        'protocol':plan['protocol']+'-receipt','plan_sha256':PLAN_PIN,
        'evaluation_examples_model_inputs_or_oracles_constructed':0,
        'scope':'Only parsed signed source metadata and protected fit/development observation families. No assessment of synopsis eligibility or model behavior.',
        'audit_code_sha256':file_digest(Path(__file__)),
        'acquisition_code_sha256':file_digest(ROOT/'acquire.py'),
        'transfer_ledger_sha256':file_digest(ROOT/'transfer-ledger.json'),
        'verified_catalog_index_objects':len(plan['source_index_objects_by_sha256']),
        'verified_new_catalog_index_objects':len(ledger['verified_new_index_objects']),
        'new_verified_compressed_index_bytes':ledger['signed_compressed_payload_bytes'],
        'actual_new_http_response_header_body_bytes':ledger['actual_response_header_and_body_bytes'],
        'hard_actual_new_http_response_header_body_cap_bytes':ledger['hard_actual_header_and_body_cap_bytes'],
        'slot_order':slots,'fixed_blocks_in_capture_order':blocks,
        'sid_effective_import_count':plan['sid_effective_import_count'],
        'sid_distinct_signed_publication_date_count':plan['sid_distinct_signed_publication_date_count'],
        'alternate_control_envelope_and_index_ids_disjoint_cross_block':True,
        'per_block_source_candidate_counts':block_counts,
        'source_family_protection':exclusion,
        'authoritative_exact_version_parse':{
            'distinct_packages_objects_independently_cross_parsed':len(catalogs.binary_counts),
            'distinct_signed_sources_objects_considered':len(catalogs.source_versions),
            'distinct_binary_and_source_index_pairs_used':len(catalogs.state_counts),
            'admitted_exact_source_binary_keys_across_distinct_index_pairs':sum(row['admitted_exact_source_binary_keys'] for row in catalogs.state_counts.values()),
            'visible_synopsis_or_description_fields_read_into_records':0,
        },
        'qualification':primary,
    }
    write_json(ROOT/'aggregate-receipt.json',receipt)
    print(json.dumps(receipt,indent=2,sort_keys=True))


def fixture():
    # Compare all subset-neighbor sums with set union, and Hall maxima with flow.
    import random
    generator=random.Random(81)
    slots=[(b,r) for b in ('A','B') for r in ROLES]
    checks=0
    for _ in range(128):
        availability={s:{str(i) for i in range(18) if generator.random()<.4} for s in slots}
        for b in ('A','B'):
            availability[b,'sham']|=availability[b,'target']
        background=generator.randint(0,8)
        bound,_,unions=hall_bound(availability,slots,background)
        for mask in range(1,1<<len(slots)):
            checked_subset(mask,unions[mask],availability,slots)
            checks+=1
        for role_count in range(6):
            wanted=len(slots)//3*(2*role_count+background)
            value,_=flow_assignment(availability,slots,role_count,background)
            assert (value==wanted)==(bound is not None and role_count<=bound)
    print(f'{checks:,} explicit subset comparisons and 768 independent network-flow fixtures passed.')


if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser()
    cli.add_argument('--fixture',action='store_true')
    if cli.parse_args().fixture:
        fixture()
    else:
        qualify()
