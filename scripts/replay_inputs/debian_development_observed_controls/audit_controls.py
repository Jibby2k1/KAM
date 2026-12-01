"""Count natural source control availability on the fixed Debian development catalogs."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import inspect
from itertools import combinations
import json
from pathlib import Path
import sys
import unicodedata

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent/'kam-dec01-public.qux912'
ORIGINAL=ROOT.parent/'kam-debian-public-main-replay-01'
REGISTERED_CACHE=ROOT.parent/'kam-debian-main-expansion'
IDENTITY=ROOT.parent/'kam-debian-six-joint-source'
PLAN_SHA='a37534d5a166ac0a4e3846a0990bc9a205f3d7e0dca69a7513ebcf19e43bd56f'
CLASSES=('native_duplicate_wording','native_bare_alias_conflict','native_exact_address_absence')


@dataclass(frozen=True)
class Candidate:
    cue: tuple[str,...]
    owners: tuple[str,...]
    families: tuple[str,...]
    common_store: bool=False
    version_edit: bool=False
    present_later: bool=False


def path_sha(path):
    with path.open('rb') as file:
        from hashlib import file_digest
        return file_digest(file,'sha256').hexdigest()


def pinned(path,pin):
    assert path_sha(path)==pin, path.name
    return json.loads(path.read_bytes())


def private_commitment(value):
    wire=json.dumps(value,ensure_ascii=True,sort_keys=True,separators=(',',':')).encode('ascii')
    return sha256(wire).hexdigest()


def module_file(name,path,pin):
    assert path_sha(path)==pin
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def family_run(plan, action):
    # Replay precisely the already-authorized identity pipeline. Its data access is
    # signed Source-only for non-development dates and the old fit/dev input seal.
    sys.path.insert(0,str(IDENTITY))
    original=module_file('independent_protected_phase_rejoin',IDENTITY/'verify_phase_protection.py',plan['phase_rejoin_code_sha256'])
    text=inspect.getsource(original.main)
    start="    write_json(ROOT/'protected-phase-rejoin.json',output)\n    print(output)"
    assert text.count(start)==1
    space=dict(original.main.__globals__, finish=action)
    exec(compile(text.replace(start,'    finish(output, indexes, after, overlap, prior)'),'<identity-only-development-hook>','exec'),space)
    space['main']()


def load_catalogs(plan):
    original_dir=REPO/'scripts/replay_inputs/debian_ambiguity_absence'
    source=module_file('registered_development_catalog_parser',original_dir/'audit.py',plan['prior_catalog_parser_sha256'])
    protocol=pinned(original_dir/'protocol.json',plan['prior_catalog_protocol_sha256'])
    pilot=REPO/'scripts/replay_inputs/debian_snapshot_audit/archive/pilot/audit.py'
    assert path_sha(ORIGINAL/'pilot/audit.py')==protocol['coalescing_source_sha256']
    grouping,exact_source,_=source.import_selected(pilot,protocol['coalescing_source_sha256'],('Components','exact_source','project_identity'))
    roster=REPO/'scripts/replay_inputs/debian_synopsis_roster/roster_synopsis.py'
    lex,subsequence=source.import_selected(roster,protocol['prior_normalization_source_sha256'],('lexical_tokens','subsequence'),('WORDS',))
    days,releases,objects=source.authenticated_layout(REGISTERED_CACHE,REPO,protocol)
    assert list(days)==plan['requested_development_imports'] and len(objects)==14
    dev_grouping=grouping()
    data=source.load_catalogs(days,releases,objects,dev_grouping,exact_source,lex)
    return days,releases,data,dev_grouping,lex,subsequence,source,len(objects)


def make_candidate(cue, owners, admitted, find, **criteria):
    packages=tuple(sorted(owners))
    families=tuple(sorted({find(owner.source) for owner in admitted}))
    if len(families)!=len(packages):
        return None
    return Candidate(cue,packages,families,**criteria)


def observed_roles(cue, narrow, broad, narrow_members, broad_members, lane, lex, subsequence, find):
    if len(narrow_members)!=1 or len(broad_members)!=2 or not narrow_members < broad_members:
        return None
    if not narrow_members <= narrow.typed.keys() or not broad_members <= broad.typed.keys():
        return None
    # Exact associated package spellings cannot be ambiguously typed at a date.
    if not (broad_members & narrow.actual_names) <= narrow.typed.keys():
        return None
    cross={p for p in broad_members if p in narrow.typed}
    if any(narrow.typed[p].source!=broad.typed[p].source for p in cross):
        return None
    common=cross==broad_members
    before=[narrow.typed[p] for p in sorted(cross)]
    after=[broad.typed[p] for p in sorted(broad_members)]
    versions={value.casefold() for owner in (*before,*after) for value in (owner.version,owner.source_version)}
    names=broad_members|{owner.source for owner in (*before,*after)}
    if len({owner.version for owner in after})!=2:
        return None
    actual_edit=common and len({owner.version for owner in before})==2 and any(
        narrow.typed[p].version!=broad.typed[p].version for p in broad_members)
    if lane==CLASSES[0]:
        anchor=next(iter(narrow_members))
        if narrow.typed[anchor].synopsis!=broad.typed[anchor].synopsis or len(cue)<4:
            return None
        wording=[owner.synopsis for owner in after]+[narrow.typed[anchor].synopsis]
        literals=[unicodedata.normalize('NFKC',text.decode('utf-8')).casefold() for text in wording]
        if any(value in t for t in literals for value in versions):
            return None
        if any(subsequence(cue,lex(name.encode('ascii'))) for name in names):
            return None
        normal=cue
    else:
        if cue in narrow.any_names or cue in broad.any_names:
            return None
        if any(name in cue for name in names) or any(value in cue for value in versions):
            return None
        if narrow.literal_providers.get(cue)!=narrow_members or broad.literal_providers.get(cue)!=broad_members:
            return None
        normal=lex(cue.encode('ascii'))
    return make_candidate(normal,broad_members,after,find,common_store=common,version_edit=actual_edit)


def temporal_block(left,right,lex,subsequence,find):
    result={lane:[] for lane in CLASSES}
    for lane,property_name in ((CLASSES[0],'synopsis'),(CLASSES[1],'providers')):
        for narrow,broad in ((left,right),(right,left)):
            one,other=getattr(narrow,property_name),getattr(broad,property_name)
            for cue in one.keys() & other.keys():
                row=observed_roles(cue,narrow,broad,one[cue],other[cue],lane,lex,subsequence,find)
                if row is not None:
                    result[lane].append(row)
    for present,absent,is_late in ((left,right,False),(right,left,True)):
        excluded=absent.any_names|absent.any_arch_provides
        for name in present.typed.keys()-excluded:
            row=make_candidate(lex(name.encode('ascii')),{name},(present.typed[name],),find,present_later=is_late)
            assert row is not None
            result[CLASSES[2]].append(row)
    return result


def still_membership(primary,control,lex,subsequence,find):
    result={name:[] for name in ('wording_one','wording_two','alias_one','alias_two','address_positive','address_strict_absence')}
    for catalog_name,inventory in (('wording',primary.synopsis),('alias',primary.providers)):
        for cue,owners in inventory.items():
            if len(owners) not in (1,2) or not owners <= primary.typed.keys():
                continue
            typed=[primary.typed[p] for p in sorted(owners)]
            names=owners|{r.source for r in typed}
            versions={value.casefold() for owner in typed for value in (owner.version,owner.source_version)}
            if catalog_name=='wording':
                if len(cue)<4 or any(subsequence(cue,lex(name.encode('ascii'))) for name in names):
                    continue
                words=[unicodedata.normalize('NFKC',r.synopsis.decode('utf-8')).casefold() for r in typed]
                if any(value in description for value in versions for description in words):
                    continue
                normal=cue
            else:
                if cue in primary.any_names or primary.literal_providers.get(cue)!=owners:
                    continue
                if any(value in cue for value in names|versions):
                    continue
                normal=lex(cue.encode('ascii'))
            node=make_candidate(normal,owners,typed,find)
            if node is not None:
                result[catalog_name+('_one' if len(owners)==1 else '_two')].append(node)
    published=control.any_names|control.any_arch_provides
    for name,typed in primary.typed.items():
        if name in control.typed and find(typed.source)==find(control.typed[name].source):
            lane='address_positive'
        elif name not in published:
            lane='address_strict_absence'
        else:
            continue
        result[lane].append(make_candidate(lex(name.encode('ascii')),{name},(typed,),find))
    return result


def exact_role_cap(rows,cardinality,certify):
    families={family for row in rows for family in row.families}
    assert all(len(row.families)==cardinality for row in rows)
    cues=len({row.cue for row in rows})
    if cardinality==1:
        exact=len(families)
    else:
        pairs={row.families for row in rows}
        best,proof=certify(pairs)
        assert len(best)==proof['exact_optimum'] and proof['integer_vertex_odd_set_dual_verified']
        exact=len(best)
    return {'source_class_rows':len(rows),'distinct_normalized_cues':cues,'distinct_direct_role_families':len(families),
            'exact_family_only_packing_capacity':exact,'upper_bound_with_cue_and_package_constraints':min(exact,cues)}


def deterministic_witness(cells,quota):
    degrees=Counter(family for rows in cells.values() for row in rows for family in row.families)
    sequence=sorted(cells,key=lambda cell:(len(cells[cell]),cell))
    choices={cell:iter(sorted(cells[cell],key=lambda row:(sum(degrees[f] for f in row.families),
              private_commitment([row.cue,row.owners]),row.cue,row.owners))) for cell in sequence}
    selected=defaultdict(list)
    used_cue, used_address, used_group=set(),set(),set()
    for _ in range(quota):
        for cell in sequence:
            for node in choices[cell]:
                if node.cue not in used_cue and not used_address.intersection(node.owners) and not used_group.intersection(node.families):
                    selected[cell].append(node)
                    used_cue.add(node.cue)
                    used_address.update(node.owners)
                    used_group.update(node.families)
                    break
    witness=[(cell,row) for cell in sequence for row in selected[cell]]
    assert len(witness)==len(used_cue)
    assert sum(len(row.owners) for _,row in witness)==len(used_address)
    assert sum(len(row.families) for _,row in witness)==len(used_group)
    return {'counts_by_cell':{'/'.join(str(part) for part in cell):len(selected[cell]) for cell in sequence},
            'total_independent_source_rows':len(witness),'unique_direct_source_role_families':len(used_group),
            'each_required_cell_filled':all(len(selected[cell])==quota for cell in sequence),
            'witness_commitment_sha256':private_commitment([(cell,row.cue,row.owners,row.families) for cell,row in witness])}


def scope_panels(blocks,certify):
    out={}
    for lane in CLASSES:
        cardinality=1 if lane==CLASSES[2] else 2
        local=[exact_role_cap(block[lane],cardinality,certify) for block in blocks]
        combined=[row for block in blocks for row in block[lane]]
        record={'each_block':local,'across_four_blocks_without_capture_independence_credit':exact_role_cap(combined,cardinality,certify)}
        if lane==CLASSES[2]:
            record['typed_address_gain_by_block']=[sum(row.present_later for row in block[lane]) for block in blocks]
            record['typed_address_loss_by_block']=[sum(not row.present_later for row in block[lane]) for block in blocks]
        else:
            record['common_fixed_address_store_by_block']=[exact_role_cap([r for r in block[lane] if r.common_store],2,certify) for block in blocks]
            record['common_store_and_genuine_version_edit_by_block']=[exact_role_cap([r for r in block[lane] if r.version_edit],2,certify) for block in blocks]
            record['common_fixed_address_store_all_four_bound']=exact_role_cap([r for r in combined if r.common_store],2,certify)
        out[lane]=record
    pairs=[]
    for a,b in ((0,2),(0,3),(1,3)):
        cell={(n+1,lane):blocks[n][lane] for n in (a,b) for lane in CLASSES}
        pair={}
        for lane in CLASSES:
            cardinality=1 if lane==CLASSES[2] else 2
            left,right=cell[a+1,lane],cell[b+1,lane]
            joint=exact_role_cap(left+right,cardinality,certify)
            if lane!=CLASSES[2]:
                common_a=[r for r in left if r.common_store]
                common_b=[r for r in right if r.common_store]
                joint['common_store_family_only_capacity']=exact_role_cap(common_a+common_b,2,certify)['exact_family_only_packing_capacity']
            pair[lane]=joint
        lower=deterministic_witness(cell,12)
        disproved=any(int(out[lane]['each_block'][n]['upper_bound_with_cue_and_package_constraints'])<12
                      for n in (a,b) for lane in CLASSES) or any(
                          role['upper_bound_with_cue_and_package_constraints']<24 for role in pair.values())
        assert not (disproved and lower['each_required_cell_filled'])
        pairs.append({'disjoint_blocks':[a+1,b+1],'class_capacities':pair,'independent_joint_witness':lower,
                      'registered_capacity_proven_impossible':disproved})
    return {'class_availability':out,'capture_disjoint_pairs':pairs,
            'joint_temporal_controls_gate_verified':any(p['independent_joint_witness']['each_required_cell_filled'] for p in pairs),
            'joint_temporal_controls_gate_disproven':all(p['registered_capacity_proven_impossible'] for p in pairs)}


def old_bounds(plan):
    name='ld-debian-ambiguity-absence-development-summary.json'
    earlier=pinned(REPO/'results/general_benchmarks_evidence_loss'/name,plan['prior_all_record_strict_receipt_sha256'])
    assert earlier['development_only'] and earlier['fit_or_evaluation_indexes_opened']==0 and earlier['selected_index_files_digest_verified']==14
    drop=earlier['witness']['all_disjoint_capture_pairs']
    upper={key:max(row['per_class_group_count_upper_bound_across_pair'][key] for row in drop)
           for key in ('duplicate_synopsis','provides_collision','alternate_typed_absence')}
    assert upper=={'duplicate_synopsis':21,'provides_collision':11,'alternate_typed_absence':126}
    return {'source_scan_already_used_all_available_development_records':True,'exact_manifest_replayed_for_new_membership_estimand':True,
            'best_certified_group_count_ceilings_across_two_capture_disjoint_blocks':upper,
            'same_rules_gate_remaining_impossible_after_union_only_family_correction_and_fit_exclusion':True,
            'monotonicity':'Extra signed identity edges merge original families. The original own-source two-family role predicate can only be invalidated; every independently selected corrected roster injects into a roster under the older finer partition.'}


def audit():
    plan=pinned(ROOT/'plan.json',PLAN_SHA)
    rejoin=pinned(IDENTITY/'protected-phase-rejoin.json',plan['expanded_identity_phase_rejoin_sha256'])
    days,releases,catalogs,old_group,lex,subsequence,_,num_objects=load_catalogs(plan)
    print('Verified and parsed the fixed signed development catalogs.',flush=True)

    def finish(identity,indexes,phase,overlap,prior):
        assert identity==rejoin and len(phase['fit'])==4526 and len(overlap)==5
        assert overlap <= phase['fit']
        find=indexes.components.find
        check={source for catalog in catalogs.values() for source,_ in catalog.source_keys}
        groups=defaultdict(set)
        for source in check:
            groups[old_group.find(source)].add(find(source))
        assert all(len(group)==1 for group in groups.values())
        print('Verified the corrected graph coarsens the original development partition and excludes old fit.',flush=True)
        pairs=list(zip(days,days[1:]))
        blocks=[temporal_block(catalogs[left,'sid'],catalogs[right,'sid'],lex,subsequence,find) for left,right in pairs]
        blocked=phase['fit']
        allowed=[{lane:[r for r in rows if not blocked.intersection(r.families)] for lane,rows in block.items()} for block in blocks]
        for block in allowed:
            assert all(not blocked.intersection(r.families) for rows in block.values() for r in rows)
        no_exclusion={lane:[len(block[lane]) for block in blocks] for lane in CLASSES}
        source=scope_panels(allowed,prior.certified_matching)
        last=days[-1]
        static_unfiltered=still_membership(catalogs[last,'sid'],catalogs[last,'trixie'],lex,subsequence,find)
        static={lane:[r for r in rows if not blocked.intersection(r.families)] for lane,rows in static_unfiltered.items()}
        one_snapshot={lane:exact_role_cap(rows,2 if lane.endswith('_two') else 1,prior.certified_matching) for lane,rows in static.items()}
        witness=deterministic_witness({(lane,):rows for lane,rows in static.items()},24)
        receipt={
            'protocol':plan['protocol']+'-receipt','prospective_plan_sha256':PLAN_SHA,'audit_code_sha256':path_sha(Path(__file__)),
            'scope':'Source membership only in existing development. No held-out query, label, model output, or episode made or opened.',
            'signed_development_index_objects_verified':num_objects,'new_source_transfer_bytes':0,
            'development_imports':len(days),'inference_visible_sid_publications':len({releases[d,'sid']['signed_release_date'] for d in days}),
            'alternate_trixie_publications':len({releases[d,'trixie']['signed_release_date'] for d in days}),
            'corrected_grouping':{'partition_coarsening_verified_on_all_development_source_names':True,
                                 'corrected_observed_old_fit_families_excluded_from_every_new_source_role':len(blocked),
                                 'shared_historical_fit_development_components_included_in_exclusion':len(overlap)},
            'original_exact_temporal_rules':old_bounds(plan),
            'all_published_source_temporal_membership_rows_before_fit_exclusion_by_class_and_block':no_exclusion,
            'observed_as_of_temporal_membership_with_fit_exclusion':source,
            'single_signed_snapshot_version_free_alternative':{'five_capture_choice_ordinal':5,
                    'class_capacity':one_snapshot,'verified_joint_catalog_witness':witness,
                    'temporal_publication_independence_claimed':False},
            'heldout_queries_labels_or_episodes_opened_or_created':0,
        }
        location=ROOT/'aggregate-receipt.json'
        with location.open('x') as file:
            file.write(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
        print('Prospectively locked observed-membership aggregate saved.',flush=True)

    family_run(plan,finish)


def fixture():
    from types import SimpleNamespace as T
    def r(v,src,synopsis):
        return T(version=v,source=src,source_version=v,synopsis=synopsis)
    a='left-name'; b='right-name'; raw=b'common two owner documentation wording'
    cue=tuple(raw.decode('ascii').split())
    x1=r('99.1','family-aa',raw); x2=r('99.2','family-aa',raw)
    y1=r('129.1','family-bb',b'different wording'); y2=r('129.2','family-bb',raw)
    def c(x,y,owners,provided):
        return T(typed={a:x,b:y},actual_names={a,b},any_names={a,b},synopsis={cue:owners},
                 literal_providers={'meta-feature':provided},providers={'meta-feature':provided},any_arch_provides={'meta-feature'})
    left,right=c(x1,y1,{a},{a}),c(x2,y2,{a,b},{a,b})
    lex=lambda s:tuple(s.decode('ascii').split())
    subs=lambda cue,needle: any(cue[i:i+len(needle)]==needle for i in range(len(cue)))
    value=temporal_block(left,right,lex,subs,lambda x:x)
    assert all(len(value[lane])==1 and value[lane][0].common_store and value[lane][0].version_edit for lane in CLASSES[:2])
    assert not value[CLASSES[2]]
    assert not any(temporal_block(left,right,lex,subs,lambda x:'one').values())
    left.literal_providers={'meta-feature':set()}
    assert not temporal_block(left,right,lex,subs,lambda x:x)[CLASSES[1]]
    print('Observed membership fixture passed common-store, coalescing, literal alias, and scoped absence controls.')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fixture',action='store_true')
    if cli.parse_args().fixture:
        fixture()
    else:
        audit()
