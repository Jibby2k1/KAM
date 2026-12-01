"""Count bounded MDN development alias capacity without opening any evaluation data."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent/'kam-dec01-public.qux912'
ARCHIVES = ROOT.parent/'kam-bcd-expansion/archives'
OFFICIAL_SCHEMA = ROOT.parent/'kam-bcd-feasibility/public.schema.md'
PLAN_SHA = 'b02204008ad57d4b8b6ee9671c87a313fc17140cb0a8f9019df8ea9d03d9c246'
LANES = 'explicit_alternative_name', 'explicit_or_prefix'


def pin(path, wanted):
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == wanted, path.name
    return raw


def inventory(published, basic, metadata, grouping):
    queue = [(published[key],(key,)) for key in basic.NAMESPACES if key in published]
    aliases = {lane: defaultdict(lambda: defaultdict(set)) for lane in LANES}
    features = set()
    while queue:
        node, path = queue.pop()
        support = node.get('__compat')
        if isinstance(support,dict):
            features.add(path)
            label = basic.owner((*path,'chrome'))
            grouping.root(label)
            for attribute in metadata.attributes(support):
                grouping.attach(label,attribute)
            for browser, assertions in support.get('support',{}).items():
                for statement in assertions if isinstance(assertions,list) else [assertions]:
                    if not isinstance(statement,dict):
                        continue
                    literal = statement.get('alternative_name')
                    prefix = statement.get('prefix')
                    assert not (literal and prefix)
                    if not literal and not prefix:
                        continue
                    assert isinstance(literal or prefix,str)
                    spelling = literal if literal else prefix+path[-1]
                    scoped = (path[0],browser,spelling)
                    wire = json.dumps(statement,ensure_ascii=True,sort_keys=True,separators=(',',':')).encode('ascii')
                    fingerprint = sha256(wire).digest()
                    aliases['explicit_or_prefix'][scoped][path].add(fingerprint)
                    if literal:
                        aliases['explicit_alternative_name'][scoped][path].add(fingerprint)
        queue.extend((child,(*path,key)) for key,child in node.items() if key!='__compat' and isinstance(child,dict))
    return aliases,features


def events(left,right,grouping,basic,lane):
    before,features_before = left
    after,features_after = right
    before=before[lane]
    after=after[lane]
    pairs,exact_pairs=set(),set()
    stats=Counter()
    cue_count=set()
    for alias in before.keys()|after.keys():
        x=before.get(alias,{})
        y=after.get(alias,{})
        if x==y:
            continue
        stats['alias_statement_set_changes']+=1
        owner_set=set(x)|set(y)
        groups={grouping.root(basic.owner((*path,'chrome'))) for path in owner_set}
        if len(groups)<2:
            continue
        stats['changed_alias_rows_with_two_distinct_corrected_families']+=1
        cue_count.add(alias)
        candidates=set(combinations(sorted(groups),2))
        pairs.update(candidates)
        xpaths,ypaths=set(x),set(y)
        if {len(xpaths),len(ypaths)}=={1,2} and (xpaths<ypaths or ypaths<xpaths):
            stats['literal_owner_set_singleton_pair_changes']+=1
            if owner_set<=features_before and owner_set<=features_after:
                stats['literal_owner_set_singleton_pair_changes_fixed_role_paths']+=1
                exact_pairs.update(candidates)
    assert stats['changed_alias_rows_with_two_distinct_corrected_families']==len(cue_count)
    return tuple(stats[k] for k in ('alias_statement_set_changes','changed_alias_rows_with_two_distinct_corrected_families',
                                     'literal_owner_set_singleton_pair_changes','literal_owner_set_singleton_pair_changes_fixed_role_paths')),pairs,exact_pairs,cue_count


def independent_ceiling(pairs):
    grouped = {}

    def get(group):
        grouped.setdefault(group,group)
        while grouped[group]!=group:
            group=grouped[group]
        return group

    for a,b in sorted(pairs):
        left,right=sorted((get(a),get(b)))
        grouped[right]=left
    sizes=Counter(get(group) for group in grouped)
    assert sum(sizes.values())==len(grouped)
    return {'distinct_candidate_source_families':len(grouped),'group_pair_supergraph_edges':len(pairs),
            'component_sizes':sorted(sizes.values(),reverse=True),'component_cardinality_upper_bound':sum(v//2 for v in sizes.values())}


def summarize(rows):
    labels=('alias_statement_set_changes','changed_alias_rows_with_two_distinct_corrected_families',
            'literal_owner_set_singleton_pair_changes','literal_owner_set_singleton_pair_changes_fixed_role_paths')
    all_pairs=set.union(*(row[1] for row in rows))
    all_exact=set.union(*(row[2] for row in rows))
    exact_cues=set.union(*(row[3] for row in rows))
    aggregate=independent_ceiling(all_pairs)
    aggregate['distinct_typed_cues_with_possible_change_and_two_families']=len(exact_cues)
    aggregate['independent_cue_and_family_upper_bound']=min(aggregate['component_cardinality_upper_bound'],len(exact_cues))
    per_edge=[]
    for counts,pairs,exact,_ in rows:
        detail=dict(zip(labels,counts))
        detail['optimistic_per_edge_family_ceiling']=independent_ceiling(pairs)['component_cardinality_upper_bound']
        per_edge.append(detail)
    disjoint=[]
    for a,b in combinations(range(len(rows)),2):
        if b-a<2:
            continue
        broad, cues = rows[a][1]|rows[b][1], rows[a][3]|rows[b][3]
        cap=min(independent_ceiling(broad)['component_cardinality_upper_bound'],len(cues))
        disjoint.append((cap, min(per_edge[a]['optimistic_per_edge_family_ceiling'],
                                 per_edge[b]['optimistic_per_edge_family_ceiling']),a+1,b+1))
    best=max(disjoint)
    max_min=max(value[1] for value in disjoint)
    return {'per_adjacent_block':per_edge,'across_development':aggregate,
            'literal_singleton_pair_fixed_role_paths_family_ceiling':independent_ceiling(all_exact),
            'highest_optimistic_upper_bound_across_any_capture_disjoint_pair':best[0],
            'largest_optimistic_per_block_minimum_across_disjoint_pairs':max_min,
            'source_capacity_proven_insufficient':best[0]<24 or max_min<12}


def main():
    plan=json.loads(pin(ROOT/'plan.json',PLAN_SHA))
    sources=REPO/'scripts/replay_inputs/bcd_revision_expansion'
    path=REPO/'results/general_benchmarks_evidence_loss/ld-bcd-revision-expansion-plan.json'
    expansion=json.loads(pin(path,plan['archive_plan_sha256']))
    schema=pin(OFFICIAL_SCHEMA,plan['official_schema_sha256'])
    assert b'#### `alternative_name`' in schema and b'#### `prefix`' in schema
    pin(sources/'basic_qualification.py',plan['existing_package_integrity_parser_sha256'])
    pin(sources/'metadata_qualification.py',plan['existing_metadata_grouping_sha256'])
    sys.path.insert(0,str(sources))
    import basic_qualification as basic
    import metadata_qualification as metadata
    developer=expansion['sources']['development']
    assert len(developer)==plan['development_release_count']==32
    collections, pins=[],[]
    grouping=metadata.Components()
    for release in developer:
        catalog,lineage=basic.source_catalog(ARCHIVES,release)
        pins.append(lineage)
        collections.append(inventory(catalog,basic,metadata,grouping))
    assert len({pin['tarball_sha256'] for pin in pins})==32
    result={}
    for lane in LANES:
        result[lane]=summarize([events(a,b,grouping,basic,lane) for a,b in zip(collections,collections[1:])])
    receipt={'protocol':plan['protocol']+'-receipt','plan_sha256':PLAN_SHA,
             'audit_code_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
             'development_only_packages_verified':32,'adjacent_publication_blocks':31,
             'package_lineage_sha256':sha256(json.dumps(pins,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
             'no_transfer_bytes_and_no_heldout_sources_opened':True,
             'scope':'Optimistic published typed-alias source inventory under exact browser and namespace qualifiers. Active browser-version, source commit, and semantic fit not established.',
             'source_capacity_bounds':result}
    with (ROOT/'aggregate-receipt.json').open('x') as out:
        out.write(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    for lane,observed in result.items():
        print(lane, {k:v for k,v in observed.items() if k!='per_adjacent_block'})


if __name__=='__main__':
    main()
