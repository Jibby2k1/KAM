"""Count where the five newly shared fit/development components affect old inputs."""
from collections import Counter
import gzip
import inspect
import json
from pathlib import Path

from acquire import PLAN_PIN, file_digest, write_json
from qualify import REPLAY
import verify_phase_protection as phase_check

PHASE_REJOIN_PIN = '00d128c91f849bb55e4946b1f5fcf3cc1e182682f437e44f38eae50e6c2b075b'
TYPES = ('query_target', 'alternate_control', 'sham_donor', 'auxiliary_prefill', 'visible_suffix')
DIRECT = frozenset(TYPES[:3])
BACKGROUND = frozenset(TYPES[3:])


def count_phase(phase, overlap, already_recoalesced_index, schedule, material, digest):
    find = already_recoalesced_index.components.find
    group = schedule[phase]
    captures = {digest((phase, left, right)): left for left, right in zip(group, group[1:])}
    path = REPLAY/'fit-development'/f'{phase}-inputs.jsonl.gz'
    commit = material['cohorts'][phase]
    assert file_digest(path) == commit['input_receipt_sha256']
    counts = Counter()
    affected_groups = {kind: set() for kind in TYPES}
    affected_blocks, clean_blocks, all_blocks = set(), set(), set()
    group_class = {name:set() for name in overlap}
    with gzip.open(path,'rb') as stream:
        for line in stream:
            row = json.loads(line)
            block = row['publication_block_id']
            all_blocks.add(block)
            source = already_recoalesced_index.opaque_state(captures[block])

            def canonical(fields):
                package, codename, component, arch, field = fields
                assert (component, arch, field) == ('main','amd64','Version')
                return package,codename,arch

            query = canonical(row['common_query'])
            control = canonical(row['view_intervention']['no_op'][1])
            sham = canonical(row['view_intervention']['sham'][1])
            assert query[1] == sham[1] == 'sid' and control[1] == 'trixie'
            primary_keys = {query,control,sham}
            assert len(primary_keys) == 3
            prefill = {canonical(key) for key,_ in row['common_prefill']}
            suffix = {canonical(key) for key,_ in row['common_suffix']}
            assert len(prefill) == 99 and len(suffix) == 32 and primary_keys <= prefill and not prefill&suffix
            role_keys = {'query_target':{query}, 'alternate_control':{control}, 'sham_donor':{sham},
                         'auxiliary_prefill':prefill-primary_keys, 'visible_suffix':suffix}
            counts['original_cases'] += 1
            hits = set()
            for kind in TYPES:
                groups = {find(source[key][1]) for key in role_keys[kind]}
                found = groups & overlap
                if found:
                    hits.add(kind)
                    counts[f'{kind}_affected_cases'] += 1
                    affected_groups[kind].update(found)
                    for shared in found:
                        group_class[shared].add(kind)
            if hits:
                counts['affected_cases_any_role'] += 1
                affected_blocks.add(block)
                if hits & DIRECT:
                    counts['affected_cases_any_direct_role'] += 1
                else:
                    counts['affected_cases_background_only'] += 1
                if hits & BACKGROUND:
                    counts['affected_cases_any_background'] += 1
            else:
                counts['clean_cases_under_updated_grouping'] += 1
                clean_blocks.add(block)
    assert counts['original_cases'] == commit['cases'] and len(all_blocks) == commit['publication_blocks']
    assert counts['affected_cases_any_role'] + counts['clean_cases_under_updated_grouping'] == counts['original_cases']
    assert counts['affected_cases_any_direct_role'] + counts['affected_cases_background_only'] == counts['affected_cases_any_role']
    assert all(group_class[name] for name in overlap)
    complete = {f'{kind}_affected_cases':counts[f'{kind}_affected_cases'] for kind in TYPES}
    complete.update(counts)
    complete.update({name:counts[name] for name in ('affected_cases_any_direct_role','affected_cases_background_only',
                                                      'affected_cases_any_background','clean_cases_under_updated_grouping')})
    complete.update(original_publication_blocks=len(all_blocks),
                    publication_blocks_with_any_affected_cases=len(affected_blocks),
                    publication_blocks_with_any_clean_cases=len(clean_blocks),
                    distinct_overlap_groups_by_role={kind:len(values) for kind,values in affected_groups.items()},
                    distinct_overlap_groups_with_any_direct_role=sum(bool(roles&DIRECT) for roles in group_class.values()),
                    distinct_overlap_groups_used_only_in_background=sum(not roles&DIRECT for roles in group_class.values()))
    return complete, group_class


def measure(root, sealed_rejoin, indexes, overlap, schedule, material, digest):
    rejoin=root/'protected-phase-rejoin.json'
    assert file_digest(rejoin)==PHASE_REJOIN_PIN and json.loads(rejoin.read_bytes())==sealed_rejoin
    assert len(overlap)==sealed_rejoin['fit_development_internal_overlap_under_updated_grouping']==5
    output, visibility = {}, {}
    for phase in ('fit','development'):
        output[phase], visibility[phase] = count_phase(phase,overlap,indexes,schedule,material,digest)
    both_direct=sum(bool(visibility['fit'][group]&DIRECT and visibility['development'][group]&DIRECT) for group in overlap)
    dev_direct=sum(bool(visibility['development'][group]&DIRECT) for group in overlap)
    summary={
        'protocol':'kam-ld-debian-six-joint-source-protected-comparison-impact-v1',
        'plan_sha256':PLAN_PIN,'protected_phase_rejoin_sha256':PHASE_REJOIN_PIN,
        'audit_code_sha256':file_digest(Path(__file__)),
        'scope':'Old fit/development writer and query address scopes only. No conditional oracle values, held-out rows, or natural model predictions opened.',
        'all_changed_components_scope_count':len(overlap),
        'overlap_groups_with_direct_comparison_role_in_both_phases':both_direct,
        'overlap_groups_with_direct_comparison_role_in_development':dev_direct,
        'fit_development_affected_comparison_counts':output,
        'row_only_development_purge_if_prior_fit_is_preserved':{
            'retained_development_cases':output['development']['clean_cases_under_updated_grouping'],
            'retained_development_blocks':output['development']['publication_blocks_with_any_clean_cases'],
            'purged_development_cases':output['development']['affected_cases_any_role'],
        },
        'historical_scope_and_scores_changed':False,
    }
    write_json(root/'protected-comparison-impact.json',summary)
    print(json.dumps(summary,indent=2,sort_keys=True))


def main():
    archived=Path(phase_check.__file__)
    assert file_digest(archived)=='ea2edf09907cd683d9da9f9b06773a215ac73c9d732fea0630263749d8df076c'
    replay=inspect.getsource(phase_check.main)
    target="    write_json(ROOT/'protected-phase-rejoin.json',output)\n    print(output)"
    assert replay.count(target)==1
    namespace=dict(phase_check.main.__globals__,measure=measure)
    invoke='    measure(ROOT, output, indexes, overlap, schedule, material, prior.digest)'
    exec(compile(replay.replace(target,invoke),'<protected-comparison-impact>','exec'),namespace)
    namespace['main']()


if __name__=='__main__':
    main()
