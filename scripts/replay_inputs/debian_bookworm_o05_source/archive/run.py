"""Audit source capacity for the fixed single O05 Bookworm early-stop block."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import importlib.util
import inspect
import json
import lzma
import os
from pathlib import Path

from fetch_bookworm import ROOT, PLAN_PIN, authority, load_checked, write_json

REPLAY = ROOT.parent / 'kam-debian-public-main-replay-01'
MAIN = REPLAY / 'main'
SIX = ROOT.parent / 'kam-debian-six-alternating-source'


def bytes_sha(path):
    with path.open('rb') as stream:
        result = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def load_prior(plan):
    pins = plan['signed_cache_pins']
    entry = SIX / 'run.py'
    assert bytes_sha(entry) == pins['prior_six_edge_roles_source']
    assert bytes_sha(MAIN / 'audit_main.py') == pins['original_parser_source']
    spec = importlib.util.spec_from_file_location('six_alternating_source_authority', entry)
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    return prior


def inspect_transport(plan):
    ledger_path = ROOT / 'transfer-ledger.json'
    ledger = json.loads(ledger_path.read_bytes())
    caps = plan['transfer_policy']
    calls = ledger['actual_requests']
    pins = ledger['verified_index_objects']
    assert ledger['plan_sha256'] == PLAN_PIN and pins == plan['index_content_pins']
    assert len(calls) <= caps['requests_maximum'] and len([row for row in calls if row['method']=='GET']) == 2
    assert ledger['hard_http_response_header_and_body_cap_bytes'] == caps['hard_http_response_header_and_body_cap_bytes']
    total = sum(row['header_bytes'] + row['body_bytes'] for row in calls)
    assert total == ledger['http_response_header_and_body_bytes'] <= ledger['hard_http_response_header_and_body_cap_bytes']
    assert sum(row['body_bytes'] for row in calls) == caps['signed_body_bytes']
    assert all(row['curl_exit'] == 0 and row['header_bytes'] <= caps['per_response_header_cap_bytes'] for row in calls)
    paths = {}
    for path, pin in pins.items():
        content = ROOT / 'transport' / (pin['sha256'] + '.xz')
        assert bytes_sha(content) == pin['sha256'] and content.stat().st_size == pin['bytes']
        paths[path] = content
    return paths, ledger


def assert_sid_cache(plan, bundle, source_metadata, timeline):
    position = plan['original_registered_evaluation_edge']
    requested = timeline[position - 1:position + 1]
    assert requested == plan['original_requested_imports']
    releases = {(row['requested_import'], row['codename']): row for row in bundle['releases']}
    sid_pins = [releases[timestamp, 'sid'] for timestamp in requested]
    expected = source_metadata['fixed_sid_endpoint_metadata']
    assert [{key: row[key] for key in wanted} for row, wanted in zip(sid_pins, expected, strict=True)] == expected
    assert [row['effective_import'] for row in sid_pins] == plan['fixed_effective_archive_endpoints']
    for release in sid_pins:
        for pin in release['indexes'].values():
            file = MAIN / 'indexes' / (pin['sha256'] + '.xz')
            assert bytes_sha(file) == pin['sha256'] and file.stat().st_size == pin['bytes']
    return requested


def load_bookworm(index, paths, parser):
    sources = set()
    source_stanzas = 0
    with lzma.open(paths['main/source/Sources.xz'], 'rt', encoding='utf-8') as file:
        for row in parser.limited_paragraphs(file):
            source_stanzas += 1
            pair = row['Package'], row['Version']
            sources.add(pair)
            index.components.add(pair[0], row)
    packages = defaultdict(set)
    with lzma.open(paths['main/binary-amd64/Packages.xz'], 'rt', encoding='utf-8') as file:
        for row in parser.limited_paragraphs(file):
            if row['Architecture'] == 'amd64':
                packages[row['Package']].add((row['Version'], *parser.exact_source(row)))
    with lzma.open(paths['main/binary-amd64/Packages.xz'], 'rt', encoding='utf-8') as file:
        independent = parser.independent_versions(file.read())
    assert independent.keys() == packages.keys()
    state = {}
    counts = Counter(explicit_amd64_binary_keys=len(packages), source_stanzas=source_stanzas,
                     distinct_source_version_keys=len(sources), independently_verified_binary_version_sets=len(independent))
    for package, versions in packages.items():
        assert {version for version, _, _ in versions} == independent[package]
        if len(versions) != 1:
            counts['ambiguous_exact_version_or_source_keys_excluded'] += 1
            continue
        version, source, source_version = next(iter(versions))
        if (source, source_version) not in sources:
            counts['binary_keys_without_an_exact_source_version_excluded'] += 1
            continue
        state[package] = index.opaque(version), source
    assert counts['explicit_amd64_binary_keys'] == (
        len(state) + counts['ambiguous_exact_version_or_source_keys_excluded']
        + counts['binary_keys_without_an_exact_source_version_excluded']
    )
    counts['admitted_stable_exact_bookworm_binary_keys'] = len(state)
    return state, dict(counts)


def reproduce_prior_roles(prior, by_block, blocks, receipt):
    # Use the pinned source verbatim except for exposing its already-verified local assignment.
    public = inspect.getsource(prior.roles)
    assert public.count('    return {') == 1
    namespace = dict(prior.roles.__globals__)
    exec(compile(public.replace('    return {', '    return assigned, {'), '<pinned-role-witness-replay>', 'exec'), namespace)
    witness, aggregate = namespace['roles'](by_block, blocks)
    expected = receipt['role_capacity_and_witness']
    assert json.loads(json.dumps(aggregate, sort_keys=True)) == expected
    return witness


def source_candidates(before, after, bookworm, grouping):
    targets, donors = {}, {}
    counts = Counter()
    for key, (old, source) in before.items():
        package, code, architecture = key
        if code != 'sid' or architecture != 'amd64':
            continue
        right = after.get(key)
        if right is None or right[1] != source or right[0] == old:
            continue
        group = grouping.find(source)
        donors[key] = group
        counts['genuinely_changed_exact_sid_typed_keys'] += 1
        if package not in bookworm:
            continue
        counts['changed_sid_keys_with_admitted_exact_stable_bookworm_version'] += 1
        control, control_source = bookworm[package]
        if grouping.find(control_source) != group:
            continue
        counts['stable_bookworm_control_in_same_source_group'] += 1
        if control in {old, right[0]}:
            continue
        counts['same_group_stable_control_distinct_from_both_sid_values'] += 1
        targets[key] = group
    assert set(targets) <= set(donors)
    return targets, donors, dict(counts)


def capacity(targets, donors):
    assert targets <= donors
    remaining = sorted(targets)
    donor_only = sorted(donors - targets)
    cross_pairs = min(len(remaining), len(donor_only))
    witness = list(zip(remaining[:cross_pairs], donor_only[:cross_pairs]))
    rest = remaining[cross_pairs:]
    witness.extend(zip(rest[::2], rest[1::2]))
    used = {family for pair in witness for family in pair}
    optimum = min(len(targets), len(donors) // 2)
    assert len(witness) == optimum and len(used) == 2 * optimum
    assert all(target in targets and sham in donors and target != sham for target, sham in witness)
    return witness, used


def restricted_report(targets, donors, blocked, digest):
    target_groups = set(targets.values()) - blocked
    donor_groups = set(donors.values()) - blocked
    witness, used = capacity(target_groups, donor_groups)
    return {
        'eligible_target_addresses': sum(group in target_groups for group in targets.values()),
        'eligible_genuine_sham_addresses': sum(group in donor_groups for group in donors.values()),
        'allowable_target_families': len(target_groups),
        'allowable_genuine_sham_families': len(donor_groups),
        'exact_group_disjoint_target_sham_case_capacity': len(witness),
        'distinct_role_families_in_deterministic_witness': len(used),
        'witness_group_commitment_sha256': digest(witness),
    }, used


def stable_inventory(before, after, bookworm, group, blocked):
    stable_sid = {group(source) for key, (token, source) in before.items()
                  if key[1] == 'sid' and after.get(key) == (token, source)}
    stable_bookworm = {group(source) for _, source in bookworm.values()}
    sid, control = stable_sid - blocked, stable_bookworm - blocked
    return {
        'all_stable_sid_families': len(stable_sid),
        'all_stable_bookworm_families': len(stable_bookworm),
        'all_distinct_stable_families_either_codename': len(stable_sid | stable_bookworm),
        'allowable_stable_sid_families': len(sid),
        'allowable_stable_bookworm_families': len(control),
        'allowable_stable_families_in_both_codenames': len(sid & control),
        'allowable_distinct_stable_families_either_codename': len(sid | control),
    }


def run():
    plan = load_checked(ROOT / 'plan.json', PLAN_PIN)
    refs = authority(plan)
    paths, ledger = inspect_transport(plan)
    pins = plan['signed_cache_pins']
    prior = load_prior(plan)
    import audit_main as parser
    bundle = load_checked(MAIN / 'snapshots/signed-budget.json', pins['original_signed_index_inventory'])
    original = load_checked(MAIN / 'main-qualification.json', pins['original_main_source_receipt'])
    material = load_checked(REPLAY / 'fit-development/aggregate-receipt.json', pins['original_materialization_receipt'])
    six = load_checked(SIX / 'aggregate-receipt.json', pins['prior_six_edge_roles_receipt'])
    schedule = load_checked(MAIN / 'plan.json', pins['original_main_plan'])['plan_time_groups']
    timeline = schedule['evaluation']
    left, right = assert_sid_cache(plan, bundle, refs, timeline)
    print('Both content histories match their signed index pins.', flush=True)
    indexes = prior.OpaqueIndexes(bundle['releases'])
    old_fit_dev, old_sizes = prior.fit_dev_exclusion(indexes, schedule, material['cohorts'])
    edges = plan['original_registered_fixed_edges']
    print('Reconstructed both protected fit and development observation sets.', flush=True)
    by_block, _, _, old_eval_roles = prior.source_graph(indexes, timeline, edges, original['cohorts']['evaluation'])
    assert not old_fit_dev & old_eval_roles
    assert prior.digest(sorted(old_eval_roles)) == material['source_component_protection']['evaluation']['protected_group_set_sha256']
    witness = reproduce_prior_roles(prior, by_block, edges, six)
    retained_edges = plan['retained_prior_witness_edges']
    retained_by_edge = {edge: {family for pair in witness[edge] for family in pair} for edge in retained_edges}
    old_retained = set.union(*retained_by_edge.values())
    assert len(old_retained) == plan['retained_witness_expected_groups_before_recoalescing']
    assert not old_retained & old_fit_dev and old_retained <= old_eval_roles
    print('Reproduced the previously committed retained-role assignment.', flush=True)

    before, after = indexes.opaque_state(left), indexes.opaque_state(right)
    bookworm, index_counts = load_bookworm(indexes, paths, parser)
    find = indexes.components.find
    fit_dev = {find(group) for group in old_fit_dev}
    old_protected = {find(group) for group in old_eval_roles}
    retained = {find(group) for group in old_retained}
    assert retained <= old_protected
    targets, donors, counts = source_candidates(before, after, bookworm, indexes.components)
    local_only, _ = restricted_report(targets, donors, fit_dev, prior.digest)
    primary, occupied = restricted_report(targets, donors, fit_dev | retained, prior.digest)
    assert not occupied & (fit_dev | retained)
    auxiliary = stable_inventory(before, after, bookworm, find, fit_dev | old_protected | retained | occupied)
    role_floor = plan['readiness']['minimum_role_disjoint_cases']
    bank_floor = plan['readiness']['minimum_stable_background_families']
    gates = {
        'minimum_role_disjoint_cases': primary['exact_group_disjoint_target_sham_case_capacity'] >= role_floor,
        'minimum_stable_background_families': auxiliary['allowable_distinct_stable_families_either_codename'] >= bank_floor,
    }
    receipt = {
        'protocol': plan['protocol'] + '-receipt',
        'source_only': True,
        'scope': 'Bookworm O05 alternate source-only early stop. Remaining publication blocks and all model/evaluation outcomes unopened.',
        'plan_sha256': PLAN_PIN,
        'audit_code_sha256': bytes_sha(Path(__file__)),
        'fetch_code_sha256': bytes_sha(ROOT / 'fetch_bookworm.py'),
        'authority_receipt_sha256': plan['authority_receipt_sha256'],
        'download_commitment_sha256': bytes_sha(ROOT / 'transfer-ledger.json'),
        'verified_bookworm_indexes': ledger['verified_index_objects'],
        'fixed_effective_archive_endpoints': plan['fixed_effective_archive_endpoints'],
        'http_response_request_count': len(ledger['actual_requests']),
        'http_response_header_and_body_bytes': ledger['http_response_header_and_body_bytes'],
        'http_response_header_and_body_cap_bytes': ledger['hard_http_response_header_and_body_cap_bytes'],
        'verified_compressed_index_bytes': plan['transfer_policy']['signed_body_bytes'],
        'additional_sid_or_later_index_bytes': 0,
        'bookworm_independent_parser_counts': index_counts,
        'stable_typed_alternate_version_membership': counts,
        'role_capacity_after_fit_development_exclusion_only': local_only,
        'role_capacity_after_fit_development_and_retained_o01_o07_witness_exclusion': primary,
        'stable_auxiliary_inventory': auxiliary,
        'protected_family_counts': {
            'registered_fit_development_phase_counts': old_sizes,
            'registered_fit_development_before_bookworm_component_extension': len(old_fit_dev),
            'registered_fit_development_after_bookworm_component_extension': len(fit_dev),
            'registered_eval_roles_before_bookworm_component_extension': len(old_eval_roles),
            'registered_eval_roles_after_bookworm_component_extension': len(old_protected),
            'retained_o01_o07_roles_before_bookworm_component_extension': len(old_retained),
            'retained_o01_o07_roles_after_bookworm_component_extension': len(retained),
            'retained_o01_o07_roles_overlapping_registered_fit_development_after_coalescing': len(retained & fit_dev),
            'retained_o01_o07_role_overlap_after_bookworm_component_extension': len(set.intersection(*(
                {find(group) for group in retained_by_edge[edge]} for edge in retained_edges
            ))),
        },
        'prospective_readiness_minimums': plan['readiness'],
        'early_source_gate_components': gates,
        'o05_early_source_gate_passed': all(gates.values()),
        'six_block_qualification_tested': False,
        'model_input_or_oracle_rows_assembled': 0,
    }
    write_json(ROOT / 'aggregate-receipt.json', receipt)
    print(json.dumps(receipt, indent=2, sort_keys=True))


def fixture():
    # Compare the constructive count against enumeration on all nested groups up to six labels.
    @lru_cache(maxsize=None)
    def exact(targets, donors):
        if not targets:
            return 0
        target = min(targets)
        return max([exact(targets - {target}, donors)] + [
            1 + exact(targets - {target, donor}, donors - {target, donor})
            for donor in donors - {target}
        ])

    for size in range(7):
        donors = frozenset(range(size))
        for mask in range(1 << size):
            targets = frozenset(i for i in donors if mask & (1 << i))
            witness, _ = capacity(targets, donors)
            assert len(witness) == exact(targets, donors)
    print('Constructive exact matching agreed with full enumeration on 127 generated group layouts.')


if __name__ == '__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument('--fixture', action='store_true')
    if cli.parse_args().fixture:
        fixture()
    else:
        run()
