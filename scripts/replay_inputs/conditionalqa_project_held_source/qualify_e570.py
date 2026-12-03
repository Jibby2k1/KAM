"""Owner-local ConditionalQA project-held source qualification, with no reader output."""

import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parent
STUDY = 'kam-conditionalqa-project-held-source-e570-v1'
ROLE = 'project-held-original-author-train'
RELEASE_COMMIT = '77bd295952daf415548b3244db10880d3d55cfe0'
SUBTREE = 'ec3a99f8ec01e2d2ec8463f7012ce1e8497f2f56'
E566_STAGE = 'da5346d2e6163847d8693cb71503fee23366dac752227838931ac421af019d77'
E566_SAFE = '49d90b6ca4173e614304070d6cc0e8d7c6315075ca1f13399f596e47d2e8aca8'
TRAIN_PIN = (2386451, '7b95c03bb8d0164c38bc345e4c786ab0c3f15b33')
KNOWN_BYTES = {
    'development_questions': 'a06cfe3e8b3ffe04f2652a2dbd912b647eb4448b724585c891539344b02fb7c7',
    'shared_document_carrier': '1c977c1b14738b9ce1e53336c5abf3b3de34b72ee24985e7de6d8fae30856c59',
}
SCOPE = (2338, 436, 285, 59, 652)
STRICT_MIN, STRONG_MIN = 200, 60
PAIR_SALT = b'kam-e570-project-held-strong-first-v1\0'
CORE_FIELDS = frozenset(('id', 'url', 'question', 'scenario', 'answers', 'evidences'))
LINEAGE_HINT = re.compile(r'parent|variant|modif|augment|original|deriv|worker|annotator|scenario.?id|source.?id', re.I)
HEX64 = re.compile(r'[0-9a-f]{64}')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def receipt_json(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')


def verify_stage(stage_sha):
    manifest = (ROOT / 'E570_STAGE.sha256').read_bytes()
    if HEX64.fullmatch(stage_sha) is None or digest(manifest) != stage_sha:
        raise ValueError('source_stage_pin')
    members = {'PROSPECTIVE_E570.md', 'SOURCE_PINS_E570.json', 'qualify_e570.py', 'fixture_e570.py',
               'GENERATED_E570.safe.json', 'README.md'}
    seen = set()
    for row in manifest.decode('ascii').splitlines():
        pin, name = row.split('  ', maxsplit=1)
        if name not in members or name in seen or (ROOT / name).resolve(strict=True) != ROOT / name:
            raise ValueError('source_stage_member_name')
        if digest((ROOT / name).read_bytes()) != pin:
            raise ValueError('source_stage_member_pin')
        seen.add(name)
    if seen != members:
        raise ValueError('source_stage_roster')
    return json.loads((ROOT / 'SOURCE_PINS_E570.json').read_bytes())


def inherited_e566(path):
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir():
        raise ValueError('canonical_inherited_e566_source_directory')
    raw = (path / 'E566_STAGE.sha256').read_bytes()
    if digest(raw) != E566_STAGE:
        raise ValueError('exact_inherited_e566_manifest')
    modules = [r.split('  ', 1) for r in raw.decode('ascii').splitlines()]
    pin, = [stamp for stamp, member in modules if member == 'qualify_e566.py']
    source = path / 'qualify_e566.py'
    if source.resolve(strict=True) != source or digest(source.read_bytes()) != pin:
        raise ValueError('exact_inherited_e566_qualifier')
    spec = spec_from_file_location('e570_inherited_e566', source)
    mod = module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod.verify_stage(E566_STAGE)
    mod.guard(mod.COMMIT == RELEASE_COMMIT and mod.NATIVE_SCOPE == (285, 59, 652), 'inherited_author_role_pins')
    return mod


def verify_prior(work, raw):
    work.guard(digest(raw) == E566_SAFE, 'exact_e566_development_safe_receipt')
    prior = work.decode(raw)
    work.guard(prior['study'] == work.STUDY and prior['stage_sha256'] == E566_STAGE and
               prior['status'] == 'count_complete' and prior['publisher_commit'] == RELEASE_COMMIT,
               'positive_original_development_receipt_scope')
    result = prior['result']
    work.guard(result['development_geometry_gate_passed'] is True and result['strict_component_count'] == 49 and
               result['strong_component_count'] == 45 and result['question_rows'] == 285 and
               result['distinct_raw_development_document_urls'] == 59 and
               result['shared_document_carrier_indexed_records'] == 652 and
               result['shared_document_carrier_layout'] == 'list_of_url_records' and
               result['official_train_or_test_question_members_opened'] is False and
               result['document_source_counts'] == {'complete': 59}, 'exact_positive_e566_frame')
    objects = prior['verified_publisher_objects']
    expected = {k: {'bytes': n, 'git_blob_sha1': blob, 'sha256': KNOWN_BYTES[k]} for k, (n, blob) in work.PINS.items()}
    work.guard(objects == expected, 'reuse_same_e566_verified_dev_and_documents')


def check_pin_manifest(work, cfg):
    expected = {**work.PINS, 'original_train_questions': TRAIN_PIN}
    work.guard(cfg['study'] == STUDY and cfg['role'] == ROLE and cfg['author_commit'] == RELEASE_COMMIT and
               cfg['author_subtree'] == SUBTREE and cfg['e566_stage_sha256'] == E566_STAGE and
               cfg['e566_exact_development_safe_sha256'] == E566_SAFE and cfg['official_test_member_authorized'] is False and
               cfg['maximum_new_author_body_bytes'] == TRAIN_PIN[0], 'compiled_stage_and_role_pins')
    work.guard({k: (v['bytes'], v['git_blob_sha1']) for k, v in cfg['objects'].items()} == expected and
               all(cfg['objects'][k]['sha256'] == v for k, v in KNOWN_BYTES.items()), 'compiled_source_object_pins')


def canonical_role(work, raw, count, documents, kind):
    rows = work.decode(raw)
    work.guard(isinstance(rows, list) and len(rows) == count, f'exact_original_{kind}_question_count')
    for row in rows:
        work.valid_payload(row)
    urls = {row['url'] for row in rows}
    ids = {row['id'] for row in rows}
    work.guard(len(urls) == documents and len(ids) == count, f'exact_original_{kind}_url_and_unique_id_counts')
    return rows, urls, ids


def schema_census(rows):
    extras = set().union(*(set(r) - CORE_FIELDS for r in rows))
    clues = {field for field in extras if LINEAGE_HINT.search(field)}
    return {'additional_publisher_row_field_count': len(extras),
            'lineage_looking_optional_field_count': len(clues),
            'rows_with_nonnull_lineage_looking_optional_fields': sum(any(row.get(k) is not None for k in clues) for row in rows),
            'publisher_parent_field_semantics_attested': False}


def add_route_metadata_links(work, graph, urls):
    """Retain verified route groups even when a bank cannot enter evidence qualification."""
    families = defaultdict(list)
    for url in sorted(urls):
        handle = work.route_handle(url)
        if handle is not None:
            families[handle[1]].append(url)
    merged = 0
    for group in families.values():
        for left, right in combinations(group, 2):
            if graph.root(left) != graph.root(right):
                graph.merge(left, right)
                merged += 1
    return merged


def scenario_links(work, graph, scenarios_by_url, dev_urls, train_urls):
    """Index candidates exactly. No common five-shingle means neither near rule can hold."""
    urls_by_scenario = defaultdict(list)
    for url in sorted(scenarios_by_url):
        for scene in scenarios_by_url[url]:
            if scene:
                urls_by_scenario[scene].append(url)
    all_scenarios = sorted(urls_by_scenario)
    exact, derived = set(), set()
    inverted = defaultdict(list)
    cached = {}
    compared = 0
    for scenario in all_scenarios:
        left_urls = urls_by_scenario[scenario]
        exact.update(combinations(left_urls, 2))
        if len(scenario) < 8:
            continue
        cached[scenario] = work.shingles(scenario)
        common = Counter(prior for shingle in cached[scenario] for prior in inverted[shingle])
        for prior, n_shared in common.items():
            if 5 * n_shared < 4 * min(len(cached[scenario]), len(cached[prior])):
                continue
            compared += 1
            if work.near_scenario(scenario, prior):
                derived.update(tuple(sorted((u, v))) for u in left_urls for v in urls_by_scenario[prior] if u != v)
        for shingle in cached[scenario]:
            inverted[shingle].append(scenario)

    def crosses(edge):
        a, b = edge
        return (a in dev_urls and b in train_urls) or (b in dev_urls and a in train_urls)

    for a, b in sorted(exact | derived):
        graph.merge(a, b)
    return {'exact_scenario_document_links': len(exact), 'derived_scenario_document_links': len(derived),
            'exact_scenario_direct_cross_role_links': sum(map(crosses, exact)),
            'derived_scenario_direct_cross_role_links': sum(map(crosses, derived)),
            'distinct_scenario_pairs_independently_matched_by_text_rule': compared}


def dev_linked(train_urls, roots, exclusions):
    blocked = {roots.root(url) for url in exclusions}
    return {url for url in train_urls if roots.root(url) in blocked}


def pair_priority(a, b):
    order = sorted((receipt_json(a.identifier).decode('ascii'), receipt_json(b.identifier).decode('ascii')))
    return hashlib.sha256(PAIR_SALT + receipt_json([a.url, *order])).digest()


def opaque_handle(secret, release_id, pins, domain, identity):
    """Future ABI. Pins are ordered train, dev, shared documents. This stage creates no native handles."""
    if (type(secret) is not bytes or len(secret) != 32 or not isinstance(release_id, str) or not release_id or
            len(pins) != 3 or any(HEX64.fullmatch(pin) is None for pin in pins) or
            domain not in ('pair', 'endpoint', 'candidate', 'roster-commitment')):
        raise ValueError('prospective_hmac_contract')
    message = receipt_json([STUDY, ROLE, release_id, list(pins), domain, identity])
    return hmac.digest(secret, message, 'sha256').hex()


def qualify(work, train_raw, dev_raw, document_raw, *, scope=SCOPE, parsed_document=None):
    n_train, n_train_docs, n_dev, n_dev_docs, carrier_count = scope
    train, train_urls, train_ids = canonical_role(work, train_raw, n_train, n_train_docs, 'train')
    dev, dev_urls, dev_ids = canonical_role(work, dev_raw, n_dev, n_dev_docs, 'development')
    wanted = train_urls | dev_urls
    assets, actual_carrier, layout = work.Catalog(document_raw).index(wanted, carrier_count, parsed_document)
    work.guard(actual_carrier == carrier_count and layout == 'list_of_url_records', 'unchanged_exact_e566_document_carrier_layout_and_count')
    docs, document_status = {}, {}
    for url, payload in assets.items():
        docs[url], document_status[url] = work.full_document(url, payload)
    work.guard(all(docs[url] is not None for url in dev_urls), 'same_complete_reserved_development_documents')

    questions = {url: set() for url in wanted}
    scenarios = {url: set() for url in wanted}
    for row in train + dev:
        for by_url, column in ((questions, 'question'), (scenarios, 'scenario')):
            value = work.normalize(row[column])
            if value:
                by_url[row['url']].add(value)
    graph, first_links = work.provenance_groups(docs, questions)
    base_route_links = add_route_metadata_links(work, graph, wanted)
    id_collisions = train_ids & dev_ids
    collision_urls = {r['url'] for r in train if r['id'] in id_collisions}
    first_excluded = dev_linked(train_urls, graph, dev_urls)
    with_collision_excluded = dev_linked(train_urls, graph, dev_urls | collision_urls)
    scene = scenario_links(work, graph, scenarios, dev_urls, train_urls)
    excluded = dev_linked(train_urls, graph, dev_urls | collision_urls)
    retained = train_urls - excluded
    reserved_components = {graph.root(v) for v in dev_urls | collision_urls}
    work.guard(all(graph.root(k) not in reserved_components for k in retained), 'full_publisher_development_closure_excluded')
    document_counts = Counter(document_status[k] for k in retained)
    endpoint_counts = Counter()
    endpoints = defaultdict(list)
    for row in train:
        url = row['url']
        if url in excluded:
            endpoint_counts['reserved_development_linked_component'] += 1
            continue
        endpoint, reason = work.project_endpoint(row, docs[url])
        endpoint_counts[reason] += 1
        if endpoint is not None:
            endpoints[url].append(endpoint)
    pair_filters, selections = Counter(), {}
    strict_docs, strong_docs = set(), set()
    for url, bank in endpoints.items():
        for a, b in combinations(bank, 2):
            shape, reason = work.pair_shape(a, b, docs[url])
            pair_filters[reason] += 1
            if shape is None:
                continue
            strong = shape[0]
            strict_docs.add(url)
            if strong:
                strong_docs.add(url)
            group = graph.root(url)
            order = (not strong, pair_priority(a, b))
            if group not in selections or order < selections[group][0]:
                selections[group] = (order, shape)
    n_strict = len(selections)
    n_strong = sum(shape[0] for _, shape in selections.values())
    retained_components = len({graph.root(k) for k in retained})
    qualifies = n_strict >= STRICT_MIN and n_strong >= STRONG_MIN
    work.guard(n_strong <= n_strict <= retained_components <= n_train_docs, 'verified_component_capacity_ceiling')
    return {'phase': ROLE, 'source_geometry_only': True,
            'original_train_questions': n_train, 'original_train_document_upper_bound': n_train_docs,
            'original_development_questions_excluded': n_dev, 'original_development_documents_excluded': n_dev_docs,
            'carrier_indexed_documents': actual_carrier, 'full_carrier_records_decoded_for_train_dev_union': len(assets),
            'full_carrier_records_decoded_outside_train_dev_union': 0, 'official_test_question_member_opened': False,
            'raw_cross_role_url_overlap': len(train_urls & dev_urls), 'raw_cross_role_question_id_overlap': len(id_collisions),
            'dev_linked_original_e566_excluded_train_documents': len(first_excluded),
            'additional_train_documents_excluded_by_publisher_id_collision_closure': len(with_collision_excluded - first_excluded),
            'additional_train_documents_excluded_after_scenario_closure': len(excluded - with_collision_excluded),
            'all_development_linked_excluded_train_documents': len(excluded),
            'additional_full_route_metadata_merges': base_route_links,
            'original_e566_document_links': first_links, **scene,
            'remaining_train_document_urls': len(retained), 'remaining_train_document_components_upper_bound': retained_components,
            'remaining_complete_train_document_counts': dict(document_counts), 'endpoint_first_disposition_counts': dict(endpoint_counts),
            'same_document_pair_shape_counts': dict(pair_filters), 'strict_documents_before_component_cap': len(strict_docs),
            'strong_documents_before_component_cap': len(strong_docs), 'strict_component_count': n_strict,
            'strong_component_count': n_strong, 'strong_nonadjacent_selected_components': sum(x[1] for _, x in selections.values()),
            'strong_different_section_selected_components': sum(x[2] for _, x in selections.values()),
            'strict_component_floor': STRICT_MIN, 'strong_component_floor': STRONG_MIN,
            'native_source_geometry_gate_passed': qualifies,
            'source_decision': 'source_geometry_pass_for_separate_custody_review' if qualifies else 'source_capacity_floor_miss',
            'original_train_schema_counts': schema_census(train), 'development_schema_counts': schema_census(dev),
            'scenario_parentage': 'conditional_on_text_proxy_no_author_ledger',
            'known_sharc_common_govuk_source_crosswalk_unresolved': True,
            'prior_total_checkpoint_training_data_independence_established': False,
            'native_rows_ids_or_key_material_emitted': False, 'no_model_or_assessment': True}


def execute(args):
    cfg = verify_stage(args.stage_sha256)
    work = inherited_e566(args.e566_source)
    check_pin_manifest(work, cfg)
    receipt = {'study': STUDY, 'role': ROLE, 'stage_sha256': args.stage_sha256, 'author_commit': RELEASE_COMMIT,
               'e566_stage_sha256': E566_STAGE, 'e566_development_safe_sha256': E566_SAFE,
               'protocol_sha256': digest((ROOT / 'PROSPECTIVE_E570.md').read_bytes()),
               'source_pins_sha256': digest((ROOT / 'SOURCE_PINS_E570.json').read_bytes()),
               'no_assessment_or_model_authorization': True}
    try:
        work.guard(args.e566_safe.is_absolute() and args.e566_safe.resolve(strict=True) == args.e566_safe and
                   args.e566_safe.stat().st_size <= 16384, 'bounded_exact_e566_development_receipt_path')
        verify_prior(work, args.e566_safe.read_bytes())
        args_by_role = {'original_train_questions': args.original_train_questions,
                        'development_questions': args.development_exclusion_questions,
                        'shared_document_carrier': args.shared_document_carrier}
        pins = {'original_train_questions': TRAIN_PIN, **work.PINS}
        raw_by_role = {role: work.sealed_bytes(path, pins[role]) for role, path in args_by_role.items()}
        computed = {role: digest(raw) for role, raw in raw_by_role.items()}
        work.guard(all(computed[k] == sha for k, sha in KNOWN_BYTES.items()), 'e566_original_dev_and_document_sha256_reuse')
        receipt['authenticated_source_objects'] = {k: {'bytes': pins[k][0], 'git_blob_sha1': pins[k][1], 'sha256': sha}
                                                  for k, sha in computed.items()}
        receipt['result'] = qualify(work, raw_by_role['original_train_questions'], raw_by_role['development_questions'],
                                    raw_by_role['shared_document_carrier'])
        receipt['status'] = 'count_complete'
    except (work.SourceStop, OSError) as err:
        receipt['status'] = 'typed_source_stop'
        receipt['stop_code'] = str(err) if isinstance(err, work.SourceStop) else 'owner_scoped_input_unavailable'
    print(work.new_output(args.output, receipt_json(receipt)))
    return 0 if receipt['status'] == 'count_complete' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage-sha256', required=True)
    for flag in ('e566-source', 'e566-safe', 'original-train-questions', 'development-exclusion-questions',
                 'shared-document-carrier', 'output'):
        p.add_argument('--' + flag, type=Path, required=True)
    try:
        raise SystemExit(execute(p.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        raise SystemExit('e570-unavailable_source_stage_or_owner_output') from None


if __name__ == '__main__':
    main()
