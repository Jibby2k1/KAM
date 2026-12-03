"""Synthetic source-shape, exclusion-closure and prospective privacy ABI checks."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import qualify_e570 as run


BASE = 'https://www.gov.uk/'


def document(label, url=None):
    cells = [f'<h1>{label} heading1</h1>']
    for i in range(10):
        if i in (2, 5):
            cells.append(f'<h2>{label} heading{i}</h2>')
        content = ' '.join(f'{label}element{i}part{k}' for k in range(7))
        tag = ['p', 'li', 'tr'][i % 3]
        cells.append(f'<{tag}>{content}</{tag}>')
    return {'url': url or BASE + label, 'contents': cells}


def qa(doc, role, item, j, support):
    return {'id': f'generated-{role}-{item}-{j}', 'url': doc['url'],
            'question': f'Could you explain synthetic question {role}{item}step{j}?',
            'scenario': ' '.join(f'{role}{item}scene{j}term{k}' for k in range(10)), 'answers': [['yes', []]],
            'evidences': [doc['contents'][o] for o in support]}


def generated_native_shape(work):
    dev_docs = [document(f'dev{i}') for i in range(59)]
    train_docs = [document(f'train{i}') for i in range(436)]
    train_docs[0]['url'] = dev_docs[0]['url'] + '/descendant'
    train_docs[4]['contents'] = dev_docs[4]['contents'][:]
    dev = [qa(row, 'dev', i, j, ((1, 5), (2, 9))[j % 2]) for i, row in enumerate(dev_docs)
           for j in range(5 if i < 49 else 4)]
    train = [qa(row, 'train', i, j, ((1, 5), (2, 9))[j % 2]) for i, row in enumerate(train_docs)
             for j in range(6 if i < 158 else 5)]
    assert (len(train), len(dev)) == (2338, 285)
    first = 6
    train[first]['scenario'] = dev[5]['scenario']
    train[2 * first]['scenario'] = train[first]['scenario'] + ' with another synthetic condition added'
    train[3 * first]['id'] = dev[15]['id']
    train[5 * first]['possible_parent_marker'] = 'private generated value never emitted'
    outside = [{'url': BASE + f'otherrole{i}', 'contents': ['PRIVATE_OUTSIDE_ROLE_PLACEHOLDER']}
               for i in range(157)]
    decodes = []
    decode = work.decode

    def without_opaque_sources(raw):
        assert b'PRIVATE_OUTSIDE_ROLE_PLACEHOLDER' not in raw
        return decode(raw)

    work.decode = without_opaque_sources
    try:
        summary = run.qualify(work, work.json_bytes(train), work.json_bytes(dev),
                              work.json_bytes([*dev_docs, *train_docs, *outside]), parsed_document=decodes.append)
    finally:
        work.decode = decode
    assert len(decodes) == 495 and set(decodes) == {d['url'] for d in [*dev_docs, *train_docs]}
    assert summary['original_development_documents_excluded'] == 59
    assert summary['dev_linked_original_e566_excluded_train_documents'] == 2
    assert summary['additional_train_documents_excluded_by_publisher_id_collision_closure'] == 1
    assert summary['additional_train_documents_excluded_after_scenario_closure'] == 2
    assert summary['all_development_linked_excluded_train_documents'] == 5
    assert summary['strict_component_count'] == summary['strong_component_count'] == 431
    assert summary['native_source_geometry_gate_passed']
    extra = summary['original_train_schema_counts']
    assert extra == {'additional_publisher_row_field_count': 1, 'lineage_looking_optional_field_count': 1,
                     'rows_with_nonnull_lineage_looking_optional_fields': 1, 'publisher_parent_field_semantics_attested': False}
    weak = [dict(row, evidences=row['evidences'][:1]) for row in train]
    no_strong = run.qualify(work, work.json_bytes(weak), work.json_bytes(dev), work.json_bytes([*dev_docs, *train_docs, *outside]))
    assert no_strong['strict_component_count'] == 431 and no_strong['strong_component_count'] == 0
    assert not no_strong['native_source_geometry_gate_passed']
    emitted = work.json_bytes(summary)
    for raw in (b'generated-train-', b'gov.uk/', b'possible_parent_marker', b'private generated value', b'<h2>'):
        assert raw not in emitted
    return {'exact_source_shapes': [2338, 436, 285, 59, 652], 'union_document_projection_only': True,
            'dev_ancestry_exclusions_route_or_content_then_id_then_scenario': [2, 1, 2],
            'strict_and_strong_geometry_control': [431, 431], 'strict_only_geometry_gate_negative': [431, 0],
            'unknown_schema_metadata_aggregate_counts_only': True}


def scenario_independent(work):
    phrase = 'blue amber trees grew close to a violet railroad signal in autumn'.split()
    alternate = 'mild rain near the river often changes local road conditions during storms'.split()
    grouped = {BASE + str(i): {tuple(v) for v in z} for i, z in enumerate((
        (phrase, alternate), (phrase,), (['prefix'] + phrase + ['suffix'],), (alternate[1:] + ['forecast'],),
        (['short'], ['three', 'separate', 'words']), (['short'],), (['unrelated', 'information'],)))}
    devs = {BASE + '0'}
    train = set(grouped) - devs
    graph, direct_reference = work.Components(grouped), work.Components(grouped)
    counted = run.scenario_links(work, graph, grouped, devs, train)
    expected = Counter()
    for a, b in combinations(sorted(grouped), 2):
        exact = bool(grouped[a] & grouped[b])
        near = any(x != y and work.near_scenario(x, y) for x in grouped[a] for y in grouped[b])
        expected['exact'] += exact
        expected['near'] += near
        if exact or near:
            direct_reference.merge(a, b)
    assert counted['exact_scenario_document_links'] == expected['exact']
    assert counted['derived_scenario_document_links'] == expected['near']
    assert all(graph.root(a) == direct_reference.root(a) for a in grouped)
    assert run.dev_linked(train, graph, devs) == {BASE + '1', BASE + '2', BASE + '3'}
    return {'indexed_scenario_edges_exactly_match_independent_bruteforce': True, 'different_words_short_not_false_link': True}


def negative_census(work):
    a, b, c = (document(label) for label in ('ownergenerateddev', 'generatedtrain', 'scopeanother'))
    # Bad tagged evidence would still reserve a route from one original doc to another.
    b['url'] = a['url'] + '/descendant'
    b['contents'].append('<other>unsupported</other>')
    dev = [qa(a, 'reserved', 0, 0, (1, 5)), qa(a, 'reserved', 0, 1, (2, 9))]
    train = [qa(b, 'project', 0, 0, (1, 5)), qa(b, 'project', 0, 1, (2, 9)),
             qa(c, 'project', 1, 0, (1,)), qa(c, 'project', 1, 1, (2,))]
    # Pair only shares a literal scenario through the invalid-but-reserved document.
    train[0]['scenario'] = train[2]['scenario']
    corpus = work.json_bytes([a, b, c])
    record = run.qualify(work, work.json_bytes(train), work.json_bytes(dev), corpus, scope=(4, 2, 2, 1, 3))
    assert record['additional_full_route_metadata_merges'] == 1
    assert record['additional_train_documents_excluded_after_scenario_closure'] == 1
    assert record['all_development_linked_excluded_train_documents'] == 2 and record['strict_component_count'] == 0
    assert record['source_decision'] == 'source_capacity_floor_miss' and not record['native_source_geometry_gate_passed']
    mismatches = (
        ('exact_original_train_question_count', work.json_bytes(train[:-1]), work.json_bytes(dev), corpus),
        ('exact_original_development_question_count', work.json_bytes(train), work.json_bytes(dev[:-1]), corpus),
        ('exact_raw_url_join_for_all_dev_documents', work.json_bytes(train), work.json_bytes(dev), work.json_bytes([b,c])),
        ('unchanged_exact_e566_document_carrier_layout_and_count', work.json_bytes(train), work.json_bytes(dev),
         work.json_bytes({d['url']: d for d in (a,b,c)})),
    )
    for label, fit, dev_payload, docs in mismatches:
        try:
            run.qualify(work, fit, dev_payload, docs, scope=(4, 2, 2, 1, 3))
        except work.SourceStop as failure:
            assert str(failure) == label
        else:
            raise AssertionError(label)
    return {'malformed_document_can_still_carry_conservative_ancestry': True, 'source_floor_failure_retained': True,
            'negative_source_shape_cases': len(mismatches)}


def hmac_abi():
    key = bytes(range(32))
    different = bytes(reversed(key))
    pins = ('a' * 64, 'b' * 64, 'c' * 64)
    private_identity = ['synthetic-author-identity', 27]
    domains = ('pair', 'endpoint', 'candidate', 'roster-commitment')
    by_scope = {d: run.opaque_handle(key, 'generated-release-fixture', pins, d, private_identity) for d in domains}
    assert len(set(by_scope.values())) == 4 and all(len(code) == 64 for code in by_scope.values())
    baseline = by_scope['pair']
    assert baseline == run.opaque_handle(key, 'generated-release-fixture', pins, 'pair', private_identity)
    assert baseline != run.opaque_handle(different, 'generated-release-fixture', pins, 'pair', private_identity)
    assert baseline != run.opaque_handle(key, 'fresh-release', pins, 'pair', private_identity)
    assert baseline != run.opaque_handle(key, 'generated-release-fixture', pins[::-1], 'pair', private_identity)
    assert baseline != run.opaque_handle(key, 'generated-release-fixture', pins, 'pair', [private_identity[0], '27'])
    try:
        run.opaque_handle(key[:31], 'generated-release-fixture', pins, 'pair', private_identity)
    except ValueError:
        pass
    else:
        raise AssertionError('short generated key was accepted')
    return {'typed_private_identity_domain_key_and_pins_separated': True, 'native_hmac_or_release_key_created': False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('e566_source', type=Path)
    a = p.parse_args()
    work = run.inherited_e566(a.e566_source)
    print(run.receipt_json({'study': run.STUDY, 'passed': True, 'generated_only': True,
                           'full_shape': generated_native_shape(work), 'indexed_reference': scenario_independent(work),
                           'negative': negative_census(work), 'key_plan': hmac_abi()}).decode('ascii'), end='')


if __name__ == '__main__':
    main()
