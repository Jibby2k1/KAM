"""Generated source-boundary, count and dependence checks for E566."""

import json
from pathlib import Path
import tempfile

import qualify_e566 as work


ROOT = 'https://www.gov.uk/'
SCENE = (
    'A French violinist bought a secondhand bowl beside a green station one afternoon',
    'Two neighbors polish furniture after riding past an orchard at dawn in summer',
    'Several mountain inventors gather beside a stone wall for breakfast each Wednesday',
    'A lone skater drew an elaborate mountain over maps with colored oil paints',
    'An orchestra reserved safe access near the theater before sunset on a Friday',
)


def insist_stop(fn, code):
    try:
        fn()
    except work.SourceStop as err:
        assert str(err) == code, (code, str(err))
    else:
        raise AssertionError(code)


def document(i, suffix='', url=None):
    label = f'generated{i}{suffix}'
    sequence = [f'<h1> {label} title </h1>']
    for j in range(10):
        if j in (2, 5):
            sequence.append(f'<h2> {label} section{j} </h2>')
        term = ' '.join(f'{label}element{j}part{k}' for k in range(7))
        if j == 9:
            term += ' literal \" {escaped} \\ café &amp;'
        tag = ['p', 'li', 'tr'][j % 3]
        sequence.append(f'<{tag}> {term} </{tag}>')
    return {'url': url or ROOT + label, 'contents': sequence, 'metadata': {'a': [False, None, -22.125]}}


def query(doc, q, elements, scenario=None, question=None):
    return {'id': f"generated-{doc['url']}-{q}", 'url': doc['url'], 'scenario': SCENE[q] if scenario is None else scenario,
            'question': question or f'What about item q{q} in generated document {doc["url"].split("/")[-1]}?',
            'answers': [['yes', []]], 'evidences': [doc['contents'][i] for i in elements]}


def author_shape():
    documents = [document(i) for i in range(59)]
    questions = []
    for i, doc in enumerate(documents):
        supports = ((1, 5), (2, 9), (1, 2), (4, 6), (8,))
        for q, support in enumerate(supports[:5 if i < 49 else 4]):
            questions.append(query(doc, q, support))
    assert len(questions) == 285
    sealed = {'url': ROOT + 'scope-without-development-labels', 'contents': ['NOT_TO_DECODE_PRIVATE_STRUCTURE']}
    decoded = []
    before = work.decode

    def audit_decode(raw):
        assert b'NOT_TO_DECODE_PRIVATE_STRUCTURE' not in raw
        return before(raw)

    work.decode = audit_decode
    try:
        aggregate = work.qualify(work.json_bytes(questions), work.json_bytes([*documents, sealed]), parsed_document=decoded.append)
        right = work.qualify(work.json_bytes(questions), work.json_bytes({row['url']: row for row in [*documents, sealed]}))
    finally:
        work.decode = before
    assert set(decoded) == {d['url'] for d in documents} and len(decoded) == 59
    assert aggregate['question_rows'] == 285 and aggregate['development_document_contents_decoded'] == 59
    assert aggregate['shared_document_carrier_indexed_records'] == 60
    assert aggregate['strict_component_count'] == aggregate['strong_component_count'] == 59
    assert aggregate['development_geometry_gate_passed'] and right['development_geometry_gate_passed']
    assert right['shared_document_carrier_layout'] == 'url_keyed_object'
    assert aggregate['shared_document_carrier_layout'] == 'list_of_url_records'
    assert all(aggregate[k] == right[k] for k in aggregate if k != 'shared_document_carrier_layout')
    # An otherwise adequate strict cohort can still fail the conjunctive strong floor.
    weak = [dict(row, evidences=row['evidences'][:1]) for row in questions]
    failed = work.qualify(work.json_bytes(weak), work.json_bytes(documents))
    assert failed['strict_component_count'] == 59 and failed['strong_component_count'] == 0
    assert not failed['development_geometry_gate_passed']
    return {'development_shape_rows_and_documents': [285, 59], 'both_allowed_carrier_containers_agreed': True,
            'out_of_scope_record_content_decoder_refused_by_sentinel': True,
            'strict_and_strong_pass_reason_counts': [59, 59], 'strict_only_miss_reason_counts': [59, 0]}


def edge_cases():
    d, e = document(10), document(11)
    valid_doc, state = work.full_document(d['url'], d)
    assert state == 'complete'
    make = lambda q, indices, **kw: query(d, q, indices, **kw)
    keep = lambda r: work.project_endpoint(r, valid_doc)[0]
    a, b = keep(make(0, (1, 5))), keep(make(1, (2, 9)))
    assert work.pair_shape(a, b, valid_doc) == ((True, True, True), 'eligible_strong')
    both = keep(make(1, (1, 2)))
    shape, state = work.pair_shape(a, both, valid_doc)
    assert shape == (False, False, False) and state == 'eligible_strict_only'
    inherited = keep(make(1, (2, 9), scenario=SCENE[0] + '. One condition was added later.'))
    assert work.pair_shape(a, inherited, valid_doc) == (None, 'dependent_scenario_text')
    same = keep(make(1, (2, 9), question='WHAT about item q0 in generated document GENERATED10?'))
    assert work.pair_shape(a, same, valid_doc) == (None, 'same_normalized_question')
    # A condition tag is never a fallback when a distinct evidence tag is absent.
    missing = make(0, (1,))
    missing['evidences'] = [d['contents'][1].replace(' ', '  ', 1)]
    missing['answers'] = [['yes', [d['contents'][1]]]]
    assert work.project_endpoint(missing, valid_doc)[1] == 'exact_tagged_evidence_missing'
    repeated_annotation = make(0, (1, 1))
    assert work.project_endpoint(repeated_annotation, valid_doc)[1] == 'repeated_original_evidence_annotation_string'
    headings = make(0, (0,))
    assert work.project_endpoint(headings, valid_doc)[1] == 'headings_only_evidence'
    unavailable = dict(make(0, (1,)), answers=[])
    assert work.project_endpoint(unavailable, valid_doc)[1] == 'author_unanswerable'
    duplicate = dict(d, contents=[*d['contents'], d['contents'][1]])
    dup_doc, _ = work.full_document(d['url'], duplicate)
    assert work.project_endpoint(make(0, (1,)), dup_doc)[1] == 'exact_tagged_evidence_occurrence_ambiguous'
    # Same normalized repeated question across two documents forms one coalesced component.
    qs = [query(x, j, ((1, 5), (2, 9))[j]) for x in (d, e) for j in range(2)]
    qs[2]['question'] = qs[0]['question']
    coalesced = work.qualify(work.json_bytes(qs), work.json_bytes([d, e]), scope=(4, 2, 3))
    assert coalesced['documents_with_strong_pair_before_component_cap'] == 2
    assert coalesced['lineage_document_pair_link_counts'] == {'same_normalized_question_cross_document': 1}
    assert coalesced['strict_component_count'] == coalesced['strong_component_count'] == 1
    clean_d, _ = work.full_document(d['url'], d)
    alias = 'http://gov.uk/generated10/?q=x#begin'
    clean_alias, _ = work.full_document(alias, dict(d, url=alias))
    near_copy = dict(d, url=ROOT + 'generated11-copy', contents=[*d['contents'][:-1], '<p> A new short paragraph </p>'])
    clean_copy, _ = work.full_document(near_copy['url'], near_copy)
    _, near_votes = work.provenance_groups({d['url']: clean_d, alias: clean_alias, near_copy['url']: clean_copy},
                                           {key: set() for key in (d['url'], alias, near_copy['url'])})
    assert near_votes['canonical_url_alias'] == near_votes['equal_normalized_ordered_whole_doc'] == 1
    assert near_votes['near_copy_full_document'] >= 1
    assert work.route_handle(ROOT + 'guidance/topic/first')[1] == work.route_handle(ROOT + 'guidance/topic/second')[1]
    blank = dict(d, contents=[*d['contents'], '<p> ... </p>'])
    kept_blank, _ = work.full_document(d['url'], blank)
    assert len(kept_blank.kinds) == len(blank['contents']) and len(kept_blank.prose) == len(valid_doc.prose)
    multiple_tags = dict(d, contents=[*d['contents'], '<p>First</p><p>Second</p>'])
    assert work.full_document(d['url'], multiple_tags) == (None, 'malformed_original_tagged_element')
    sizes = (4, 2, 3)
    insist_stop(lambda: work.qualify(work.json_bytes(qs[:-1]), work.json_bytes([d,e]), scope=sizes),
                'exact_development_question_count')
    qa_noevidence = [dict(qs[0]), *qs[1:]]
    del qa_noevidence[0]['evidences']
    insist_stop(lambda: work.qualify(work.json_bytes(qa_noevidence), work.json_bytes([d,e]), scope=sizes),
                'source_development_field_contract')
    insist_stop(lambda: work.qualify(work.json_bytes(qs), work.json_bytes([d]), scope=sizes),
                'exact_raw_url_join_for_all_dev_documents')
    insist_stop(lambda: work.qualify(work.json_bytes(qs), work.json_bytes([d,d,e]), scope=sizes),
                'carrier_duplicate_document_url')
    insist_stop(lambda: work.qualify(work.json_bytes(qs), work.json_bytes([d,e]) + b'{extra}', scope=sizes),
                'carrier_trailing_bytes')
    insist_stop(lambda: work.decode(b'{"a":1,"a":2}'), 'duplicate_json_field')
    malformed_scope = b'[{"url":"https://www.gov.uk/x","contents":["escape\\q"]}]'
    insist_stop(lambda: work.Catalog(malformed_scope).index({'https://www.gov.uk/x'}, 1), 'carrier_malformed_json_string')
    return {'exact_tag_prose_and_shared_support_witnesses': True, 'source_scenario_derivative_detected': True,
            'gross_tag_missing_ambiguous_repeated_and_headings_refused': True,
            'duplicate_question_links_input_groups_before_count': True, 'exact_shape_schema_negative_cases': 7,
            'canonical_host_alias_and_near_document_groups_verified': True,
            'blank_banked_without_increasing_capacity_and_multi_element_record_refused': True}


def byte_custody_fixture():
    body = b'hello\n'
    expected = 'ce013625030ba8dba906f756967f9e9ca394464a'
    assert work.blob_id(body) == expected
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        p = root / 'generated.json'
        p.write_bytes(body)
        p.chmod(0o600)
        assert work.sealed_bytes(p, (6, expected)) == body
        insist_stop(lambda: work.sealed_bytes(p, (5, expected)), 'exact_publisher_object_byte_size')
        p.write_bytes(b'world\n')
        insist_stop(lambda: work.sealed_bytes(p, (6, expected)), 'exact_publisher_git_blob')
        p.chmod(0o644)
        insist_stop(lambda: work.sealed_bytes(p, (6, expected)), 'owner_only_regular_input')
        path = root / 'aggregate.safe.json'
        text = work.json_bytes({'status': 'generated_fixture'})
        assert work.new_output(path, text) == work.sha256(text) and path.stat().st_mode & 0o777 == 0o600
        try:
            work.new_output(path, b'overwrite attempted')
        except FileExistsError:
            assert path.read_bytes() == text
        else:
            raise AssertionError('existing_safe_output_was_overwritten')
    return {'exact_public_git_object_example_passed': True, 'size_digest_permissions_and_no_overwrite_checked': True}


def main():
    data = {'study': work.STUDY, 'generated_only': True, 'native_data_opened_or_acquired': False,
            'checks': {'scope_and_coverage': author_shape(), 'exact_source_and_lineage': edge_cases(),
                       'owner_custody': byte_custody_fixture()}}
    print(json.dumps(data, sort_keys=True, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
