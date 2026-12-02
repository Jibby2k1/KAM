"""Generated-only E466 support, role, cadence-free one-query and exact E419 token replay."""
from argparse import ArgumentParser
import ast
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import tempfile

import numpy as np

import common_e466 as c
import materialize_e466 as m
import tokenize_e466 as t


def rejects(fn, expected):
    try:
        fn()
    except c.io.Stop as error:
        assert expected in str(error)
        return
    raise AssertionError('generated malformed input was accepted')


def make_doc(i, *, shared=None, single=False):
    marker = i if shared is None else shared
    sentences = [f'Generated source {marker} sentence {n}.' for n in range(20)]
    if i == 3:
        sentences[14] = ' '.join(['fragment'] * 620) + '.'
    sentences[-1] = sentences[-2]  # Duplicate negative candidate order must be retained.
    offsets = []
    at = 0
    for item in sentences:
        offsets.append([at, len(item)])
        at += len(item) + 1
    rows = []
    for n, support in enumerate(((0, 1), (8, 9), (12, 13))[:1 if single else None]):
        rows.append({'id': f'generated-id-{i}-{n}', 'question': f'  Generated question {i}/{n}?  ',
                     'is_impossible': False, 'answers': [{'answer_start': offsets[support[0]][0],
                         'answer_starts': [offsets[j] for j in support], 'text': ' '.join(sentences[j] for j in support)}]})
    return {'paragraphs': [{'context': ' '.join(sentences), 'sent_starts': offsets, 'qas': rows}]}


def generated_parent(source):
    raw = [make_doc(i, shared=2 if i == 5 else None, single=i == 4) for i in range(7)]
    docs = source.gate.parse_role('train', {'data': raw}, {})
    originals = {('train', i): [row['question'] for row in d['paragraphs'][0]['qas']] for i, d in enumerate(raw)}
    pure = [(0,), (1,), (2, 5), (3,), (4,)]
    induced = [(0,), (1,), (2, 5), (3,), (4,), (6,)]
    nonce = b'G' * 32
    ids = lambda group: source.gate.old.private_id(nonce, 'component', source.gate.component_key(docs, group))
    used = {'fit': {ids((0,))}, 'tuning': {ids((1,))}}
    role_counts = {'fit': 1, 'tuning': 1, 'unused-strict': 2, 'unused-other': 1}
    members, schedule, geometry = source.held_free_rows(docs, pure, originals, nonce, used, role_counts)
    assert source.validate_output(members, schedule, geometry, role_counts) == 6
    return docs, originals, induced, nonce, members, schedule, geometry, role_counts


def read_frozen_numeric_role(parent_root, body, note, engine, tokenizer):
    """Execute the unchanged E419 ingress with no model, torch or transformers import."""
    location = parent_root / 'multirc_e437_handoff/e419'
    source = c.io.read(location / 'embed_finqa_e5.py', engine.ENCODER_SOURCE, 64 * 1024)
    lock = c.io.strict_json(c.io.read(location / 'E5_LOCK.json', engine.E5_LOCK, 64 * 1024))
    parsed = ast.parse(source)
    names = {'require', 'digest', 'read_sequences', 'read_role'}
    functions = [node for node in parsed.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    sandbox = {'np': np, 'LOCK': lock, 'LONG_POLICY': engine.E5_POLICY,
               'json': __import__('json'), 'sha256': __import__('hashlib').sha256}
    exec(compile(ast.Module(body=functions, type_ignores=[]), '<e419 pinned read_role>', 'exec'), sandbox)
    with tempfile.TemporaryDirectory() as new:
        folder = Path(new).resolve()
        wrapped = c.io.encode({'encoder_revision': engine.E5_REVISION, 'tokenizer_sha256': engine.E5_TOKENIZER,
                               'long_input_policy_sha256': engine.E5_POLICY, 'tokens_sha256': c.pin(body), **note})
        (folder / 'receipt.json').write_bytes(wrapped)
        (folder / 'tokens.npz').write_bytes(body)
        prefixes = {mode: tuple(tokenizer.encode(f'{mode}: ', add_special_tokens=False).ids)
                    for mode in ('query', 'passage')}
        queries, passages, got = sandbox['read_role'](folder / 'receipt.json', c.pin(wrapped), folder / 'tokens.npz', prefixes)
        assert len(queries) == note['unique_query_tokens'] and len(passages) == note['unique_passage_tokens']
        assert got['questions'] == note['questions'] and got['table_rows'] == 0


def verify(parents, tokenizer_path):
    engine = c.engine()
    source = c.replay_parent(parents)
    docs, original, induced, nonce, members, schedule, geo, counts = generated_parent(source)
    m.validate_ledgers(members, schedule, counts, geo, 6)
    as_lines = lambda rows: b''.join(c.io.encode(row) for row in rows)
    assert m.ordered_jsonl(as_lines(members)) == members
    assert m.ordered_jsonl(as_lines(schedule)) == schedule
    index = m.join_membership(source, docs, induced, members, nonce)
    twins = [m.recover_twin(source, docs, index[row['component']], original, nonce, row) for row in schedule]
    files, shape, pins = m.output_products(twins, nonce)
    blind_raw = files['blind/reader.private.json']
    wire = t.exact_blind(blind_raw, shape)
    assert c.ROLE == 'unused-train-assessment' and len(wire['documents']) == 4
    assert all(set(row) == t.ROW_FIELDS and len(row['questions']) == 1 for row in wire['documents'])
    assert all(row['sentences'][-1] == row['sentences'][-2] for row in wire['documents'])
    key = c.io.strict_json(files['owner-private/role-twins.private.json'])
    strata = c.io.strict_json(files['owner-private/role-strata.private.json'])
    labels = [c.io.strict_json(row) for row in files['owner-private/role-labels.private.jsonl'].splitlines()]
    assert any(abs(a-b) > 1 for a,b in (row['question_ordinals'] for row in key['twins']))
    for twin, join, details in zip(twins, key['twins'], strata['strata'], strict=True):
        for i, ord_ in enumerate(join['question_ordinals']):
            assert wire['documents'][ord_]['questions'] == [twin.questions[i]]
            assert tuple(wire['documents'][ord_]['sentences']) == twin.sentences
            assert labels[ord_] == {'ordinal': ord_, 'component': join['component'], 'support_ordinals': twin.supports[i]}
            assert details['individual_support_cardinalities'][i] == len(twin.supports[i])
            assert wire['documents'][ord_]['document'] not in set(twin.schedule['endpoints'])
    assert key['labels_sha256'] == pins['labels_sha256'] and key['blind_sha256'] == c.pin(blind_raw)
    assert c.pin(files['owner-private/role-twins.private.json']) == pins['held_twin_key_sha256']
    assert b'generated-id-' not in blind_raw
    changed = [replace(twins[0], supports=([2, 3], twins[0].supports[1]))] + twins[1:]
    other, _, _ = m.output_products(changed, nonce)
    assert other['blind/reader.private.json'] == blind_raw
    assert other['owner-private/role-labels.private.jsonl'] != files['owner-private/role-labels.private.jsonl']

    rejects(lambda: m.validate_ledgers(members, [{**schedule[0], 'answer': '?'}] + schedule[1:], counts, geo, 6),
            'schedule-schema-or-role')
    rejects(lambda: m.validate_ledgers(members, [{**schedule[0], 'support_union_size': True}] + schedule[1:],
                                      counts, geo, 6), 'schedule-coordinate-geometry')
    rejects(lambda: m.validate_ledgers([{**members[0], 'role': 'official-test'}] + members[1:], schedule, counts, geo, 6),
            'membership-schema')
    rejects(lambda: m.join_membership(source, docs, induced, [{**members[0], 'members': ['a' * 64]}] + members[1:],
                                      nonce), 'locked-member-does-not-match')
    rejects(lambda: m.join_membership(source, docs, induced, members, b'R' * 32), 'locked-member-does-not-match')
    rejects(lambda: m.join_membership(source, docs, induced[:-1], members, nonce), 'induced-train-full-partition')
    rejects(lambda: m.ordered_jsonl(as_lines(schedule[::-1])), 'ledger-order')
    rejects(lambda: m.ordered_jsonl(as_lines(schedule + schedule[:1])), 'ledger-order')
    rejects(lambda: m.ordered_jsonl(b'{"component":"a","component":"b"}\n'), 'duplicate-json-field')
    initial = schedule[0]
    group = index[initial['component']]
    scrambled = {**initial, 'endpoints': initial['endpoints'][::-1]}
    rejects(lambda: m.recover_twin(source, docs, group, original, nonce, scrambled), 'exact-e461-schedule')
    altered = docs.copy()
    doc = docs[group[0]]
    altered[group[0]] = replace(doc, coordinates=doc.coordinates[::-1])
    rejects(lambda: m.recover_twin(source, altered, group, original, nonce, initial), 'canonical-coordinate')
    altered[group[0]] = replace(doc, sentences=doc.sentences[::-1])
    rejects(lambda: m.recover_twin(source, altered, group, original, nonce, initial), 'canonical-coordinate')
    changed_word = {**original, ('train', doc.entry): ['wrong'] + original[('train', doc.entry)][1:]}
    rejects(lambda: m.recover_twin(source, docs, group, changed_word, nonce, initial), 'question-wording-alignment')
    with tempfile.TemporaryDirectory() as loc:
        wrong_pin = Path(loc).resolve() / 'wrong.private.jsonl'
        wrong_pin.write_bytes(as_lines(schedule[::-1]))
        wrong_pin.chmod(0o600)
        rejects(lambda: c.io.read(wrong_pin, c.pin(as_lines(schedule)), 16384, private=True), 'input-sha256')
    wrapped = {**wire, 'documents': [{**wire['documents'][0], 'support_ordinals': [1]}] + wire['documents'][1:]}
    rejects(lambda: t.exact_blind(c.io.encode(wrapped), shape), 'one-question-exact-field-boundary')
    rejects(lambda: t.exact_blind(c.io.encode({**wire, 'role': 'official-test'}), shape), 'outer-role')

    tokenizer = engine.tokenizer(tokenizer_path)
    numeric, note = t.arrays(engine, tokenizer, blind_raw, shape)
    assert note['no_truncation'] and note['long_passage_sequences'] >= 1 and note['passage_max_tokens'] > 512
    body = engine.packed_tokens(numeric)
    read_frozen_numeric_role(parents, body, note, engine, tokenizer)
    with np.load(BytesIO(body), allow_pickle=False) as npz:
        for i, row in enumerate(wire['documents']):
            at = npz['query_reference'][i]
            lo, hi = npz['query_sequence_indptr'][at:at+2]
            assert list(npz['query_tokens'][lo:hi]) == tokenizer.encode(f"query: {row['questions'][0]}").ids
            lo, hi = npz['candidate_indptr'][i:i+2]
            ref = npz['candidate_reference'][lo:hi]
            assert len(ref) == len(row['sentences']) and ref[-1] == ref[-2]
            for idx, text in zip(ref, row['sentences'], strict=True):
                start, end = npz['candidate_sequence_indptr'][idx:idx+2]
                assert list(npz['candidate_tokens'][start:end]) == tokenizer.encode(f'passage: {text}').ids
    return {'study': 'kam-e466-generated-single-question-e419-fixture-v1', 'generated_twins': 2, 'generated_endpoints': 4,
            'native_objects_or_models_opened': False, 'e461_selection_replayed': True,
            'original_candidate_order_and_one_query_rendering': True, 'nonadjacent_owner_pairs': True,
            'owner_support_mutation_does_not_change_blind_carrier': True, 'wrong_role_key_schema_coordinates_fail_closed': True,
            'pinned_e5_tokenizer_and_unchanged_e419_ingress_pass': True, 'long_no_truncation_and_duplicate_occurrence_pass': True}


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--parents', type=Path, required=True)
    cli.add_argument('--tokenizer', type=Path, required=True)
    args = cli.parse_args()
    print(c.io.encode(verify(args.parents, args.tokenizer)).decode('ascii'), end='')


if __name__ == '__main__':
    main()
