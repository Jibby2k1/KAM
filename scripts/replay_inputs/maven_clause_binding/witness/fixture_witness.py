"""Invented-only witness roster, grammar, quote, and custody checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import grade_reviewers as grader
import review_worker as worker
import witness_common as common
from witness_grammar import Grammar, START, advance, byte_mapping, tokenizer_bytes


def reject(action, code):
    try:
        action()
    except ValueError as error:
        assert code == str(error)
    else:
        raise AssertionError('Invalid invented input passed')


def token_fixture():
    mapping = byte_mapping()
    doc = {'model': {'type': 'BPE', 'vocab': dict(mapping) | {'{"answer":"': 300}}, 'decoder': {'type': 'ByteLevel'},
           'added_tokens': [{'id': 500, 'content': '<eos>', 'special': True}]}
    return Grammar(tokenizer_bytes(json.dumps(doc)), 500)


def test_grammar_and_preflight():
    grammar = token_fixture()
    for chosen in ('{"answer":"ABSTAIN","trigger":"","entity":""}',
                   '{"answer":"A","trigger":"Café raid","entity":"a \\"team\\""}',
                   '{"answer":"B","trigger":"up\\nriver","entity":"XYZ"}'):
        raw = list(chosen.encode())
        # Character-at-a-time and compound token validate the same exact grammar.
        for i in range(len(raw)):
            assert raw[i] in grammar.transitions(grammar.state(raw[:i]))
        assert grammar.finish(raw + [500]) == chosen
        assert grammar.finish([300] + raw[len(b'{"answer":"'):] + [500]) == chosen
    for malformed in (b'{"answer":"C","trigger":"","entity":""}',
                      b'{"answer":"ABSTAIN","trigger":"quotation","entity":""}',
                      b'{"trigger":"foo","answer":"A","entity":"x"}',
                      b'{"answer":"A","trigger":"\xff","entity":"x"}  '):
        assert advance(START, malformed) is None
    reject(lambda: common.response('{"answer":"A","trigger":"x","trigger":"y","entity":"z"}'), 'duplicate-json-key')

    class FakeTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            return messages[0]['content']

        def encode(self, text, *, add_special_tokens, truncation):
            assert not add_special_tokens and not truncation
            return list(text.encode())

        def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
            assert not skip_special_tokens and not clean_up_tokenization_spaces
            return bytes(ids).decode()

    article = 'A café raid implicated Azure. A canal raid implicated Azura.'
    anchor = extent(article, 'raid', occurrence=1)
    demo = {'request_id': 'request_example_key01', 'article': article, 'anchor': anchor, 'event_type': 'Raid',
            'role': 'Participant', 'options': ['Azure', 'Azura']}
    text = common.prompt(demo)
    assert 'canal <<EVENT>>raid<</EVENT>> implicated' in text
    assert text.replace('<<EVENT>>raid<</EVENT>>', 'raid') == common.prompt(demo, marked=False)
    status, ids = worker.encode_request(FakeTokenizer(), demo)
    assert status == 'eligible' and bytes(ids).decode() == text
    with patch.object(common, 'INPUT_CAP', 10):
        status, overflow = worker.encode_request(FakeTokenizer(), demo)
        assert status == 'input_over_cap' and overflow == ids
    collision = demo | {'article': article + ' <<EVENT>>'}
    assert worker.encode_request(FakeTokenizer(), collision) == ('reserved_marker', [])
    e = article.encode().index('é'.encode())
    reject(lambda: common.span([e+1, e+2], article.encode()), 'span-bisects-utf8')


def extent(article, snippet, *, occurrence=0):
    source, match = article.encode(), snippet.encode()
    start = 0
    for j in range(occurrence+1):
        offset = source.index(match, start)
        start = offset + 1
    return [offset, offset + len(match)]


def synthesize(root):
    lineage = {key: common.digest(key.encode()) for key in grader.LINEAGE}
    lineage['protocol_sha256'], lineage['capacity_sha256'] = common.PROTOCOL, common.SOURCE
    lineage['census_sha256'], lineage['train_sha256'] = grader.CENSUS_CODE_SHA256, grader.PUBLISHER_TRAIN_SHA256
    wire_data = {r: [] for r in common.REVIEWERS}
    private = {r: [] for r in common.REVIEWERS}
    cases = []
    for i in range(24):
        article = f'Case {i}. Café raid involved Wren East, called Blue. Canal raid involved Wren West.'
        trigger = [extent(article, 'raid'), extent(article, 'raid', occurrence=1)]
        choices = ['Wren East', 'Wren West']
        entity_spans = [[extent(article, choices[0]), extent(article, 'Blue')], [extent(article, choices[1])]]
        owner = {'case_id': f'invented_{i}', 'hard_geometry': i < 12, 'anchors': trigger,
                 'source_document_id': f'fictional_doc_{i}', 'component_document_ids': [f'fictional_doc_{i}'],
                 'entities': [{'surface': choice, 'mention_extents': spans} for choice, spans in zip(choices, entity_spans, strict=True)],
                 'views': [], 'article_sha256': common.digest(article.encode()), 'literal_marker_collision': False}
        scores = ('Café raid', 'Canal raid')
        for r, reviewer in enumerate(common.REVIEWERS):
            for anchor in (0, 1):
                for mirror in (0, 1):
                    reverse = (r + mirror + anchor + i) % 2
                    options = choices if reverse == 0 else choices[::-1]
                    expected = options.index(choices[anchor])
                    request = f'invented_{reviewer}_{i:02d}_{anchor}{mirror}'
                    wire_data[reviewer].append({'request_id': request, 'article': article, 'anchor': trigger[anchor],
                                                'event_type': 'Raiding', 'role': 'Participant', 'options': options})
                    owner['views'].append({'reviewer': reviewer, 'request_id': request, 'anchor_index': anchor,
                                           'mirror': mirror, 'correct_option_index': expected})
                    response = {'answer': 'AB'[expected], 'trigger': scores[anchor], 'entity': ('called Blue', choices[1])[anchor]}
                    status, input_width, output_width = 'generated', 820, 33
                    if i in (8, 9, 10, 11, 22, 23) and mirror == 1 and anchor == 0:
                        if reviewer == 'llama':
                            response['trigger'] = 'raid'  # Exact but ambiguous repeated string.
                        else:
                            response = {'answer': 'ABSTAIN', 'trigger': '', 'entity': ''}
                    if i == 23 and reviewer == 'smol' and anchor == 1 and mirror == 1:
                        status, input_width, output_width, response = 'input_over_cap', 4100, 0, None
                    private[reviewer].append({'request_id': request, 'status': status,
                                              'completion': json.dumps(response, ensure_ascii=False, separators=(',', ':')) if response else None,
                                              'untruncated_input_tokens': input_width, 'generated_tokens': output_width})
        cases.append(owner)
    packet, scorer = root / 'packet', root / 'packet' / 'scorer'
    packet.mkdir(mode=0o700)
    scorer.mkdir(mode=0o700)
    key = common.write_private(scorer / 'key.private.json', {'study': common.OWNER, 'lineage': lineage, 'cases': cases})
    wire_pins, review_pins = {}, {}
    for reviewer in common.REVIEWERS:
        wire = packet / f'reviewer-{reviewer}'
        wire.mkdir(mode=0o700)
        wire_pins[reviewer] = common.write_private(wire / 'wire.private.json', {'study': common.WIRE, 'protocol_sha256': common.PROTOCOL,
                                                                               'rows': wire_data[reviewer]})
        review = root / reviewer
        review.mkdir(mode=0o700)
        raw = {'study': common.REVIEW, 'protocol_sha256': common.PROTOCOL, 'reviewer': reviewer, 'wire_sha256': wire_pins[reviewer],
               'reviewer_preflight_sha256': common.digest(reviewer.encode()), 'records': private[reviewer]}
        result = common.write_private(review / 'predictions.private.json', raw)
        safe = {k: v for k, v in raw.items() if k != 'records'} | {
            'model': worker.model_identity(reviewer), 'prompt_definition_sha256': common.digest(common.TASK.encode()),
            'predictions_sha256': result, 'reviewer_rows': 96,
            'status_counts': dict(grader.Counter(row['status'] for row in raw['records'])), 'input_cap': common.INPUT_CAP,
            'output_cap': common.OUTPUT_CAP, 'deterministic_greedy': True, 'checkpoint_full_bytes_verified': True, 'owner_key_opened': False}
        review_pins[reviewer] = common.write_private(review / 'reviewer.safe.json', safe)
    manifest = {'study': grader.MANIFEST_STUDY, 'phase': 'sealed-development-model-assisted-witness-packets',
                'lineage': lineage, 'cases': 24, 'cases_by_geometry': {'hard': 12, 'other': 12}, 'anchors_per_case': 2,
                'option_orders_per_anchor': 2, 'reviewer_views': {'llama': 96, 'smol': 96},
                'reviewer_wire_sha256': wire_pins, 'owner_key_sha256': key, 'source_marker_collision_cases': 0,
                'mirror_unmarked_projection_exact': True, 'public_rows_exported': False, 'model_run': False, 'held_rows_opened': False}
    mp = packet / 'packet.safe.json'
    return packet, mp, common.write_private(mp, manifest), review_pins


def test_full_generated_gate():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        packet, mp, rawpin, pins = synthesize(root)
        manifest, wires = grader.admit_packet(packet, mp, rawpin)
        safe = {reviewer: grader.review_receipt(reviewer, root / reviewer, pins[reviewer], manifest['reviewer_wire_sha256'][reviewer])
                for reviewer in common.REVIEWERS}
        tapes = {reviewer: grader.read_predictions(reviewer, root / reviewer, safe[reviewer], wires[reviewer])
                 for reviewer in common.REVIEWERS}
        owner = common.parse(common.read_private(packet / 'scorer' / 'key.private.json', manifest['owner_key_sha256']))
        enrolled = grader.assemble_cases(owner, manifest, wires)
        result = grader.summarise(enrolled, tapes)
        assert result['decision']['pass'] and result['decision']['corroborated'] == 18
        assert result['decision']['hard_corroborated'] == 8
        assert result['reviewers']['llama']['total']['trigger_ambiguous_occurrence'] == 6
        assert result['reviewers']['smol']['total']['disposition_abstention'] == 6
        assert result['reviewers']['smol']['total']['disposition_input_over_cap'] == 1
        combined = next(iter(tapes['smol']))
        tapes['smol'][combined]['completion'] = '{"answer":"ABSTAIN","trigger":"","entity":""}'
        assert not grader.summarise(enrolled, tapes)['decision']['pass']
        reject(lambda: grader.review_receipt('smol', root / 'smol', pins['llama'], manifest['reviewer_wire_sha256']['smol']),
               'private-source-commitment')


if __name__ == '__main__':
    test_grammar_and_preflight()
    test_full_generated_gate()
    print('Invented two-reviewer custody, grammar, UTF-8 quote, full roster and decision fixtures passed')
