"""Invented mirrored choices and simulated owner authority for the descriptive audit."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib
import json

import audit_options as audit

PROGRAM = Path(__file__).resolve().parent


def vote(anchor, shown_first, chosen=None, disposition='answered', quotes=True):
    slot = None if chosen is None else int(chosen != shown_first)
    correct = chosen == anchor
    return audit.Vote(slot, chosen, shown_first, correct, disposition, quotes, quotes, correct and quotes)


def swap(item):
    return replace(item, position_zero_entity=1 - item.position_zero_entity, slot=None if item.slot is None else 1 - item.slot)


def test_orientation():
    ordinary = ((vote(0, 0, 0), vote(0, 1, 0)), (vote(1, 0, 1), vote(1, 1, 1)))
    inverse_display = tuple(tuple(swap(view) for view in group) for group in ordinary)
    for family in (ordinary, inverse_display):
        assert audit.anchor_choice(*family[0], 0) == ('stable_correct', 0)
        assert audit.anchor_choice(*family[1], 1) == ('stable_correct', 1)
        for order in (0, 1):
            assert audit.same_display_order(family, order) == 'followed_marked_anchor_both_decisive'
    assert audit.slot_kind(ordinary[0][0]) == 'chose_A' and audit.slot_kind(inverse_display[0][0]) == 'chose_B'
    assert audit.family_kind(0, 1) == 'followed_marked_anchor_both_stable'
    assert audit.family_kind(1, 0) == 'fully_reversed_both_stable'
    assert audit.family_kind(1, 1) == 'same_entity_both_stable'
    assert audit.family_kind(1, None) == 'one_or_both_anchors_unstable'
    repeated_A = (vote(0, 0, 0), vote(0, 1, 1))
    assert audit.anchor_choice(*repeated_A, 0) == ('same_slot_order_sensitive', None)
    assert audit.anchor_choice(*map(swap, repeated_A), 0) == ('same_slot_order_sensitive', None)
    assert audit.anchor_choice(vote(0, 1, 1), vote(0, 0, 1), 0) == ('stable_incorrect', 1)
    assert audit.anchor_choice(vote(0, 0, None, 'abstention'), vote(0, 1, None, 'input_over_cap'), 0)[0] == 'at_least_one_abstention'
    assert audit.anchor_choice(vote(0, 0, 0), vote(0, 1, None, 'format_failure'), 0)[0] == 'other_nondecisive'

    tally = audit.new_scope()
    for family in (ordinary, inverse_display):
        audit.tally_family(tally, family)
    fake_original = {'families': 2, 'views': 8, 'correct_option_views': 8, 'all_option_views_correct_families': 2,
                     'strict_witness_views': 8, 'strict_witness_families': 2}
    final = audit.finalise_scope(tally, fake_original)
    assert final['different_decisive_entities_by_matched_order'] == {'entity_0_first': 2, 'entity_1_first': 2, 'pooled': 4}
    assert final['distinct_stable_entity_families'] == 2


def records_for_fixture(grader, root):
    common = grader.common
    module = importlib.import_module('fixture_witness')
    packet, manifest, manifest_pin, safe_pins = module.synthesize(root)
    directories = {reviewer: root / reviewer for reviewer in common.REVIEWERS}
    llama = directories['llama']
    safe = common.parse((llama / 'reviewer.safe.json').read_bytes())
    raw = common.parse((llama / 'predictions.private.json').read_bytes())
    choice = raw['records'][0]['completion']
    payload = common.response(choice)
    payload['trigger'] = 'raid'
    raw['records'][0]['completion'] = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    for file in ('predictions.private.json', 'reviewer.safe.json'):
        (llama / file).unlink()
    safe['predictions_sha256'] = common.write_private(llama / 'predictions.private.json', raw)
    safe_pins['llama'] = common.write_private(llama / 'reviewer.safe.json', safe)
    return packet, manifest, manifest_pin, directories, safe_pins


def test_registered_replay():
    grader = audit.load_registered_grader(PROGRAM)
    common = grader.common
    with TemporaryDirectory() as temp:
        root = Path(temp)
        packet, mp, mpin, dirs, rpins = records_for_fixture(grader, root)
        manifest, wires = grader.admit_packet(packet, mp, mpin)
        receipts = {name: grader.review_receipt(name, dirs[name], rpins[name], manifest['reviewer_wire_sha256'][name])
                    for name in common.REVIEWERS}
        rows = {name: grader.read_predictions(name, dirs[name], receipts[name], wires[name]) for name in common.REVIEWERS}
        owner_path = packet / 'scorer' / 'key.private.json'
        owner = common.parse(common.read_private(owner_path, manifest['owner_key_sha256']))
        cases = grader.assemble_cases(owner, manifest, wires)
        result = grader.summarise(cases, rows)
        assert not result['decision']['pass']
        result |= {'study': 'kam-maven-clause-witness-aggregate-v1', 'protocol_sha256': common.PROTOCOL,
                   'packet_manifest_sha256': mpin, 'reviewer_receipts_sha256': rpins, 'cases': 24}
        official = root / 'owner.safe.json'
        digest = common.write_private(official, result)
        output = audit.audit(grader, packet, mp, mpin, dirs, rpins, official, digest)
        assert output['strict_witness_gate_passed'] is False
        assert output['reviewers']['llama']['total']['choice_correct_families_lost_at_quote_check'] == 7
        assert output['reviewers']['llama']['total']['family_anchor_tracking']['followed_marked_anchor_both_stable'] == 24
        assert 'invented_' not in common.canonical(output).decode() and 'Café' not in common.canonical(output).decode()
        real_read = common.read_private
        def audit_order(path, pin):
            assert path != owner_path, 'Owner key opened before both receipts authenticated'
            return real_read(path, pin)
        bad = rpins | {'smol': rpins['llama']}
        with patch.object(common, 'read_private', side_effect=audit_order):
            try:
                audit.audit(grader, packet, mp, mpin, dirs, bad, official, digest)
            except ValueError as error:
                assert str(error) == 'private-source-commitment'
            else:
                raise AssertionError('Mismatched reviewer seal accepted')


if __name__ == '__main__':
    test_orientation()
    test_registered_replay()
    print('Invented mirror, entity mapping, choice-vs-quote, aggregate replay, and owner seal fixtures passed')
