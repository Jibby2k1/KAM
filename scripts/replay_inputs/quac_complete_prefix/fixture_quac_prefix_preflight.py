#!/usr/bin/env python3
"""Invented dialogues for repeated sources, complete histories, and receipt gates."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import quac_prefix_preflight as preflight


BODY = (
    "A northern atrium was named in the slate ledger. In another corner the brass clock marked departure. "
    "The seamstress left silver thread near the window. An attendant recorded a golden lantern by the door. "
    "After sunset the brass clock became difficult to see. There were silk curtains near the lower corridor. "
    "The notebook was held at the gate; the sealed parcel stayed farther away on the wooden bench."
)


def turn(body, ident, question, answer, *, alternate=None):
    context = body + " CANNOTANSWER"
    original = {"text": answer, "answer_start": context.index(answer)}
    other = alternate or answer
    return {"id": ident, "question": question, "orig_answer": original,
            "answers": [original.copy(), {"text": other, "answer_start": context.index(other)}]}


def page(title, section, body, specification):
    return {"title": title, "section_title": section, "paragraphs": [
        {"context": body + " CANNOTANSWER", "qas": [turn(body, *row) for row in specification]}]}


def check_counts(old):
    records = [
        page("Example article", "Opening", BODY, [("a0", "What was left by the window?", "silver thread"),
                                                     ("a1", "Where did the group convene?", "northern atrium")]),
        page("Example article", "Opening", BODY, [("b0", "What was left by the window?", "silver thread"),
                                                     ("b1", "What signaled the departure?", "brass clock")]),
        page("Example article", "Opening", BODY, [("c0", "What was left by the window? ", "silver thread"),
                                                     ("c1", "Which item by the door was logged?", "golden lantern")]),
        page("Different title", "Other section", BODY + " At noon they returned.",
             [("d0", "Where did they gather during the meeting?", "northern atrium")]),
        page("Different title", "Other section", BODY + " At noon they returned.",
             [("e0", "What did the person leave?", "silver thread")]),
        page("Example article", "Later separate section", "An exact-titled duplicate group. " + BODY,
             [("f0", "What marked the departure?", "brass clock"),
              ("f1", "What was left by the door?", "golden lantern")]),
    ]
    archive = {"data": records}
    native = preflight.dialogues(archive, old)
    assert len({record.group for record in native}) == 2
    repeat = preflight.repeat_counts(native, old.normalized)
    assert repeat["exact_repeated_visible_section_keys"] == 2
    assert repeat["exact_cross_dialogue_shared_prefix_keys_by_tier"] == {"empty": 2, "nonempty": 1}
    assert repeat["candidate_physical_pairs_by_tier"] == {"empty": 4, "nonempty": 1}
    assert repeat["eligible_physical_pairs_by_tier"] == {"empty": 1, "nonempty": 1}
    assert repeat["components_with_witness_pair"] == 2
    assert repeat["selected_components_with_either_primary_wording_repeated_in_source"] == 1
    assert repeat["overlapping_mechanical_rejection_counts"]["same_normalized_question"] == 3
    assert repeat["overlapping_mechanical_rejection_counts"]["same_normalized_primary_payload"] == 3
    assert preflight.count_occurrences("add add add", "add add") == 2
    assert preflight.count_occurrences("some clocks and the clock", "clock") == 1
    assert preflight.repeat_counts(native[:1], old.normalized)["components_with_witness_pair"] == 0
    return archive


def check_history(old):
    specification = [
        ("a0", "Who carried cargo?", "sealed parcel"),
        ("a1", "Does this name anyone?", "CANNOTANSWER"),
        ("a2", "What was recorded by the door?", "golden lantern"),
        ("a3", "Where did they meet?", "northern atrium"),
        ("a4", "What signaled departure?", "brass clock"),
        ("a5", "What was left near the window?", "silver thread"),
    ]
    raw = page("Archive", "Chapter", BODY, specification)
    owner = {"data": [raw]}
    dialogue, = preflight.dialogues(owner, old)
    history = preflight.prefix(dialogue, 3)
    assert len(history) == 3 and history[1] == (specification[1][1], "CANNOTANSWER", None)
    assert [item[0] for item in history] == [row[1] for row in specification[:3]]
    a3, a4, a5 = dialogue.endpoints[3:]
    assert preflight.pair_reasons(dialogue, a3, history, dialogue, a4, history, old.normalized) == ()
    assert preflight.pair_reasons(dialogue, a3, history, dialogue, a5, history, old.normalized) == ()
    result = preflight.complete_prefix_counts([dialogue], old.normalized)
    assert result["components_with_witness_pair"] == 1
    assert result["eligible_components_by_tier_before_joint_choice"] == {"adjacent": 1, "intervening": 1}
    assert result["selected_component_tier_counts"] == {"adjacent": 1, "intervening": 0}
    assert result["selected_later_native_turns_omitted_total_including_earlier_target"] == 1
    assert result["selected_intervening_native_turns_omitted_total_excluding_earlier_target"] == 0
    assert sum(result["selected_legacy_12_whitespace_block_sensitivity"].values()) == 1

    changed = deepcopy(raw)
    rows = changed["paragraphs"][0]["qas"]
    # The third complete native answer leaks through a valid alternative of the later target.
    rows[4]["answers"][1] = {"text": "golden lantern", "answer_start": BODY.index("golden lantern")}
    # The current sibling question also directly prints the first target.
    rows[4]["question"] += " Did this happen in the northern atrium?"
    contaminated, = preflight.dialogues({"data": [changed]}, old)
    first, second = contaminated.endpoints[3:5]
    full = preflight.prefix(contaminated, 3)
    reasons = preflight.pair_reasons(contaminated, first, full, contaminated, second, full, old.normalized)
    assert set(reasons) == {"protected_span_seen_in_history", "protected_history_echo", "protected_current_question_echo"}
    old_style = preflight.pair_reasons(contaminated, first, full[:2], contaminated, second, full[:2], old.normalized)
    assert old_style == ("protected_current_question_echo",)

    rows[2]["orig_answer"]["answer_start"] += 1
    malformed, = preflight.dialogues({"data": [changed]}, old)
    assert len(preflight.prefix(malformed, 2)) == 2
    assert preflight.prefix(malformed, 3) is None
    assert preflight.prefix(malformed, 5) is None  # Later valid turns never resume an incomplete prefix.
    assert not preflight.overlaps((0, 3), (3, 9))
    assert preflight.overlaps((0, 3), (2, 9))


def expect_error(action, expected):
    try:
        action()
    except (OSError, ValueError) as exc:
        assert str(exc) == expected, (str(exc), expected)
    else:
        raise AssertionError(expected)


def write_fixture(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return sha256(data).hexdigest()


def check_gate(archive, old, ancestor):
    with TemporaryDirectory() as directory:
        folder = Path(directory).resolve(strict=True)
        protocol = folder / "frozen-invented-plan.md"
        protocol_sha = write_fixture(protocol, b"Invented fixtures only.\n")
        source = folder / "invented-owner-source.json"
        payload = preflight.canonical(archive)
        source_sha = write_fixture(source, payload)
        baseline, policies = ancestor.audit(archive, old)
        args = SimpleNamespace(phase="repeat", protocol=protocol, protocol_sha256=protocol_sha, source=source,
                               output=folder / "repeat.safe.json", repeat_receipt=None)
        with (patch.object(preflight, "PROTOCOL_SHA256", protocol_sha),
              patch.object(preflight, "authenticate_ancestors", return_value=(old, ancestor, baseline, {"policies": policies})),
              patch.object(old, "SHA256", source_sha), patch.object(old, "SIZE", len(payload))):
            repeat_sha = preflight.run(args)
            repeat = json.loads(args.output.read_bytes())
            assert repeat_sha == sha256(args.output.read_bytes()).hexdigest()
            assert args.output.stat().st_mode & 0o777 == 0o600
            assert repeat["status"] == "repeat-below-provisional-source-floor"
            assert repeat["model_evaluated"] is False and repeat["role_or_packet_issued"] is False
            args.repeat_receipt = (str(args.output), repeat_sha)
            args.output = folder / "complete-prefix.safe.json"
            args.phase = "complete-prefix"
            complete_sha = preflight.run(args)
            complete = json.loads(args.output.read_bytes())
            assert complete["repeat_receipt_sha256"] == repeat_sha
            assert complete["status"] == "complete-prefix-below-provisional-source-floor"
            assert complete["new_token_width_filter_applied"] is False
            assert complete["e515_and_e518_exact_replay"] is True
            args.output = folder / "second-replay.safe.json"
            assert preflight.run(args) == complete_sha
            assert all(term not in preflight.canonical(complete) for term in (b"brass clock", b"Example article", b"signaled"))

            path, _ = args.repeat_receipt
            args.repeat_receipt = (path, "0" * 64)
            args.source = folder / "missing-should-not-be-opened.json"
            expect_error(lambda: preflight.run(args), "quac-preflight-input-sha256-mismatch")
            repeat["counts"]["components_with_witness_pair"] = 200
            repeat["status"] = "repeat-provisional-source-floor-met"
            alternate = folder / "closed.safe.json"
            alternate_pin = write_fixture(alternate, preflight.canonical(repeat))
            args.repeat_receipt = (str(alternate), alternate_pin)
            expect_error(lambda: preflight.run(args), "quac-preflight-repeat-gate-closed")
            args.repeat_receipt = None
            expect_error(lambda: preflight.run(args), "quac-preflight-missing-repeat-authority")
            wrong = dict(policies, prefix_original={})
            expect_error(lambda: preflight.parent_parity(archive, old, ancestor, baseline, {"policies": wrong}),
                         "quac-preflight-e518-replay-parity")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("e515-stage", "e518-stage", "e515-capture", "e515-capacity", "e518-receipt"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    old, ancestor, _, _ = preflight.authenticate_ancestors(parser.parse_args())
    archive = check_counts(old)
    check_history(old)
    check_gate(archive, old, ancestor)
    print("Generated QuAC preflight passed exact history, cause/source grouping, and conditional custody fixtures.")


if __name__ == "__main__":
    main()
