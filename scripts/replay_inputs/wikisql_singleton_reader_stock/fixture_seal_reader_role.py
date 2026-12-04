"""Generated-only replay, HMAC allocation, blind wire and owner join fixtures."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from hmac import new as new_hmac
import json
from types import SimpleNamespace
from unittest.mock import patch

import paired_reader_render as render
import seal_reader_role as owner


def rejects(action, reason):
    try:
        action()
    except ValueError as error:
        assert str(error) == reason, str(error)
    else:
        raise AssertionError(f"incorrectly accepted {reason}")


def words(token):
    return (*render.NATIVE_USER_TOKENS, token, *render.NATIVE_ASSISTANT_TOKENS)


def qualification(number):
    wire, keys, neutral = [], [], []
    for j, world in enumerate(("original", "swapped")):
        for q in range(2):
            for o, order in enumerate(((0, 1), (1, 0))):
                idx = order.index(q if world == "original" else 1-q)
                wire.append(render.WireView(world, q, order, "GENERATED_RAW_PROMPT_NOT_PUBLIC", words(500+12*number+4*j+2*q+o)))
                keys.append(render.KeyView(world, q, order, (7, 2)[q], idx, (32, 33)[idx]))
    for q in range(2):
        for o, order in enumerate(((0, 1), (1, 0))):
            neutral.append(render.WireView("neutral", q, order, "GENERATED_RAW_NEUTRAL_NOT_PUBLIC", words(508+12*number+2*q+o)))
    return render.QualifiedPair(tuple(wire), tuple(keys), tuple(neutral), (1, 2), (1, 2), ((3, 4), (4, 5)), 10, True)


def make_roster():
    roster = []
    for number in range(143):
        same_shell = number < 73
        passes = number < 46 if same_shell else number < 73 + 39
        case = SimpleNamespace(component=owner.sha(f"invented-role-component-{number}".encode()),
                               priority=(True, owner.sha(f"invented-original-pair-{number}".encode())),
                               identical_question_shell=same_shell, target_rows=(7, 2))
        outcome = qualification(number) if passes else render.RenderStop("unequal_answer_token_width", ("nonconstant_table_positions",))
        roster.append((case, outcome))
    return tuple(roster)


def geometry_bytes(roster):
    previous = {"study": "kam-wikisql-singleton-reader-token-geometry-v1", "layout_protocol_sha256": owner.LAYOUT_PROTOCOL,
                "train_capacity_sha256": owner.CAPACITY, "tokenizer_sha256": owner.TOKENIZER,
                "tokenizer_config_sha256": owner.TOKENIZER_CONFIG, "tokenizer_library_version": "0.22.2",
                "renderer_sha256": owner.RENDERER, "projection_sha256": owner.PROJECTION, "worker_sha256": owner.GEOMETRY_WORKER,
                "source_capacity_replayed_byte_exact": True, **dict.fromkeys(owner.FALSE_FLAGS, False),
                "reader_geometry": render.summarize_capacity((case.identical_question_shell, outcome
                    if isinstance(outcome, render.RenderStop) else None) for case, outcome in roster)}
    return owner.canonical(previous)


def draw_check(roster, secret, owner_cases):
    expected, all_keys = {}, set()
    for key_name, flag in (("same_question_shell", True), ("complement", False)):
        commits = [new_hmac(secret, b"kam-wikisql-singleton-stock-component-v1\x00" + bytes.fromhex(case.component), "sha256").digest()
                   for case, outcome in roster if case.identical_question_shell is flag and isinstance(outcome, render.QualifiedPair)]
        all_keys.update(value.hex() for value in commits)
        ranked = sorted(commits, key=lambda value: (sha256(b"kam-wikisql-singleton-stock-draw-v1\x00" + value).digest(), value))
        for shard in range(3):
            expected[key_name, shard] = {value.hex() for value in ranked[4*shard:4*(shard+1)]}
    actual = {(stratum, shard): {case["component_commitment"] for case in owner_cases
               if case["stratum"] == stratum and case["shard_index"] == shard} for stratum, shard in expected}
    assert actual == expected
    assert len(all_keys - {case["component_commitment"] for case in owner_cases}) == 61
    return {case["component_commitment"] for case in owner_cases}


def custody_check(sealed):
    safe, key = map(json.loads, (sealed.safe, sealed.owner_key))
    assert set(key) == {"study", "protocol_sha256", "geometry_receipt_sha256", "option_token_ids", "cases"}
    assert len(key["cases"]) == 24 and safe["unissued_qualified_components"] == 61
    assert owner.sha(sealed.owner_key) == safe["owner_key_sha256"] and safe["owner_key_bytes"] == len(sealed.owner_key)
    assert b"GENERATED_RAW" not in sealed.safe and b"GENERATED_RAW" not in sealed.owner_key
    source_keys = {case["component_commitment"] for case in key["cases"]}
    assert all(value.encode() not in sealed.safe for value in source_keys)
    assert Counter(case["stratum"] for case in key["cases"]) == {"same_question_shell": 12, "complement": 12}
    labels = {view["id"]: (case, view) for case in key["cases"] for view in case["views"]}
    assert len(labels) == 288
    for shard, (raw, commitment) in enumerate(zip(sealed.shards, safe["shards"], strict=True)):
        packet = json.loads(raw)
        assert set(packet) == {"study", "protocol_sha256", "shard_index", "option_token_ids", "rows"}
        assert packet["shard_index"] == shard and owner.sha(raw) == commitment["sha256"] and len(raw) == commitment["bytes"]
        assert packet["option_token_ids"] == [32, 33] and len(packet["rows"]) == 96
        ids = [row["id"] for row in packet["rows"]]
        assert ids == sorted(set(ids))
        assert all(value.encode() not in raw for value in source_keys)
        assert b"GENERATED_RAW" not in raw and b"stratum" not in raw and b"neutral" not in raw
        for row in packet["rows"]:
            assert set(row) == {"case_id", "id", "input_ids"}
            case, view = labels[row["id"]]
            assert case["case_id"] == row["case_id"] and case["shard_index"] == shard
            if view["kind"] == "shared_neutral":
                assert view["worlds"] == ["original", "swapped"] and set(view["gold_token_by_world"].values()) == {32, 33}
    return key["cases"]


def fixture():
    roster = make_roster()
    protocol_bytes = b"Invented stock-engineering prospect.\n"
    geometry = geometry_bytes(roster)
    key = b"A" * 32
    options = {"geometry_bytes": geometry, "protocol_bytes": protocol_bytes, "key": key}
    with patch.object(owner, "PROTOCOL", owner.sha(protocol_bytes)), patch.object(owner, "GEOMETRY", owner.sha(geometry)):
        sealed = owner.seal_engineering(roster, **options)
        selected = draw_check(roster, key, custody_check(sealed))
        assert sealed == owner.seal_engineering(tuple(reversed(roster)), **options)
        changed_key = b"B" * 32
        other = owner.seal_engineering(roster, **(options | {"key": changed_key}))
        assert selected != draw_check(roster, changed_key, custody_check(other))
        rejects(lambda: owner.seal_engineering(roster, **(options | {"key": b"short"})), "stock-engineering-owner-key-length")
        rejects(lambda: owner.seal_engineering(roster, **(options | {"geometry_bytes": geometry+b" "})),
                "stock-engineering-parent-geometry-mismatch")
        rejects(lambda: owner.seal_engineering(roster, **(options | {"protocol_bytes": protocol_bytes+b"x"})),
                "stock-engineering-protocol-mismatch")
        case, passed = roster[0]
        assert isinstance(passed, render.QualifiedPair)
        with patch.object(owner, "draw", side_effect=AssertionError("draw attempted before geometry parity")):
            wrong_result = (case, render.RenderStop("invalid_source_shape")), *roster[1:]
            rejects(lambda: owner.seal_engineering(wrong_result, **options), "stock-engineering-full-geometry-aggregate-replay")
            wrong_label = replace(passed.key[0], correct_option_index=1)
            bad_labels = (case, replace(passed, key=(wrong_label, *passed.key[1:]))), *roster[1:]
            rejects(lambda: owner.seal_engineering(bad_labels, **options), "stock-engineering-table-label-rejoin")
            repeated_id = roster[0], (replace_namespace(roster[1][0], component=case.component), roster[1][1]), *roster[2:]
            rejects(lambda: owner.seal_engineering(repeated_id, **options), "stock-engineering-candidate-lineage")


def replace_namespace(original, **updates):
    return SimpleNamespace(**(vars(original) | updates))


if __name__ == "__main__":
    fixture()
    print("Generated WikiSQL engineering draw, exact HMAC, blind shard and owner-label fixtures passed.")
