"""In-memory seal for the registered balanced WikiSQL reader engineering role."""

from dataclasses import dataclass
from hashlib import sha256
from hmac import digest as hmac_digest
import json
import re

import paired_reader_render as render


PROTOCOL = "e1c34ebddfe19f92418b6aa3ec057baed3b74ddd77dacfd7a555eb90825dae98"
GEOMETRY = "197a7d85e183c18e8aa581c4558fd2a918007ba09e275e09f3f223768fc96f78"
LAYOUT_PROTOCOL = "5bd44416965c3927a7eed43ac1f03f20bc5ea30fbcebcbe6ac4b7347cc1f7c94"
CAPACITY = "068c765b7105fff5d627f58676d8e4f76f54530368c8576648d87c56322f7cbe"
TOKENIZER = "c05a3c2174e9edd5be19dc5a0748c42a9037bec2811ce062728bfd71f8702d78"
TOKENIZER_CONFIG = "f5ab4e87761aa98ebf26583956c4a1b74e2bbbff61ab13d5879e68106ff4dc94"
RENDERER = "f4cd9319cdb74acf1c35ee8742286abd3be9c2f155f6c7eb087363f70bd7a8ae"
PROJECTION = "42f7680eb9ba0012771ca8ed80bc0e68d3934ca2b65a979c3b5a78df69464d77"
GEOMETRY_WORKER = "ffbdfb0d785ad2f31638aafe2d20ee12ffa2c88be03468dee9ad36b0962aaf45"
STUDY = "kam-wikisql-singleton-stock-engineering-seal-v1"
WIRE_STUDY = "kam-wikisql-singleton-stock-worker-wire-v1"
KEY_STUDY = "kam-wikisql-singleton-stock-owner-key-v1"
COMPONENT_DOMAIN = b"kam-wikisql-singleton-stock-component-v1"
DRAW_DOMAIN = b"kam-wikisql-singleton-stock-draw-v1"
CASE_DOMAIN = b"kam-wikisql-singleton-stock-case-v1"
TABLE_VIEW_DOMAIN = b"kam-wikisql-singleton-stock-table-view-v1"
NEUTRAL_VIEW_DOMAIN = b"kam-wikisql-singleton-stock-neutral-view-v1"
STRATA = ("same_question_shell", "complement")
PASSED = {"same_question_shell": 46, "complement": 39}
WORLD = ("original", "swapped")
ORDERS = ((0, 1), (1, 0))
TOKENS = (32, 33)
PER_SHARD_STRATUM = 4
SHARDS = 3
SHA = re.compile(r"[a-f0-9]{64}\Z", flags=re.ASCII)
FALSE_FLAGS = ("official_test_members_decoded", "prompts_or_case_ids_exported", "model_scored", "role_drawn")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def sha(payload):
    return sha256(payload).hexdigest()


def pin(value):
    return type(value) is str and SHA.fullmatch(value) is not None


def keyed(secret, domain, payload):
    return hmac_digest(secret, domain + b"\0" + payload, "sha256")


@dataclass(frozen=True)
class RoleSeal:
    shards: tuple[bytes, bytes, bytes]
    owner_key: bytes
    safe: bytes


def public_geometry(geometry_bytes, protocol_bytes):
    require(type(protocol_bytes) is bytes and sha(protocol_bytes) == PROTOCOL, "stock-engineering-protocol-mismatch")
    require(type(geometry_bytes) is bytes and 0 < len(geometry_bytes) <= 50_000 and sha(geometry_bytes) == GEOMETRY,
            "stock-engineering-parent-geometry-mismatch")
    previous = json.loads(geometry_bytes)
    lineage = {"study": "kam-wikisql-singleton-reader-token-geometry-v1", "layout_protocol_sha256": LAYOUT_PROTOCOL,
               "train_capacity_sha256": CAPACITY, "tokenizer_sha256": TOKENIZER,
               "tokenizer_config_sha256": TOKENIZER_CONFIG, "tokenizer_library_version": "0.22.2",
               "renderer_sha256": RENDERER, "projection_sha256": PROJECTION, "worker_sha256": GEOMETRY_WORKER,
               "source_capacity_replayed_byte_exact": True, **dict.fromkeys(FALSE_FLAGS, False)}
    require(set(previous) == lineage.keys() | {"reader_geometry"} and canonical(previous) == geometry_bytes
            and all(previous[key] == value for key, value in lineage.items())
            and previous["source_capacity_replayed_byte_exact"] is True and all(previous[key] is False for key in FALSE_FLAGS),
            "stock-engineering-parent-geometry-lineage")
    geometry = previous["reader_geometry"]
    require(geometry["assigned"] == 143 and geometry["qualified"] == 85 and geometry["source_geometry_pass"] is True
            and geometry["candidate_or_role_issued"] is False and geometry["model_run"] is False
            and {stratum: counts["qualified"] for stratum, counts in geometry["by_stratum"].items()} == PASSED,
            "stock-engineering-parent-geometry-decision")
    return geometry


def decoder_words(view):
    words = view.input_ids
    require(type(words) is tuple and 10 <= len(words) < render.MAX_LENGTH
            and all(type(word) is int and 0 <= word < render.VOCAB_SIZE for word in words)
            and words[:len(render.NATIVE_USER_TOKENS)] == render.NATIVE_USER_TOKENS
            and words[-len(render.NATIVE_ASSISTANT_TOKENS):] == render.NATIVE_ASSISTANT_TOKENS,
            "stock-engineering-invalid-native-token-array")
    return list(words)


def presentation(view):
    require(type(view.question_index) is int and view.question_index in (0, 1)
            and type(view.option_order) is tuple and len(view.option_order) == 2
            and all(type(option) is int for option in view.option_order) and view.option_order in ORDERS,
            "stock-engineering-native-presentation-key")
    return view.question_index, view.option_order


def decoded_outcome(case, outcome):
    """Independently validate row joins and label algebra without reading prompt text."""
    require(len(outcome.wire) == len(outcome.key) == 8 and len(outcome.neutral_wire) == 4,
            "stock-engineering-view-count")
    observed, table, neutral = {}, [], []
    expected = {(world, question, order) for world in WORLD for question in range(2) for order in ORDERS}
    require(type(case.target_rows) is tuple and len(case.target_rows) == 2 and case.target_rows[0] != case.target_rows[1]
            and all(type(row) is int and 0 <= row for row in case.target_rows), "stock-engineering-original-row-authority")
    for view, answer in zip(outcome.wire, outcome.key, strict=True):
        require(isinstance(view, render.WireView) and isinstance(answer, render.KeyView)
                and view.world in WORLD, "stock-engineering-table-view-type")
        question, order = presentation(view)
        identity = view.world, question, order
        correct = order.index(question if view.world == "original" else 1-question)
        require(identity not in observed and (answer.world, *presentation(answer)) == identity
                and type(answer.selected_original_row) is int and answer.selected_original_row == case.target_rows[question]
                and type(answer.correct_option_index) is int and answer.correct_option_index == correct
                and type(answer.correct_output_token_id) is int and answer.correct_output_token_id == TOKENS[correct],
                "stock-engineering-table-label-rejoin")
        observed[identity] = answer.correct_output_token_id
        table.append((view.world, question, order, decoder_words(view)))
    require(set(observed) == expected, "stock-engineering-table-geometry-roster")
    seen = set()
    for view in outcome.neutral_wire:
        require(isinstance(view, render.WireView) and view.world == "neutral", "stock-engineering-neutral-view-type")
        identity = presentation(view)
        require(identity not in seen, "stock-engineering-duplicated-neutral-view")
        seen.add(identity)
        question, order = identity
        labels = {world: observed[world, question, order] for world in WORLD}
        require(set(labels.values()) == set(TOKENS), "stock-engineering-neutral-label-complement")
        neutral.append((question, order, decoder_words(view)))
    require(seen == {(question, order) for question in range(2) for order in ORDERS}, "stock-engineering-neutral-roster")
    return table, neutral, observed


def replay_geometry(cases_and_outcomes, frozen):
    roster = tuple(cases_and_outcomes)
    components, priorities = set(), set()
    replay, qualified = [], []
    for case, outcome in roster:
        require(pin(case.component) and case.component not in components and type(case.identical_question_shell) is bool
                and type(case.priority) is tuple and len(case.priority) == 2 and type(case.priority[0]) is bool
                and pin(case.priority[1]) and case.priority not in priorities, "stock-engineering-candidate-lineage")
        components.add(case.component)
        priorities.add(case.priority)
        if isinstance(outcome, render.RenderStop):
            replay.append((case.identical_question_shell, outcome))
        else:
            require(isinstance(outcome, render.QualifiedPair), "stock-engineering-unknown-geometry-outcome")
            qualified.append((case, outcome))
            replay.append((case.identical_question_shell, None))
    require(render.summarize_capacity(replay) == frozen, "stock-engineering-full-geometry-aggregate-replay")
    for case, outcome in qualified:
        decoded_outcome(case, outcome)
    return tuple(qualified)


def draw(qualified, secret):
    pools = {name: [] for name in STRATA}
    for case, outcome in qualified:
        ctr = keyed(secret, COMPONENT_DOMAIN, bytes.fromhex(case.component))
        rank = sha256(DRAW_DOMAIN + b"\0" + ctr).digest()
        stratum = STRATA[0] if case.identical_question_shell else STRATA[1]
        pools[stratum].append((rank, ctr, case, outcome))
    require({stratum: len(records) for stratum, records in pools.items()} == PASSED,
            "stock-engineering-qualified-stratum-roster")
    commitments = [item[1] for records in pools.values() for item in records]
    require(len(set(commitments)) == 85, "stock-engineering-keyed-component-collision")
    for records in pools.values():
        records.sort(key=lambda item: item[:2])
    return pools, sha(canonical(sorted(value.hex() for value in commitments)))


def blinded_case(secret, commitment, case, outcome, stratum, shard):
    table, neutral, observed = decoded_outcome(case, outcome)
    case_id = keyed(secret, CASE_DOMAIN, commitment).hex()
    wire, keys = [], []

    def add(domain, dimensions, question, order, words, labels, kind):
        view_id = keyed(secret, domain, commitment + bytes(dimensions)).hex()
        wire.append({"case_id": case_id, "id": view_id, "input_ids": words})
        keys.append({"id": view_id, "kind": kind, "question_index": question, "option_order": list(order),
                     "worlds": list(labels), "gold_token_by_world": labels})

    for world, question, order, words in table:
        add(TABLE_VIEW_DOMAIN, (WORLD.index(world), question, ORDERS.index(order)), question, order, words,
            {world: observed[world, question, order]}, "table")
    for question, order, words in neutral:
        add(NEUTRAL_VIEW_DOMAIN, (question, ORDERS.index(order)), question, order, words,
            {world: observed[world, question, order] for world in WORLD}, "shared_neutral")
    owner = {"case_id": case_id, "component_commitment": commitment.hex(), "shard_index": shard, "stratum": stratum,
             "views": sorted(keys, key=lambda item: item["id"])}
    return wire, owner


def seal_engineering(cases_and_outcomes, *, geometry_bytes, protocol_bytes, key):
    """Replay source geometry and seal one exact private engineering draw. No I/O."""
    require(type(key) is bytes and len(key) == 32, "stock-engineering-owner-key-length")
    frozen = public_geometry(geometry_bytes, protocol_bytes)
    qualified = replay_geometry(cases_and_outcomes, frozen)
    pools, all_commitment = draw(qualified, key)
    shards, owner_cases, metadata = [], [], []
    all_view_ids, all_case_ids = set(), set()
    for shard in range(SHARDS):
        records = []
        start = shard * PER_SHARD_STRATUM
        stop = start + PER_SHARD_STRATUM
        for stratum in STRATA:
            for _, commitment, case, outcome in pools[stratum][start:stop]:
                wire, label = blinded_case(key, commitment, case, outcome, stratum, shard)
                require(label["case_id"] not in all_case_ids, "stock-engineering-case-id-collision")
                all_case_ids.add(label["case_id"])
                records.extend(wire)
                owner_cases.append(label)
        records.sort(key=lambda item: item["id"])
        ids = {item["id"] for item in records}
        require(len(ids) == len(records) == 96 and all_view_ids.isdisjoint(ids), "stock-engineering-wire-roster")
        all_view_ids.update(ids)
        payload = canonical({"study": WIRE_STUDY, "protocol_sha256": PROTOCOL, "shard_index": shard,
                             "option_token_ids": list(TOKENS), "rows": records})
        shards.append(payload)
        metadata.append({"shard_index": shard, "filename": f"shard-{shard}.json", "sha256": sha(payload),
                         "bytes": len(payload), "components": 8, "views": 96})
    require(len(all_case_ids) == len(owner_cases) == 24 and len(all_view_ids) == 288, "stock-engineering-final-role-roster")
    owner = canonical({"study": KEY_STUDY, "protocol_sha256": PROTOCOL, "geometry_receipt_sha256": GEOMETRY,
                       "option_token_ids": list(TOKENS), "cases": sorted(owner_cases, key=lambda item: item["case_id"])})
    safe = canonical({"study": STUDY, "protocol_sha256": PROTOCOL, "geometry_receipt_sha256": GEOMETRY,
                      "train_capacity_sha256": CAPACITY, "tokenizer_sha256": TOKENIZER,
                      "tokenizer_config_sha256": TOKENIZER_CONFIG, "authoritative_geometry_replayed": True,
                      "qualified_source_components": 85, "qualified_source_components_by_stratum": PASSED,
                      "qualified_keyed_roster_sha256": all_commitment, "assigned_components": 24,
                      "assigned_by_stratum": dict.fromkeys(STRATA, 12), "unissued_qualified_components": 61,
                      "table_views": 192, "shared_neutral_views": 96, "owner_draw_secret_sha256": sha(key),
                      "owner_key_sha256": sha(owner), "owner_key_bytes": len(owner), "shards": metadata,
                      "official_test_members_decoded": False, "unissued_prompts_exported": False,
                      "model_scored": False, "worker_contains_owner_orientation": False})
    return RoleSeal(tuple(shards), owner, safe)
