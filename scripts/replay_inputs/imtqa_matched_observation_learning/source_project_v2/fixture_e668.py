"""Generated E668 source replay, independent roster, and custody tests."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
import tempfile

import project_e668 as p
import fixture_e666 as f


def configured():
    data, old = f.generated_case()
    raw = f.bodies_from(data, old)
    capacity = p.e666.audit(raw, old, set(), {})
    capacity["source_sha256_by_fixed_object"] = {name: p.g.sha256(b) for name, b in raw.items()}
    floors = capacity["role_capacities"]
    geometry = {}
    for role in p.ROLES:
        t = floors[role]
        geometry[role] = {
            "banks": t["tables"],
            "requests": t["endpoints"] if role == "assessment" else t["labeled_observations_per_arm"],
            "candidate_occurrences": t["complete_candidate_occurrences" if role == "assessment"
                                       else "complete_query_candidate_occurrences_per_arm"],
            "gadgets": None if role == "assessment" else t["gadgets"],
        }
    protocol = b"generated prospect; no owner source permitted\n"
    mocked_lock = {"study": p.STUDY, "scope": "fit-tune-and-blind-assessment",
                   "protocol_sha256": p.g.sha256(protocol),
                   "e666_stage_sha256": "1" * 64, "e666_capacity_sha256": "2" * 64,
                   "e665_stage_sha256": "3" * 64, "native_expected_geometry": geometry,
                   "native_expected_components": {r: t["components"] for r, t in floors.items()}}
    return raw, old, capacity, mocked_lock, protocol


def fail(code, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except p.g.ScopeStop as err:
        assert str(err) == code, (str(err), code)
    else:
        raise AssertionError("missing generated refusal " + code)


def test_source_replay():
    raw, old, capacity, lock, protocol = configured()
    a = bytes(range(32))
    roles, ancestry = p.token_independent_source_payload(raw, old, set(), {}, capacity, a)
    again = p.token_independent_source_payload(raw, old, set(), {}, capacity, a)
    p.verify_all_roles(roles, ancestry, lock)
    assert p.wire([roles, ancestry]) == p.wire(again)
    new_packet, _ = p.token_independent_source_payload(raw, old, set(), {}, capacity, a[::-1])
    assert roles["assessment"][0]["requests"] != new_packet["assessment"][0]["requests"]

    for role in ("fit", "tune"):
        candidates, labels, held = roles[role]
        assert held is None
        edges = p.supervision_edges(candidates, labels)
        row, col, mixed = [edges[arm] for arm in p.ARMS]
        assert [(q, g) for q, g, _ in row] == [(q, g) for q, g, _ in col]
        assert [(q, g) for q, g, _ in col] == [(q, g) for q, g, _ in mixed]
        assert [n for _, _, n in row] != [n for _, _, n in col]
        for index, record in enumerate(labels["gadgets"]):
            pair = slice(2 * index, 2 * index + 2)
            assert Counter(n for _, _, n in row[pair]) == Counter(n for _, _, n in col[pair])
            assert mixed[pair] == (row if record["mixed_lane"] == "row" else col)[pair]

    fit_packet, fit_labels, _ = roles["fit"]
    invalid = deepcopy(fit_labels)
    invalid["gadgets"][0]["mixed_lane"] = "column"
    fail("e668-sealed-whole-gadget-mixed-lanes", p.supervision_edges, fit_packet, invalid)
    invalid = deepcopy(fit_labels)
    invalid["gadgets"][0]["column_rivals"] = invalid["gadgets"][0]["row_rivals"]
    fail("e668-gadget-exact-same-bank", p.supervision_edges, fit_packet, invalid)
    invalid = deepcopy(fit_labels)
    invalid["gadgets"][0]["row_rivals"][0] = invalid["gadgets"][0]["gold"][0]
    fail("e668-gadget-exact-same-bank", p.supervision_edges, fit_packet, invalid)

    held, supervised, key = roles["assessment"]
    assert supervised is None
    assert p.check_held_key(key, held) == 2
    invalid_held = deepcopy(held)
    invalid_held["requests"][0]["rivals"] = [0, 1]
    fail("e668-blind-request-schema", p.candidate_geometry, invalid_held)
    invalid_held = deepcopy(held)
    invalid_held["banks"][0]["passages"].pop()
    fail("e668-role-cross-verified-geometry", p.verify_all_roles,
         {**roles, "assessment": (invalid_held, None, key)}, ancestry, lock)

    # Independent true document reconstruction from fabricated source scalars.
    source_banks = {row["table_id"]: row for row in p.g.decode(raw["test_tables.json"])}
    inside = {x["bank"]: x for x in ancestry["assessment"]["banks"]}
    for bank in held["banks"]:
        source = source_banks[inside[bank["bank"]]["table_id"]]
        vals = source["chinese_cell_value_list"]
        grid = source["cell_ID_matrix"]
        expected = []
        for r, line in enumerate(grid):
            for c, x in enumerate(line):
                v = [vals[x], vals[line[0]] if r and c else None, vals[grid[0][c]] if r and c else None]
                expected.append("passage: " + json.dumps(dict(zip(("cell", "row", "column"), v)),
                                                            ensure_ascii=False, separators=(",", ":")))
        assert bank["passages"] == expected
    return roles, ancestry, capacity, lock, protocol


def test_files_and_key_gate(roles, ancestry, capacity, lock, protocol):
    stage = "8" * 64
    proto = lock["protocol_sha256"]
    secret = bytes(range(32))
    with tempfile.TemporaryDirectory(prefix="e668-source-generated-") as td:
        path = Path(td)
        prospect, auth = path / "protocol.md", path / "authorization.json"
        prospect.write_bytes(protocol)
        permit = {"study": p.STUDY, "status": "approved-owner-local-projection",
                  "scope": lock["scope"], "source_stage_sha256": stage,
                  "protocol_sha256": proto, "e666_capacity_sha256": lock["e666_capacity_sha256"],
                  "no_remote_transfer": True}
        rejected = p.private_claim(auth, {**permit, "no_remote_transfer": False})
        fail("e668-explicit-owner-authorization", p.authorize, prospect, proto, auth,
             rejected["sha256"], stage, lock)
        auth.unlink()
        claim = p.private_claim(auth, permit)
        protocol_fields = p.authorize(prospect, proto, auth, claim["sha256"], stage, lock)
        fail("e668-frozen-owner-protocol-pin", p.authorize, prospect, "0" * 64, auth,
             claim["sha256"], stage, lock)
        bindings = p.source_bindings(lock, stage, protocol_fields)
        summary = p.publish_projection(path / "projection", roles, ancestry, capacity, secret, bindings, lock)
        worker = path / "projection" / "worker"
        owner = path / "projection" / "owner" / "assessment"
        for role in p.ROLES:
            p._load_worker(worker / role, summary["worker_role_receipt_sha256"][role], role, stage, proto, lock)
        held_pin = summary["worker_role_receipt_sha256"]["assessment"]
        receipt, candidates, labels = p._load_worker(worker / "assessment", held_pin, "assessment",
                                                    stage, proto, lock)
        assert labels is None and {x.name for x in (worker / "assessment").iterdir()} == {
            p.ROLE_RECEIPT, p.CANDIDATES,
        }
        before_key = summary["assessment_owner_receipt_sha256"]
        held_key_safe, key = p._load_held_owner(owner, before_key, receipt, held_pin, candidates, lock)
        assert held_key_safe["assessment_components"] == 2
        assert key == roles["assessment"][2]
        fail("e668-held-owner-role-custody", p._load_held_owner, owner, before_key, receipt, "f" * 64,
             candidates, lock)
        translated = (worker / "assessment") / p.SUPERVISION
        translated.write_bytes(b'["inadmissible-key"]')
        fail("e668-worker-role-file-scope", p._load_worker, worker / "assessment", held_pin,
             "assessment", stage, proto, lock)


def test_merged_inventory():
    n = {
        "table_id": "fabricated-merge", "table_type": "hierarchical", "file_name": "generated",
        "cell_ID_matrix": [[0, 1, 1, 2], [3, 4, 4, 5], [6, 7, 8, 9]],
        "chinese_cell_value_list": ["", "甲时", "乙时", "原行", "合并值", "其他值",
                                    "新行", "另一", "又一", "最后"],
        "english_cell_value_list": [""] * 10,
        "row_attribute": [3, 6], "row_index": [], "column_attribute": [1, 2], "column_index": [],
    }
    table = p.g.parse_table(n, {"hierarchical"})
    rendered, _ = p.e665.carrier(table, n["chinese_cell_value_list"])
    attached = rendered[1]
    assert len(attached) == 10 and sum(row[0] == "合并值" for row in attached) == 1
    assert attached[4] == ["合并值", "原行", "甲时"]
    assert attached[0] == ["", None, None]
    assert attached[1] == ["甲时", None, None]


def test_persisted_capacity_comparison():
    raw, previous, _, _, _ = configured()
    replay = p.e666.audit(raw, previous, set(), {})
    receipt = p.g.decode(p.g.canonical_json({
        **replay, "source_manifest_sha256": "8" * 64,
    }))
    old_differences = {name for name, value in replay.items() if receipt.get(name) != value}
    key = "project_component_table_size_histogram"
    assert old_differences == {key}
    assert all(type(k) is int for k in replay[key])
    assert all(type(k) is str for k in receipt[key])
    p.exact_capacity_replay(receipt, replay)

    varying_digits = deepcopy(replay)
    varying_digits[key] = Counter({2: 3, 10: 1})
    sealed = p.g.decode(p.g.canonical_json(varying_digits))
    assert p.g.canonical_json(varying_digits) != p.g.canonical_json(sealed)
    assert p.audit_replay_bytes(varying_digits) == p.audit_replay_bytes(sealed)
    p.exact_capacity_replay(sealed, varying_digits)

    for changed in (
        {**sealed, key: {"2": 3, "10": 2}},
        {**sealed, "complete_capacity_passed": 1},
        {name: value for name, value in sealed.items() if name != key},
    ):
        fail("e668-complete-e666-source-audit-replay", p.exact_capacity_replay, changed, varying_digits)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--emit", type=Path, required=True)
    args = cli.parse_args()
    roles, ancestry, capacity, lock, protocol = test_source_replay()
    test_files_and_key_gate(roles, ancestry, capacity, lock, protocol)
    test_merged_inventory()
    test_persisted_capacity_comparison()
    output = {"status": "generated-source-fixture-pass", "project_role_geometry": lock["native_expected_geometry"],
              "exact_source_gadget_replayed": True,
              "e666_persisted_histogram_and_all_other_fields_replayed_exact": True, "complete_view_independently_rendered": True,
              "merged_and_blank_original_cells_preserved": True,
              "owner_role_receipts_and_held_key_receipts_cross_authenticated": True,
              "forbidden_held_membership_and_supervision_rejected": True,
              "whole_gadget_marginals_independently_replayed": True,
              "original_author_cases_or_model_opened": False}
    with args.emit.open("xb") as out:
        out.write(p.g.canonical_json(output))


if __name__ == "__main__":
    main()
