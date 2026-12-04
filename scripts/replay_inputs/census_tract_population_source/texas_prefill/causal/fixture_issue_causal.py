"""Invented Texas counties, exact tokenizer, and isolated discovery custody."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys

import issue_texas_prefill as old
from fixture_issue_texas_prefill import invented_rows
import issue_causal_role as issue
from qualify_causal import ANSWER_IDS, PREFIX_IDS, compile_roles, qualify_registered_grid, select_role


OLD_KEY = bytes(range(32))
NEW_KEY = bytes(reversed(range(32)))


def stop(call, text):
    try:
        call()
    except ValueError as error:
        assert text in str(error), error
    else:
        raise AssertionError(f"expected a closed stop: {text}")


def source_state(ancestor, roles, codec, numerical, authority):
    old_projection = old.TexasProjection(invented_rows(ancestor, 48), {"state": "Texas"})
    earlier = old.nominate(roles, old_projection, {"county_exclusions": [], "tract_exclusions": []}, codec, OLD_KEY)
    released, failures = old.prefill_payload(roles, earlier, codec, OLD_KEY, numerical, authority)
    assert failures == 0
    _, owner = released
    earlier_safe = {"study": old.STUDY, "job_id": issue.PRIOR_JOB, "geometry_pass": True, "model_run": False,
                    "view_count": 1728, "geometry": {"matched_position_counts": [12]*4},
                    "artifacts": {"owner_orientation_sha256": issue.PRIOR_OWNER}}
    reserved = issue.reserved_counties(earlier_safe, json.loads(json.dumps(owner)), roles)
    assert len(reserved) == 48
    poison = json.loads(json.dumps(owner))
    poison["source_families"][-1] = deepcopy(poison["source_families"][0])
    stop(lambda: issue.reserved_counties(earlier_safe, poison, roles), "duplicate")
    return reserved


def fixture(argv):
    ancestor, custody, authority, numerical = old.load_dependencies()
    roles = old.texas_roles()
    codec = numerical.NumericalCodec(Path(argv[0]))
    reserved = source_state(ancestor, roles, codec, numerical, authority)
    roles.STUDY = issue.ROLE_DOMAIN
    projection = old.TexasProjection(invented_rows(ancestor, 96), {"state": "Texas", "model_run": False})
    discovery, confirmation, audit = select_role(roles, projection, codec, NEW_KEY, reserved,
                                                  candidate_limit=8, max_tokens=160)
    assert audit["source_passed"] and audit["selected_families"] == 48 and audit["matched_position_counts"] == [12]*4
    assert audit["counts"]["reserved_counties"] == 48
    wire, owner, reserve = compile_roles(roles, NEW_KEY, discovery, confirmation)
    assert len(wire["rows"]) == 864 and len(wire["cases"]) == len(reserve["rows"]) == 24
    assert {row["county"] for row in owner["source_families"]}.isdisjoint(reserved)
    retained_counties = {nominee.candidate.county for _, nominee in confirmation}
    assert retained_counties.isdisjoint(reserved.union(row["county"] for row in owner["source_families"]))
    assert all(set(row) == {"family_id", "target_row", "member_logrecnos", "geometry_sha256"} for row in reserve["rows"])
    assert {row["id"] for row in wire["cases"]}.isdisjoint(row["family_id"] for row in reserve["rows"])
    assert [row["id"] for row in wire["rows"]] == [row["id"] for row in owner["rows"]]
    by_id = {row["id"]: row for row in wire["rows"]}
    gold = {row["id"]: row for row in owner["rows"]}
    for item in wire["cases"]:
        assert len(item["pairs"]) == 54
        assert len(set(edge["id"] for edge in item["pairs"])) == 54
        assert item["answer_prefix_start"]+1 == item["answer_readout_index"]
        changes_by_stratum = {"target_swap": 0, "equal_target_swap": 0}
        for edge in item["pairs"]:
            a, b = edge["left"], edge["right"]
            left, right = by_id[a], by_id[b]
            assert left["case_id"] == right["case_id"] == item["id"]
            assert set(left) == {"id", "case_id", "input_ids"}
            assert gold[a]["menu_order"] == gold[b]["menu_order"]
            assert left["input_ids"][-2:] == right["input_ids"][-2:] == PREFIX_IDS
            assert len(left["input_ids"]) == len(right["input_ids"]) == item["answer_readout_index"]+1
            lhs, address, options, label = roles.independent_read(codec.user_text(left["input_ids"][:-2]))
            rhs, other_addr, other_options, other_label = roles.independent_read(codec.user_text(right["input_ids"][:-2]))
            assert address == other_addr and options == other_options
            assert gold[a]["answer_token_id"] == ANSWER_IDS[label] and gold[b]["answer_token_id"] == ANSWER_IDS[other_label]
            changed = tuple(i for i, loc in enumerate(lhs) if lhs[loc] != rhs[loc])
            assert changed == edge["changed_rows"]
            kind = edge["kind"]
            assert (item["target_row"] in changed) == (kind == "target_swap") == (label != other_label)
            assert all(item["row_spans"][i][1] - item["row_spans"][i][0] ==
                       item["row_spans"][changed[0]][1] - item["row_spans"][changed[0]][0] for i in changed)
            changes_by_stratum[kind] += 1
        assert changes_by_stratum == {"target_swap": 36, "equal_target_swap": 18}

    position, nominee = discovery[0]
    views = roles.render_family(nominee.candidate, position, NEW_KEY)
    direct = roles.qualify_grid(views, codec, max_tokens=160)
    good = qualify_registered_grid(roles, roles.qualify_grid, views, codec, max_tokens=160)
    assert good.row_spans[-1][1] < good.preoption_index
    start = good.row_spans[0][0]

    class BadBoundary:
        def encode(self, text):
            original = codec.encode(text)
            offsets = list(original.offsets)
            low, high = offsets[start]
            offsets[start] = (low-1, high)
            return replace(original, offsets=tuple(offsets))

        def prefill(self, text, ids):
            return codec.prefill(text, ids)

    stop(lambda: qualify_registered_grid(roles, lambda *args, **kwargs: direct, views, BadBoundary(), max_tokens=160),
         "whole_row_not_exact_token_span")
    stop(lambda: compile_roles(roles, NEW_KEY, discovery, confirmation[:-1]), "both balanced")
    with TemporaryDirectory() as temporary:
        output = Path(temporary)
        args = SimpleNamespace(out=output, job="1234", protocol_sha256="a"*64, stage_sha256="b"*64)
        safe, digest = issue.publish(args, custody, projection.audit, len(reserved), audit, (wire, owner, reserve))
        receipt = json.loads(safe.read_bytes())
        assert old.sha(safe.read_bytes()) == digest and receipt["geometry_pass"] and receipt["confirmation_views_issued"] == 0
        assert not receipt["stock_predictions_opened"] and receipt["excluded_prior_counties"] == 48
        for child in (safe.parent / "discovery-worker/wire.private.json",
                      safe.parent / "discovery-owner/orientation.private.json",
                      safe.parent / "confirmation-owner/reservation.private.json"):
            assert child.is_file() and child.stat().st_mode & 0o777 == 0o600
        assert not (safe.parent / "confirmation-worker").exists()
        encoded = safe.read_text()
        assert all(row["id"] not in encoded for row in wire["rows"])
        assert all(row["family_id"] not in encoded for row in reserve["rows"])
        closed_args = SimpleNamespace(out=output, job="1235", protocol_sha256="a"*64, stage_sha256="b"*64)
        failed, _ = issue.publish(closed_args, custody, projection.audit, len(reserved), {"source_passed": False}, None)
        assert [row.name for row in failed.parent.iterdir()] == ["issuance.safe.json"]
        assert json.loads(failed.read_bytes())["committed_artifacts"] == {}


if __name__ == "__main__":
    fixture(sys.argv[1:])
    print("invented Texas reservation, exact row spans, 864 discovery views and both transposition orbits passed")
