"""Generated-only Texas propagation membership, projection and token-site audit."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
from unittest.mock import patch

from fixture_issue_texas_prefill import invented_rows
from fixture_replication import OLD_CAUSAL_KEY, build_history, demo_archive, export, stop
import issue_replication
import issue_texas_prefill as original
import membership
import projected_complement
import propagation_membership as fourth
from qualify_causal import qualify_registered_grid
import issue_propagation as study


OLD_REPLICATION_KEY = bytes([125])*32
PROPAGATION_KEY = bytes(reversed(range(32)))


def prior_layer8(roles, rows):
    saved_domain = roles.STUDY
    roles.STUDY = issue_replication.ROLE_DOMAIN
    output = []
    for i in range(96, 120):
        group = rows[i*4:i*4+4]
        county = group[0].county
        label = roles.opaque(OLD_REPLICATION_KEY, "family", county)
        output.append({"family": label, "position": i%4, "county": county,
                       "carrier_rows": [vars(t).copy() for t in group[:3]], "foil_row": vars(group[3]).copy()})
    roles.STUDY = saved_domain
    body = export({"study": issue_replication.OWNER_STUDY, "source_families": sorted(output, key=lambda x:x["family"]),
                   "rows": [{"private_label_never_parsed": "owner output"}]})
    return membership.parse_old_family_locators(body, issue_replication.OWNER_STUDY, 24), body


def fixture_projection(ancestor, custody, codec_authority, numerical):
    source, amended = ancestor.load_ancestors()
    roles = original.texas_roles()
    roles.STUDY = membership.CAUSAL_DOMAIN
    context = invented_rows(ancestor, 145)
    ancestry, _ = build_history(roles, context)
    replication, old_body = prior_layer8(roles, context)
    pin = membership.sha(old_body)
    previous_key_pin = membership.sha(OLD_REPLICATION_KEY)
    with TemporaryDirectory() as t:
        root = Path(t)
        private = root / "replication-owner"
        private.mkdir(mode=0o700)
        owner = private / "orientation.private.json"
        owner.write_bytes(old_body)
        owner.chmod(0o600)
        receipt = custody.exclusive_write(root/"issuance.safe.json", {
            "study": issue_replication.STUDY, "job_id": fourth.REPLICATION_JOB,
            "stage_sha256": fourth.REPLICATION_STAGE, "geometry_pass": True,
            "reserved_counts": [48, 24, 24], "families_by_position": [6]*4, "model_views_issued": 864,
            "old_confirmation_role_modified": False, "confirmation_opened_or_regenerated": False,
            "geometry": {"owner_key_sha256": previous_key_pin, "qualified_unissued_counties": 36},
            "artifacts": {"replication_orientation_sha256": pin},
        })
        with patch.multiple(fourth, REPLICATION_RECEIPT=receipt, REPLICATION_OWNER=pin, REPLICATION_KEY=previous_key_pin):
            assert fourth.admit_prior_replication(root) == replication
            owner.write_bytes(old_body+b" ")
            stop(lambda: fourth.admit_prior_replication(root), "fingerprint differs")
    def resolve(old_roles, locators, scope, old_key):
        earlier = membership.resolve(old_roles, locators, scope, old_key)
        return fourth.extend(earlier, replication, locators, scope, OLD_REPLICATION_KEY)

    def projection(store, mutated=False):
        affected = tuple(context[4*x].logrecno for x in (0, 48, 72, 96))
        archive, state, schema = demo_archive(amended, context, poison_reserved=affected,
                                              poison_fresh=(context[-1].logrecno,) if mutated else ())
        with patch.object(projected_complement, "resolve", store):
            return projected_complement.project_authenticated_stream(
                ancestor, source, amended, archive, state, schema, ancestry, roles, OLD_CAUSAL_KEY)
    complement, reserved = projection(resolve)
    assert len(reserved) == 120 and len(complement.tracts) == 100
    assert complement.audit["reserved_tract_population_fields_skipped"] == 480
    assert complement.audit["reserved_tract_population_fields_decoded"] == 0
    assert complement.audit["complement_structurally_qualified_counties"] == 25
    stop(lambda: projection(resolve, mutated=True), "non_ascii_analytically_used_field")

    def wrong_key(old_roles, locators, scope, old_key):
        earlier = membership.resolve(old_roles, locators, scope, old_key)
        return fourth.extend(earlier, replication, locators, scope, b"1"*32)

    stop(lambda: projection(wrong_key), "failed its HMAC")
    return roles, complement, reserved


def fixture(model_root):
    ancestor, custody, codec_authority, numerical = original.load_dependencies()
    roles, complement, reserved = fixture_projection(ancestor, custody, codec_authority, numerical)
    roles.STUDY = study.ROLE_DOMAIN
    codec = numerical.NumericalCodec(model_root)
    suffix = codec_authority.ASSISTANT_SUFFIX
    result = study.nominate(roles, complement, reserved, codec, PROPAGATION_KEY, suffix)
    assert result.audit["matched_position_counts"] == [6]*4 and result.audit["qualified_unissued_counties"] == 1
    packet, main = study.compile_new_role(roles, result, PROPAGATION_KEY, suffix)
    assert packet["study"] == study.WIRE_STUDY and main["study"] == study.OWNER_STUDY
    assert len(packet["cases"]) == 24 and len(packet["rows"]) == 864
    assert [row["id"] for row in packet["rows"]] == [row["id"] for row in main["rows"]]
    assert all(item["county"] not in reserved for item in main["source_families"])
    ids = {row["id"]: row for row in packet["rows"]}
    for case in packet["cases"]:
        assert set(case["late_sites"]) == {"answer_prefix_colon", "last_menu_token"}
        menu, colon = case["late_sites"]["last_menu_token"], case["late_sites"]["answer_prefix_colon"]
        assert len(case["pairs"]) == 54 and case["preoption_index"] < menu < colon == case["answer_readout_index"]
        for edge in case["pairs"]:
            left, right = (ids[edge[k]]["input_ids"] for k in ("left", "right"))
            assert left[menu] == right[menu] and left[colon] == right[colon] == 25
            assert left[menu+1:colon-1] == right[menu+1:colon-1] == suffix
            assert left[case["preoption_index"]+1:] == right[case["preoption_index"]+1:]

    position, nominee = result.assigned[0]
    grid = qualify_registered_grid(roles, roles.qualify_grid, roles.render_family(nominee.candidate, position, PROPAGATION_KEY),
                                   codec, max_tokens=160)
    broken = replace(grid, answer_readout_index=grid.answer_readout_index-1)
    stop(lambda: study.late_sites(roles, broken, suffix), "late_position_not_final_menu")
    cases = deepcopy(packet["cases"])
    assert all("answer_token_id" not in json.dumps(case) for case in cases)
    with TemporaryDirectory() as t:
        root = Path(t)
        args = SimpleNamespace(out=root, job="212", protocol_sha256="a"*64, stage_sha256="b"*64)
        output, pin = study.publish(args, custody, complement, result, (packet, main))
        assert membership.sha(output.read_bytes()) == pin
        safe = json.loads(output.read_bytes())
        assert safe["prior_roles_by_counties"] == [48,24,24,24] and safe["issued_views"] == 864
        assert not safe["old_confirmation_role_modified"] and not safe["old_orientation_label_arrays_decoded"]
        assert {p.name for p in output.parent.iterdir()} == {"propagation-worker", "propagation-owner", "issuance.safe.json"}
        stop(lambda: study.publish(args, custody, complement, result, (packet, main)), "fresh source output")


if __name__ == "__main__":
    fixture(Path(sys.argv[1]))
    print("invented Texas propagation: 120 source exclusions, opaque role replay, 864 views and exact late positions passed")
