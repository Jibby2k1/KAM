"""Generated verification of Texas owner custody, geometry, and paired decisions."""

from copy import deepcopy
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import grade_residual as grade
from fixture_residual import fails, wire
from reduce_residual import CHOICES, effect_summary, stratified_draws, summarize, verify_tape
from residual_worker import SOURCE_STUDY, TAPE_STUDY, WORKER_STUDY, load_native, support_cases
from wire_contract import validate_wire


MENU_VALUES = tuple(permutations((5, 6, 7)))


def score(label, top_matches=True):
    row = [0.]*3
    row[label] = 2.
    return {"choice_logits": row, "top1_token_id": CHOICES[label] if top_matches else 2048}


def arm(label, width, norm):
    audit = {"row_count": width, "changed_rows": width, "frobenius": float(norm), "radial_cosine": 0.5,
             "unchanged_outside_exact": True, "issued_words_exact": True}
    return {"score": score(label), "audit": audit}


def planned(norm, good):
    return {"status": "bracketed", "numerator": int(2**18/norm), "frobenius": 1.0,
            "full_frobenius": float(norm), "cosine_to_full_ray": 1.0 if good else .5,
            "relative_error": 0., "dose_pass": True, "angle_pass": good,
            "same_as_host": False, "fp32_endpoint_words_exact": True}


def fake_outputs(cases, *, stock_bad=(), geometry_bad=(), literal_target_win=True):
    supports, _ = support_cases(cases)
    labels, expected = {}, []
    for ordinal, case in enumerate(cases):
        label_map = {}
        for identifier, words in case.views.items():
            o = words[18]-30
            value = words[case.value_spans[case.target_row][0]]
            label = MENU_VALUES[o].index(value)
            labels[identifier] = case.id, None, MENU_VALUES[o], label, case.target_row
            label_map[identifier] = label
        stock = [{"id": ident, "score": score(label, not (ordinal in stock_bad and i == 0))}
                 for i, (ident, label) in enumerate(label_map.items())]
        edges, accepted = [], 0
        first_target = True
        for edge in case.edges:
            left, right = label_map[edge.left], label_map[edge.right]
            if edge.kind == "equal_target_swap":
                assert left == right
                one = {host: {"combined_nontarget": arm(left, 6, 3.)} for host in ("left", "right")}
                literal = {key: deepcopy(one) for key in ("8",)}
                matched = None
            else:
                assert left != right
                one = {"left": {"target": arm(right if literal_target_win else left, 3, 4.),
                                "changed_nontarget": arm(left, 3, 2.)},
                       "right": {"target": arm(left if literal_target_win else right, 3, 4.),
                                 "changed_nontarget": arm(right, 3, 2.)}}
                literal = {key: deepcopy(one) for key in ("8",)}
                good = not (first_target and ordinal in geometry_bad)
                first_target = False
                plan = {host: {"target": planned(4, good if host == "left" else True), "changed_nontarget": planned(2, True)}
                        for host in ("left", "right")}
                issued = None if not good else {
                    "left": {"target": arm(right, 3, 1.), "changed_nontarget": arm(left, 3, 1.)},
                    "right": {"target": arm(left, 3, 1.), "changed_nontarget": arm(right, 3, 1.)},
                }
                matched = {"eligible": good, "target_frobenius": 1., "planned": plan, "issued": issued,
                           "reason": None if good else "unrepresentable_common_radius_or_direction"}
                accepted += good
            edges.append({"id": edge.id, "literal": literal, "matched_8": matched})
        support = case.id in supports
        expected.append({"id": case.id, "stock": stock, "edges": edges, "support": support,
                         "forward_count": 216 + 4*accepted + (4 if support else 0)})
    return expected, labels, supports


def numeric_fixture(cases):
    scores, labels, support = fake_outputs(cases, stock_bad=range(4), geometry_bad=(4, 5))
    verification = verify_tape(cases, scores, support)
    report = summarize(verification, labels)
    assert report["stock"]["complete_counties"] == 20
    assert report["geometry"]["complete_counties"] == 22
    assert report["intersection"]["complete_counties"] == 18
    assert report["intersection"]["by_target_row"] == [4, 4, 5, 5]
    primary = report["primary_intersection"]
    assert primary["matched"]["matched_target_minus_changed_nontarget"] == {
        "estimate": 4., "simultaneous_95_interval": [4., 4.], "by_target_row": [4.]*4}
    assert primary["literal_pairs"] == 18*36
    assert primary["literal_joint_switched_pairs"] == {"target": 18*36, "changed_nontarget": 0}
    assert all(p == 18*36 for p in (primary["matched_directions"]["all"]["eligible_pairs"],))
    assert report["literal_physical_audit_all_issued"]["8"]["target"]["issued_edits"] == 1728
    assert report["equal_target_all_stock_joint_eligible_pairs"]["8"]["both_retained"]["both_joint"] > 0
    assert report["decision"]["independent_layer8_replication_passed"]
    assert report["decision"]["confirmation_authorized"] is False
    encoded = json.dumps(report, allow_nan=False)
    assert cases[0].id not in encoded and not any(key in encoded for key in ("choice_logits", "input_ids"))

    mismatch, labels, support = fake_outputs(cases, stock_bad=range(4), geometry_bad=range(4, 8))
    closed = summarize(verify_tape(cases, mismatch, support), labels)
    assert closed["stock"]["complete_counties"] == closed["geometry"]["complete_counties"] == 20
    assert closed["intersection"]["complete_counties"] == 16
    assert not closed["decision"]["independent_layer8_replication_passed"]
    assert closed["decision"]["matched_effect_gate"] is None
    failed_switch, labels, support = fake_outputs(cases, literal_target_win=False)
    strict_only = summarize(verify_tape(cases, failed_switch, support), labels)
    assert strict_only["decision"]["matched_effect_gate"] is True
    assert strict_only["decision"]["literal_bidirectional_gate"] is False

    wrong = deepcopy(scores)
    wrong[0]["edges"][0]["literal"]["8"]["left"][next(iter(wrong[0]["edges"][0]["literal"]["8"]["left"]))]["audit"][
        "unchanged_outside_exact"] = False
    fails(lambda: verify_tape(cases, wrong, support), "preserve registered words")
    wrong = deepcopy(scores)
    cell = next(row["matched_8"] for row in wrong[0]["edges"] if row["matched_8"] is not None)
    cell["target_frobenius"] *= 2.
    fails(lambda: verify_tape(cases, wrong, support), "fixed four-arm literal minimum")

    plan = stratified_draws([0, 0, 1, 2, 3])
    stats = effect_summary([[0., 1.], [2., 1.], [3., 4.], [6., 6.], [10., 12.]],
                           plan, ("a", "b"), simultaneous=True)
    assert stats["a"]["estimate"] == 5. and stats["b"]["estimate"] == 5.75
    assert stats["a"]["simultaneous_95_interval"] == [4.75, 5.25]
    return scores, labels


def native_custody_fixture(native, generated, cases):
    scores, _ = numeric_fixture(cases)
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        owner = root/"replication-owner"
        owner.mkdir(mode=0o700)
        result = root/"layer8-native-42"
        result.mkdir(mode=0o700)
        wire_file = root/"wire.private.json"
        wire_pin = native.write_once(wire_file, generated)
        orientation = owner/"orientation.private.json"
        orientation_pin = native.write_once(orientation, {"invented": True})
        issuance = root/"issuance.safe.json"
        issuance_pin = native.write_once(issuance, {
            "study": SOURCE_STUDY, "job_id": grade.SOURCE_JOB, "stage_sha256": grade.SOURCE_STAGE,
            "geometry_pass": True, "reserved_counts": [48,24,24], "families_by_position": [6]*4,
            "model_views_issued": 864, "model_run": False, "prediction_tape_opened": False,
            "confirmation_opened_or_regenerated": False, "old_confirmation_role_modified": False,
            "artifacts": {"replication_wire_sha256": wire_pin, "replication_orientation_sha256": orientation_pin},
        })
        args = SimpleNamespace(wire=wire_file, issuance=issuance, native_helper=root/"native-helper.py", protocol=root/"PROSPECT.md",
                               stage_manifest=root/"SOURCE.sha256", source_stage_sha256="b"*64, stage_sha256="c"*64,
                               protocol_sha256="d"*64, score_job="42", grade_job="43", worker_dir=result, orientation=orientation,
                               out=root/"safe.json", wire_sha256=wire_pin, issuance_sha256=issuance_pin)
        expected, _ = grade.metadata(args, native, cases)
        tape = result/"layer8-replication.private.json"
        fields = expected | {"native_forward_count": sum(x["forward_count"] for x in scores)}
        tape_pin = native.write_once(tape, fields | {"study": TAPE_STUDY, "records": scores})
        args.worker_receipt_sha256 = native.write_once(result/"layer8-worker.safe.json",
            fields | {"study": WORKER_STUDY, "score_tape_sha256": tape_pin})
        with patch.object(grade.worker, "SOURCE_ISSUANCE", issuance_pin), patch.object(grade.worker, "REPLICATION_WIRE", wire_pin), \
                patch.object(grade, "OWNER_PIN", orientation_pin):
            verified, receipt = grade.admit_native(args, native, grade.admit_source(args, native)[0])
            assert verified.forwards == fields["native_forward_count"] and receipt["score_tape_sha256"] == tape_pin
            tape.write_bytes(tape.read_bytes()+b" ")
            fails(lambda: grade.admit_native(args, native, cases), "frozen content digest")


def exact_typed_fixture(model_root):
    from issue_texas_prefill import load_dependencies, texas_roles, TexasProjection
    from fixture_issue_texas_prefill import invented_rows
    from issue_replication import ROLE_DOMAIN, qualify_complement, compile_replication

    ancestor, _, _, numerical = load_dependencies()
    roles = texas_roles()
    roles.STUDY = ROLE_DOMAIN
    codec = numerical.NumericalCodec(model_root)
    key = bytes(range(32))
    projection = TexasProjection(invented_rows(ancestor, 24), {"state": "Texas"})
    prior_counties = {f"48{i:03d}" for i in range(25,121)}
    selection = qualify_complement(roles, projection, prior_counties, codec, key)
    wire_data, orientation = json.loads(json.dumps(compile_replication(roles, selection, key)))
    cases = validate_wire(wire_data)
    ids = [row["id"] for row in wire_data["rows"]]
    labels = grade.admit_labels(orientation, ids, cases, roles, codec)
    assert len(labels) == 864 and len(orientation["source_families"]) == 24
    bad = deepcopy(orientation)
    first = bad["rows"][0]
    choices = [token for token in CHOICES if token != first["answer_token_id"]]
    first["answer_token_id"] = choices[0]
    fails(lambda: grade.admit_labels(bad, ids, cases, roles, codec), "typed lookup")
    fails(lambda: grade.admit_labels(orientation, ids[::-1], cases, roles, codec), "file order")


if __name__ == "__main__":
    source = wire()
    validated = validate_wire(source)
    native_custody_fixture(load_native(Path(sys.argv[1])), source, validated)
    exact_typed_fixture(Path(sys.argv[2]))
    print("invented Texas owner grade: binary score custody, typed source proof, balanced county bootstrap, and both gates passed")
