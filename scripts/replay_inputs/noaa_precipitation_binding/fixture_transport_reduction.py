"""Generated NOAA transport grading, preference, and owner admission checks."""

from argparse import Namespace
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fixture_development_reader_reduction import generated as generated_baseline
from materialize_development import encode, write_private
from qualify import digest
import reader_tokens as base
import reduce_development_reader as owner
import reduce_transport_reader as reducer
import run_transport_reader as worker
import transport_tokens as transport


def generated(full_last=6):
    previous, _, grade, evidence, requests, _ = generated_baseline(full_last)
    grade_by_id = {row["view_id"]: row for row in grade["views"]}
    rows, records = [], []
    native_widths = {}
    for source in previous["records"]:
        presentations, margins = {}, {}
        wet = grade_by_id[source["id"]]["answer_endpoint"] == "at_least_1_mm"
        perfect = [2., -2.] if wet else [-2., 2.]
        for j, (arm, (_, _, control)) in enumerate(transport.ARMS.items()):
            pair = [[*base.USER_PREFIX, 800 + 2*j + i, *base.ASSISTANT_SUFFIX] for i in range(2)]
            presentations[arm] = pair
            native_widths[arm] = {str(len(pair[0])): 224}
            if arm.startswith("decimal_literal"):
                values = source["margins"][control]
            elif arm.startswith("decimal_letter"):
                values = perfect
            elif arm.startswith("spaced_literal"):
                values = [2., -2.]  # always Yes, despite swapping its displayed position
            else:
                values = [-2., -2.]  # always A
            margins[arm] = values
        rows.append({"id": source["id"], "presentations": presentations})
        records.append({"id": source["id"], "margins": margins})

    pins = {"evidence_sha256": digest(encode(evidence)), "requests_sha256": digest(encode(requests)),
            "tokenizer_sha256": base.TOKENIZER_PIN, "tokenizer_config_sha256": base.CONFIG_PIN,
            "base_renderer_sha256": transport.BASE_RENDERER_SHA256,
            "transport_renderer_sha256": sha256(Path(transport.__file__).read_bytes()).hexdigest()}
    wire = {"study": transport.STUDY, "pins": pins, "protocol_sha256": transport.PROSPECT_SHA256,
            "display_token_ids_by_order": worker.display_tokens(), "semantic_answer_order": worker.semantic_orders(),
            "native_width_histograms": native_widths, "rows": rows}
    wire_sha = digest(encode(wire))
    raw = {"study": worker.SCORE_STUDY, "wire_sha256": wire_sha, "source_pins": pins,
           "protocol_commit": transport.PROSPECT_COMMIT, "protocol_sha256": transport.PROSPECT_SHA256,
           "model_receipt_sha256": worker.MODEL_RECEIPT, "primary_cell": transport.PRIMARY,
           "gpu": "Generated GPU", "job": "4242", "native_width_histograms": native_widths,
           "display_token_ids_by_order": worker.display_tokens(), "semantic_answer_order": worker.semantic_orders(),
           "independent_role_opened": False, "records": records}
    return raw, wire, grade, evidence, requests, wire_sha


def reject(call, phrase):
    try:
        call()
    except ValueError as error:
        assert phrase in str(error), str(error)
    else:
        raise AssertionError("a changed source, wire, or score was accepted")


def check_decisions():
    data = generated()
    result = reducer.reduce(*data)
    primary = result["cohorts"]["diagnostic"]["cells"]["decimal_literal"]["controls"]
    assert result["decision"] == "competence_pass" and all(result["criteria"].values())
    assert primary["target_only"]["strict_contexts"]["correct"] == 12
    assert primary["full"]["strict_contexts"]["correct"] == 10
    assert primary["full"]["pooled_presentations"]["correct"] == 101
    assert [point["correct"] for point in primary["full"]["per_order"]] == [52, 49]
    assert all(item["queries"] == 14 and item["pooled_presentations"]["total"] == 28
               for item in primary["full"]["by_scope"].values())
    assert sum(item["pooled_presentations"]["correct"] for item in primary["full"]["by_scope"].values()) == 101
    assert set(result["cohorts"]) == {"diagnostic", "filler"}
    assert set(result["cohorts"]["filler"]["cells"]) == set(transport.CELLS)

    diag = result["cohorts"]["diagnostic"]["cells"]
    letters = diag["spaced_letter"]["controls"]["full"]["observed_choice_preference"]
    assert letters["response_token_choices"] == {"A": 112, "B": 0}
    assert letters["semantic_answer_choices"] == {"No": 56, "Yes": 56}
    spoken = diag["spaced_literal"]["controls"]["full"]["observed_choice_preference"]
    assert spoken["response_token_choices"] == spoken["semantic_answer_choices"] == {"No": 0, "Yes": 112}
    assert [(row["first"], row["second"]) for row in spoken["per_order"]] == [(0, 56), (56, 0)]

    stopped = reducer.reduce(*generated(full_last=5))
    assert stopped["decision"] == "competence_stop"
    assert stopped["criteria"] == {"target_only_strict_at_least_12_of_14": True,
                                   "full_strict_at_least_10_of_14": True,
                                   "full_pooled_at_least_90_percent": False}
    assert stopped["cohorts"]["diagnostic"]["cells"]["decimal_letter"]["controls"]["full"]["strict_contexts"]["correct"] == 14

    raw, *other = deepcopy(data)
    raw["records"][0]["margins"]["decimal_literal.full"][1] = -0.
    tied = reducer.reduce(raw, *other)
    score = tied["cohorts"]["diagnostic"]["cells"]["decimal_literal"]["controls"]["full"]
    assert score["strict_contexts"]["correct"] == 9 and score["pooled_presentations"]["correct"] == 100
    assert score["tied_presentations"] == score["observed_choice_preference"]["ties"] == 1

    raw, *other = deepcopy(data)
    raw["records"][-1]["margins"]["decimal_literal.full"][0] = float("nan")
    reject(lambda: reducer.reduce(raw, *other), "finite raw mirror margins")
    raw, *other = deepcopy(data)
    raw["records"].reverse()
    reject(lambda: reducer.reduce(raw, *other), "worker wire order")
    raw, *other = deepcopy(data)
    del raw["records"][0]["margins"]["spaced_letter.full"]
    reject(lambda: reducer.reduce(raw, *other), "missing or unexpected fields")
    raw, *other = deepcopy(data)
    raw["semantic_answer_order"] = [["Yes", "No"], ["No", "Yes"]]
    reject(lambda: reducer.reduce(raw, *other), "registered NOAA transport")
    assert b'"view_id"' not in encode(result) and b'"context_id"' not in encode(result) and b'"margins"' not in encode(result)
    return data


def check_custody(data, root):
    raw, wire, grade, evidence, requests, wire_sha = data
    release = root / "release"
    release.mkdir(mode=0o700)
    for leaf in ("worker", "custody"):
        (release / leaf).mkdir(mode=0o700)
    docs = {"worker/evidence.json": evidence, "worker/requests.json": requests, "custody/grade_key.json": grade}
    for name, document in docs.items():
        write_private(release / name, encode(document))
    pins = {name: digest(encode(document)) for name, document in docs.items()}
    pins["custody/source_key.json"] = "0" * 64  # not read by the owner grader
    manifest = {"protocol": owner.RELEASE_PROTOCOL, "release_created": True, "world": "observed",
                "pre_value_metadata_sha256": owner.METADATA_SHA256, "public_capacity_sha256": owner.CAPACITY_SHA256,
                "metadata_packet_set_sha256": owner.PACKET_SET_SHA256, "assignment_sha256": owner.ASSIGNMENT_SHA256,
                "ordered_roster_sha256": owner.ROSTER_SHA256, "complete_contexts": 28, "individual_query_views": 112,
                "verified_response_packets": 18, "verified_response_bytes": 1074932, "output_sha256": pins}
    write_private(release / "custody/release.private.json", encode(manifest))
    raw_path, wire_path = root / "raw.json", root / "wire.json"
    write_private(raw_path, encode(raw))
    write_private(wire_path, encode(wire))
    args = Namespace(raw_scores=raw_path, raw_sha256=digest(encode(raw)), wire=wire_path, wire_sha256=wire_sha,
                     release_dir=release, release_sha256=digest(encode(manifest)),
                     grade_key_sha256=pins["custody/grade_key.json"], output=root / "pass.safe.json")
    with patch.object(worker, "WIRE_SHA256", wire_sha), patch.multiple(
            owner, EVIDENCE_PIN=pins["worker/evidence.json"], REQUESTS_PIN=pins["worker/requests.json"]):
        reducer.run(args)
        safe = json.loads(args.output.read_bytes())
        assert safe["decision"] == "competence_pass" and safe["source_grade_key_sha256"] == args.grade_key_sha256
        assert args.output.stat().st_mode & 0o777 == 0o600
        args.output = root / "changed.safe.json"
        for path, document in ((raw_path, raw), (wire_path, wire), (release / "custody/grade_key.json", grade)):
            path.write_bytes(encode(document) + b" ")
            reject(lambda: reducer.run(args), path.name)
            assert not args.output.exists()
            path.write_bytes(encode(document))
        args.grade_key_sha256 = "0" * 64
        reject(lambda: reducer.run(args), "separately sealed grade-key")
        assert not args.output.exists()


if __name__ == "__main__":
    with patch.object(owner, "BOOTSTRAP_DRAWS", 500), TemporaryDirectory() as temp:
        check_custody(check_decisions(), Path(temp))
    print("Generated NOAA transport primary pass/stop, tie/scope/choice counts and SHA-256 custody checks passed.")
