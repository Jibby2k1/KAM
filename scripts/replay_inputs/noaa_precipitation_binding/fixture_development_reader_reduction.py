"""Exercise NOAA competence pass, threshold stop and sealed source drift with generated data."""

from argparse import Namespace
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from materialize_development import encode, write_private
from qualify import digest
import reduce_development_reader as reducer
from run_development_reader import MODEL_RECEIPT, READER_PROTOCOL, SCORE_STUDY, WIRE_STUDY


def identifier(*parts):
    return digest(encode(parts))


def generated(full_last=6):
    evidence, requests, grades, rows, scored = [], [], [], [], []
    for lane, context_number in product(reducer.LANES, range(14)):
        case_id = identifier("case", lane, context_number)
        observations = []
        limit = {"target_only": (8 if context_number < 12 else 7), "full": (8 if context_number < 10 else 5)}
        if context_number == 13:
            limit["full"] = full_last
        if lane == "filler":
            limit = {"target_only": 4, "full": 6}
        for query, (station, day) in enumerate(product(range(2), repeat=2)):
            view_id = identifier("view", case_id, query)
            obs_id = identifier("obs", case_id, query)
            scope = [station, day]
            wet = bool((station + day) % 2) if lane == "diagnostic" else bool(station)
            observations.append({"observation_id": obs_id, "scope": scope, "amount_tenths": (21 if wet else 0)})
            requests.append({"view_id": view_id, "context_id": case_id, "scope": scope})
            grades.append({"view_id": view_id, "context_id": case_id, "source_lane": lane, "world": "observed",
                           "answer_endpoint": reducer.ENDPOINTS[wet], "evidence_observation_id": obs_id})
            rows.append({"id": view_id, "presentations": {name: [[128000, 301], [128000, 302]] for name in limit}})
            margins = {}
            for name, correct_count in limit.items():
                signed_scores = [2. if (2 * query + i) < correct_count else -2. for i in range(2)]
                margins[name] = [value if wet != bool(i) else -value for i, value in enumerate(signed_scores)]
            scored.append({"id": view_id, "margins": margins})
        evidence.append({"context_id": case_id, "observations": observations})
    evidence, requests, grades = {"contexts": evidence}, {"requests": requests}, {"views": grades}
    pins = {"evidence_sha256": digest(encode(evidence)), "requests_sha256": digest(encode(requests)),
            "tokenizer_sha256": reducer.TOKENIZER_PIN, "tokenizer_config_sha256": reducer.CONFIG_PIN,
            "renderer_sha256": reducer.RENDERER_SHA256}
    wire = {"study": WIRE_STUDY, "rows": rows, "pins": pins, "option_tokens": [32, 33]}
    wire_sha = digest(encode(wire))
    raw = {"study": SCORE_STUDY, "wire_sha256": wire_sha, "source_pins": pins, "protocol_sha256": READER_PROTOCOL,
           "model_receipt_sha256": MODEL_RECEIPT, "gpu": "Generated GPU", "job": "1001", "records": scored}
    return raw, wire, grades, evidence, requests, wire_sha


def reject(call, expected):
    try:
        call()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError("a corrupt or changed development reader input was accepted")


def check_grade():
    passed_data = generated()
    passed = reducer.reduce(*passed_data)
    diag = passed["cohorts"]["diagnostic"]["controls"]
    fill = passed["cohorts"]["filler"]["controls"]
    assert passed["decision"] == "competence_pass" and all(passed["criteria"].values())
    assert diag["target_only"]["strict_contexts"]["correct"] == 12
    assert diag["full"]["strict_contexts"]["correct"] == 10
    assert diag["full"]["pooled_presentations"]["correct"] == 101
    assert diag["full"]["pooled_presentations"]["total"] == 112
    assert diag["full"]["strict_both_order_queries"]["correct"] == 49
    assert [row["correct"] for row in diag["full"]["per_order"]] == [52, 49]
    assert fill["full"]["pooled_presentations"]["correct"] == 84
    assert fill["full"]["strict_contexts"]["correct"] == 0
    assert diag["full"]["pooled_presentations"]["context_bootstrap95_pointwise"][0] < 101/112

    stopped = reducer.reduce(*generated(full_last=5))
    assert stopped["decision"] == "competence_stop"
    assert stopped["criteria"] == {"target_only_strict_at_least_12_of_14": True,
                                   "full_strict_at_least_10_of_14": True,
                                   "full_pooled_at_least_90_percent": False}
    raw, *remaining = deepcopy(passed_data)
    raw["records"][0]["margins"]["full"][0] = -0.
    tied = reducer.reduce(raw, *remaining)
    assert tied["cohorts"]["diagnostic"]["controls"]["full"]["tied_presentations"] == 1
    assert tied["cohorts"]["diagnostic"]["controls"]["full"]["strict_contexts"]["correct"] == 9
    assert tied["decision"] == "competence_stop"

    raw, *remaining = deepcopy(passed_data)
    raw["records"][-1]["margins"]["full"][0] = float("nan")
    reject(lambda: reducer.reduce(raw, *remaining), "two finite")
    raw, *remaining = deepcopy(passed_data)
    raw["records"].reverse()
    reject(lambda: reducer.reduce(raw, *remaining), "wire order")
    raw, wire, grade, evidence, requests, wire_sha = deepcopy(passed_data)
    grade["views"][0]["answer_endpoint"] = "at_least_1_mm"
    reject(lambda: reducer.reduce(raw, wire, grade, evidence, requests, wire_sha), "disagrees")
    raw, wire, grade, evidence, requests, wire_sha = deepcopy(passed_data)
    requests["requests"][1]["scope"] = requests["requests"][0]["scope"]
    reject(lambda: reducer.reduce(raw, wire, grade, evidence, requests, wire_sha), "duplicate")
    assert b'"view_id"' not in encode(passed) and b'"context_id"' not in encode(passed)
    assert b'"margins"' not in encode(passed)
    return passed_data


def check_custody(data, root):
    raw, wire, grade, evidence, requests, wire_sha = data
    release = root / "source"
    release.mkdir(mode=0o700)
    for folder in ("worker", "custody"):
        (release / folder).mkdir(mode=0o700)
    paths = {"worker/evidence.json": evidence, "worker/requests.json": requests,
             "custody/grade_key.json": grade, "custody/source_key.json": {"observations": []}}
    for name, doc in paths.items():
        if name != "custody/source_key.json":
            write_private(release / name, encode(doc))
    pins = {name: digest(encode(doc)) for name, doc in paths.items()}
    manifest = {"protocol": reducer.RELEASE_PROTOCOL, "release_created": True, "world": "observed",
                "pre_value_metadata_sha256": reducer.METADATA_SHA256, "public_capacity_sha256": reducer.CAPACITY_SHA256,
                "metadata_packet_set_sha256": reducer.PACKET_SET_SHA256, "assignment_sha256": reducer.ASSIGNMENT_SHA256,
                "ordered_roster_sha256": reducer.ROSTER_SHA256, "complete_contexts": 28, "individual_query_views": 112,
                "verified_response_packets": 18, "verified_response_bytes": 1074932, "output_sha256": pins}
    write_private(release / "custody/release.private.json", encode(manifest))
    raw_path, wire_path = root / "raw.json", root / "wire.json"
    write_private(raw_path, encode(raw))
    write_private(wire_path, encode(wire))
    args = Namespace(raw_scores=raw_path, raw_sha256=digest(encode(raw)), wire=wire_path, wire_sha256=wire_sha,
                     release_dir=release, release_sha256=digest(encode(manifest)),
                     grade_key_sha256=pins["custody/grade_key.json"], output=root / "valid.safe.json")
    with patch.multiple(reducer, WIRE_SHA256=wire_sha, EVIDENCE_PIN=pins["worker/evidence.json"],
                        REQUESTS_PIN=pins["worker/requests.json"]):
        reducer.run(args)
        receipt = json.loads(args.output.read_bytes())
        assert receipt["decision"] == "competence_pass" and receipt["source_grade_key_sha256"] == args.grade_key_sha256
        assert receipt["wire_option_order"] == [list(reducer.ENDPOINTS), list(reversed(reducer.ENDPOINTS))]
        assert args.output.stat().st_mode & 0o777 == 0o600
        args.output = root / "drift.safe.json"
        grade_path = release / "custody/grade_key.json"
        grade_path.write_bytes(encode(grade) + b" ")
        reject(lambda: reducer.run(args), "grade_key.json")
        assert not args.output.exists()
        grade_path.write_bytes(encode(grade))
        raw_path.write_bytes(encode(raw) + b" ")
        reject(lambda: reducer.run(args), "raw.json")
        assert not args.output.exists()
        raw_path.write_bytes(encode(raw))
        wire_path.write_bytes(encode(wire) + b" ")
        reject(lambda: reducer.run(args), "wire.json")
        assert not args.output.exists()
        wire_path.write_bytes(encode(wire))
        args.grade_key_sha256 = "0" * 64
        reject(lambda: reducer.run(args), "separately sealed grade-key")
        assert not args.output.exists()


if __name__ == "__main__":
    with patch.object(reducer, "BOOTSTRAP_DRAWS", 500), TemporaryDirectory() as temp:
        check_custody(check_grade(), Path(temp))
    print("Generated NOAA admission, mirror orientation, strict ties, pooled threshold, source drift, and custody passed.")
