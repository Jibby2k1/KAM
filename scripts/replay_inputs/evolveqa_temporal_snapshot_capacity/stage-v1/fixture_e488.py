"""Generated, socket-free replay for E488 temporal strata, capture and custody."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import itertools
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import capture_e488 as capture
import census_e488 as census

BASE_SOURCES = census.source_lock()
PIN = "1" * 64


def require_stop(work, reason):
    try:
        work()
    except census.Stop as stop:
        assert str(stop) == reason, (reason, str(stop))
    else:
        raise AssertionError(reason)


def endpoint(index, *, updated=False, late=False):
    stem = f"Generated question {index:04d} about a documented limit?"
    return {
        "question_id": f"generated-id-{index:04d}",
        "recent_answer_date": "08/31/2024" if updated and late else "08/31/2023",
        "entity_name": f"Generated family {index:04d}",
        "concept_name": "Generated service concept",
        "attribute_name": "Generated service limit",
        "different_qa_variants": {
            "open_ended_qa": {"question": stem, "gold_answer": "31 units" if updated and late else "13 units"},
            "mcq_variant": {"mcq_question": stem,
                            "options": dict(zip(census.LETTERS, ["13 units", "31 units", "21 units", "32 units"])),
                            "gold_answer_option": "B" if updated and late else "A"},
            "verifiable_qa": {"yes": "One generated assertion.", "no": "Its generated foil."},
        },
    }


def sample(count, changes):
    return [[endpoint(i, updated=i < changes, late=late) for i in range(count)] for late in (False, True)]


def run_assess(rows, *, fixed_counts=False, **floors):
    sources = BASE_SOURCES if fixed_counts else tuple(replace(s, paper_open_count=len(data))
                                                     for s, data in zip(BASE_SOURCES, rows))
    raw = tuple(census.encode(data) for data in rows)
    return census.assess(raw[0], raw[1], sources, **floors)


def count_fixture():
    match = run_assess(sample(200, 60))
    assert match["qualifies_for_separate_evidence_join_proposal"]
    assert match["eligible_entity_components"] == 200
    assert match["possible_changed_entity_components"] == 60
    assert match["possible_stable_entity_components"] == 140
    assert match["paired_counts"]["possible_changed_same_native_mcq_order_changed_label"] == 60
    assert match["exact_evidence_qualified"] is False
    for n, changed in ((199, 60), (200, 59), (200, 141)):
        assert not run_assess(sample(n, changed))["qualifies_for_separate_evidence_join_proposal"]
    assert not run_assess(sample(200, 60), fixed_counts=True)["qualifies_for_separate_evidence_join_proposal"]

    collisions = sample(4, 2)
    group_question = collisions[0][0]["different_qa_variants"]["open_ended_qa"]["question"]
    for rows in collisions:
        rows[1]["entity_name"] = rows[2]["entity_name"]
        rows[2]["different_qa_variants"]["open_ended_qa"]["question"] = group_question.lower()
    report = run_assess(collisions, component_floor=2, stratum_floor=1)
    assert report["eligible_entity_components"] == 2
    assert report["eligible_both_strata_entity_components"] == 1
    assert report["possible_changed_entity_components"] == 1 and report["possible_changed_fine_eca_groups"] == 2
    assert report["possible_stable_entity_components"] == 2

    anomalies = sample(9, 5)
    early, late = anomalies
    late[0]["recent_answer_date"] = "09/01/2024"
    late[1]["recent_answer_date"] = "08/31/2023"
    late[2]["recent_answer_date"] = "08/30/2023"
    late[3]["recent_answer_date"] = "02/30/2024"
    late[4]["different_qa_variants"]["open_ended_qa"]["question"] = "Separate generated question?"
    late[5]["recent_answer_date"] = "09/01/2023"
    late[6]["different_qa_variants"]["mcq_variant"]["options"]["B"] = "13 units"
    late[7]["different_qa_variants"]["open_ended_qa"]["gold_answer"] = "13  units"
    late[8]["question_id"] = True
    late.append(deepcopy(late[7]))
    report = run_assess(anomalies, component_floor=1, stratum_floor=1)
    pairs = report["paired_counts"]
    assert pairs["date_after_snapshot"] == 1 and pairs["regressive_recent_date"] == 1
    assert pairs["distinct_answer_without_cross_cutoff_date"] == 1 and pairs["same_answer_newer_date"] == 1
    assert pairs["unknown_answer_or_date"] == 1 and pairs["identity_or_question_mismatch"] == 1
    assert pairs["possible_stable"] == 1 and pairs["possible_changed"] == 0 and pairs["ambiguous_id_across_cutoffs"] == 1
    assert report["role_counts"]["late"]["author_records"] == 10
    assert report["role_counts"]["late"]["missing_or_malformed_id"] == 1
    assert report["role_counts"]["late"]["present_unusable_mcq_records"] == 1
    assert not report["qualifies_for_separate_evidence_join_proposal"]
    require_stop(lambda: census.parse_snapshot(b'[{"question_id":1,"question_id":2}]', BASE_SOURCES[0]),
                 "duplicate-json-field")
    require_stop(lambda: census.parse_snapshot(b"{}", BASE_SOURCES[0]), "snapshot-top-level-array")
    require_stop(lambda: census.parse_snapshot(b'[{"x":NaN}]', BASE_SOURCES[0]), "nonfinite-json-value")
    require_stop(lambda: census.parse_snapshot(b"\xff", BASE_SOURCES[0]), "invalid-json-wire")
    return {"boundary_components": 200, "boundary_changed_components": 60, "boundary_stable_components": 140,
            "floor_failures": 3, "chronology_or_alignment_reject_strata": 7,
            "malformed_json_wire_cases": 4, "overlap_bridge_transitive": True}


def small_graph_oracle():
    """Pairwise reachability by Boolean closure, independent of the census grouping."""
    cases = 0
    for spec in itertools.product(range(3), repeat=6):
        rows = []
        for idx in range(0, 6, 2):
            entity, stem = spec[idx:idx + 2]
            rows.append(census.Row(None, (str(entity), None, None), str(stem), None, None, None))
        reach = [[a.identity[0] == b.identity[0] or a.question == b.question for b in rows] for a in rows]
        for middle in range(len(rows)):
            for i in range(len(rows)):
                for j in range(len(rows)):
                    reach[i][j] |= reach[i][middle] and reach[middle][j]
        expected = tuple(row.index(True) for row in reach)
        assert census.union_partition(rows) == census.graph_partition(rows) == expected
        cases += 1
    return cases


def authenticated_source(source, body):
    blob = hashlib.sha1(f"blob {len(body)}".encode() + b"\0" + body).hexdigest()
    return replace(source, exact_bytes=len(body), git_blob_sha1=blob)


def transport_fixture():
    payload = b'["generated"]\n'
    source = authenticated_source(BASE_SOURCES[0], payload)
    headers = f'HTTP/1.1 200 OK\r\nContent-Type: {census.MEDIA}\r\nContent-Length: {len(payload)}\r\nETag: "{source.etag}"\r\n\r\n'.encode()
    status = f"200\n{source.url}\n{len(payload)}\n0\n".encode()
    calls = []

    def transport(body=payload, head=headers, meta=status, exit_status=0):
        def child(argv, **kwargs):
            calls.append(argv)
            assert argv[1] == "--disable" and "--location" not in argv
            assert argv[argv.index("--url") + 1] == source.url
            assert argv[argv.index("--noproxy") + 1] == "*"
            assert [argv[argv.index(x) + 1] for x in ("--retry", "--max-redirs", "--max-filesize")] == [
                "0", "0", str(source.exact_bytes)]
            assert kwargs == {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE,
                              "stderr": subprocess.DEVNULL, "timeout": capture.TRANSFER_SECONDS + 2,
                              "check": False, "env": {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}}
            Path(argv[argv.index("--output") + 1]).write_bytes(body)
            Path(argv[argv.index("--dump-header") + 1]).write_bytes(head)
            return subprocess.CompletedProcess(argv, exit_status, stdout=meta)
        return child

    assert capture.one_get(source, transport()) == payload
    assert capture.one_get(source, transport(head=headers.replace(b'ETag: "', b'ETag: W/"'))) == payload
    def with_header(value):
        return headers[:-2] + value + b"\r\n\r\n"

    tests = [
        ({"exit_status": 63}, "curl-transfer-failed"),
        ({"meta": status.replace(b"200\n", b"302\n", 1)}, "curl-exact-url-status-length-and-redirects"),
        ({"meta": status.replace(b"raw.githubusercontent.com", b"unregistered.invalid")},
         "curl-exact-url-status-length-and-redirects"),
        ({"meta": status[:-2] + b"1\n"}, "curl-exact-url-status-length-and-redirects"),
        ({"head": headers.replace(b"200 OK", b"206 Partial Content")}, "scope-single-http-200"),
        ({"head": with_header(b"Content-Length: 100")}, "duplicate-binding-header"),
        ({"head": with_header(b"\tobsolete fold")}, "ambiguous-response-header"),
        ({"head": with_header(b"Content-Encoding: gzip")}, "publisher-head-bindings"),
        ({"head": with_header(b"Transfer-Encoding: chunked")}, "publisher-head-bindings"),
        ({"head": with_header(b"Location: https://unregistered.invalid/")}, "publisher-head-bindings"),
        ({"head": headers.replace(source.etag.encode(), b"0" * 64)}, "publisher-head-bindings"),
        ({"head": headers.replace(census.MEDIA.encode(), b"text/html")}, "publisher-head-bindings"),
        ({"head": headers + headers}, "ambiguous-response-header"),
        ({"body": payload[:-1]}, "source-exact-length"),
        ({"body": payload + b"!"}, "curl-response-output-cap"),
        ({"body": b'["createxxx"]\n'}, "source-exact-git-blob"),
    ]
    for kwargs, why in tests:
        require_stop(lambda: capture.one_get(source, transport(**kwargs)), why)
    assert len(calls) == len(tests) + 2
    assert all(not Path(argv[argv.index("--output") + 1]).parent.exists() for argv in calls)
    return {"generated_successes": 2, "transport_refusals": len(tests), "scratch_removed_after_each_attempt": True}


def custody_fixture():
    generated = tuple(census.encode(role) for role in sample(200, 60))
    sources = tuple(replace(authenticated_source(source, raw), paper_open_count=200)
                    for source, raw in zip(BASE_SOURCES, generated))
    with tempfile.TemporaryDirectory(prefix="kam-e488-custody-fixture-") as name:
        root = Path(name).resolve()
        exports = root / "capture"
        output = root / "census.safe.json"
        cap_args = SimpleNamespace(stage_sha256=PIN, output=exports)
        with patch.object(census, "locked_stage", return_value=sources), patch.object(capture, "verify_curl"):
            attempted = []
            def one(source):
                attempted.append(source)
                if source == sources[1]:
                    raise census.Stop("generated-second-object-refusal")
                return generated[0]

            with patch.object(capture, "one_get", side_effect=one):
                require_stop(lambda: capture.capture(cap_args), "generated-second-object-refusal")
            assert attempted == list(sources) and not exports.exists()

            with patch.object(census, "CAP", sum(len(p) for p in generated)), patch.object(
                    capture, "one_get", side_effect=generated) as mock:
                digest = capture.capture(cap_args)
                assert [q.args[0] for q in mock.call_args_list] == list(sources)
                require_stop(lambda: capture.capture(cap_args), "fresh-canonical-owner-output")
            grade_args = SimpleNamespace(stage_sha256=PIN, transport_sha256=digest, capture=exports, output=output)
            bad_digest = SimpleNamespace(**vars(grade_args))
            bad_digest.transport_sha256 = "0" * 64
            require_stop(lambda: census.owner_census(bad_digest), "capture-receipt-sha256")
            assert not output.exists()
            report_hash = census.owner_census(grade_args)
            report_raw = output.read_bytes()
            assert census.sha256(report_raw) == report_hash and b"Generated family" not in report_raw
            assert census.parse_json(report_raw)["qualifies_for_separate_evidence_join_proposal"]
            for path in exports.iterdir():
                assert path.stat().st_mode & 0o777 == 0o600
            assert exports.stat().st_mode & 0o777 == 0o700
            assert output.stat().st_mode & 0o777 == 0o600
    return {"no_partial_capture_on_refusal": True, "duplicate_capture_refused": True,
            "receipt_tamper_refused": True, "owner_census_replayed": True, "owner_modes_exact": True}


if __name__ == "__main__":
    import sys
    value = {"study": "e488-generated-fixture-v1", "native_requests": 0, "source": count_fixture(),
             "tiny_independent_graph_cases": small_graph_oracle(), "transport": transport_fixture(),
             "custody": custody_fixture()}
    sys.stdout.buffer.write(census.encode(value))
