"""Generated proof that replication admits only a verified confirmation and frozen paths."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from bounded_http_e383 import request
from confirm_e387 import run_confirmation
from fixture_e383 import FRAME, expect_stop
from fixture_e387 import BY_PATH, doc_for, parent, wire_for
from fixture_physical_e383 import Clock, sample
from prospect_e383 import SourceStop, canonical, sha, utc_us
from replicate_e383 import (
    AUTHORIZATION, REPLICATION_PROTOCOL_PIN, authenticate_confirmation, owner_replicate,
    replication_plan, run_replication, transport_allowlist,
)

REPLICATION = FRAME["roles"]["replication"]


def generated_confirmation():
    _, seal, _, first, baseline = parent()
    first_end = utc_us(first["capture_ended_utc"])
    clock = Clock()

    def repeated(path, frame, deadline):
        name, year = BY_PATH[path]
        return wire_for(path, doc_for(name, year, newer=True), frame)

    result, owner = run_confirmation(FRAME, first, baseline, repeated, b"r"*32,
                                       tick=clock.tick, wait=clock.wait, parent_pin=seal)
    result.update(capture_started_utc="2026-12-02T00:01:00Z",capture_ended_utc="2026-12-02T00:01:10Z")
    return result, owner, seal, first, first_end, baseline


def check_guard():
    result, owner, parent_pin, first, first_end, baseline = generated_confirmation()

    def audit(output, custody, pin=None):
        raw = canonical(output)+b"\n"
        return authenticate_confirmation(raw, pin or sha(raw), custody, first, first_end, baseline,
                                         FRAME, parent_pin=parent_pin)

    assert audit(result, owner) == utc_us(result["capture_ended_utc"])
    expect_stop(lambda: audit(result,owner,"0"*64),"confirmation-safe-digest")
    for change, reason in (
        ({"parent_safe_sha256":"0"*64},"confirmation-safe-provenance"),
        ({"decision":"confirmation-failed"},"confirmation-safe-decision"),
        ({"replication_contacted":True},"confirmation-safe-decision"),
        ({"equal_prefix_projects":8},"confirmation-safe-denominator"),
        ({"capture_started_utc":"2025-01-01T00:00:00Z"},"confirmation-chronology"),
        ({"parent_capacity":{}},"confirmation-capacity-parent"),
        ({"verified_initial_header_bytes":1},"confirmation-wire-total"),
    ):
        expect_stop(lambda: audit({**result,**change},owner),reason)
    tamper = deepcopy(owner)
    tamper["paired_agreement"]["black"] = False
    expect_stop(lambda: audit(result,tamper),"confirmation-private-complete")
    tamper = deepcopy(owner)
    tamper["nonce_hex"] = "0"*64
    expect_stop(lambda: audit(result,tamper),"confirmation-private-commitment")
    tamper = deepcopy(owner)
    tamper["typed"]["black"]["typed_files"].pop()
    expect_stop(lambda: audit(result,tamper),"typed-release-reconstruction")
    with TemporaryDirectory() as directory:
        output = Path(directory).resolve()/"replication"
        denied = SimpleNamespace(authorize="invalid",expected_replication_sha256=REPLICATION_PROTOCOL_PIN,
                                 output_directory=output)
        early = SimpleNamespace(authorize=AUTHORIZATION,expected_replication_sha256=REPLICATION_PROTOCOL_PIN,
                                output_directory=output,first_private=output,confirmation_safe=output,
                                confirmation_private=output,expected_confirmation_sha256="0"*64)
        with patch("replicate_e383.live_reader",side_effect=AssertionError("unexpected physical ingress")):
            expect_stop(lambda: owner_replicate(denied,FRAME),"replication-owner-authorization")
            with patch("replicate_e383.read_parent_private",return_value={}), \
                 patch("replicate_e383.authenticate_parent",return_value=(first, first_end, baseline)), \
                 patch("replicate_e383.read_small_safe",return_value=b"unverified"):
                expect_stop(lambda: owner_replicate(early,FRAME),"confirmation-safe-digest")
        assert not output.exists()


def check_round():
    network_frame = transport_allowlist(FRAME)
    generated = replication_plan(FRAME)
    assert not generated["contacted"] and generated["requires_positive_E387"] is True
    old_paths = {member["path"] for member in FRAME["roles"]["commissioning"]["projects"]}
    new_paths = [member["path"] for member in REPLICATION["projects"]]
    assert len(new_paths)==10 and not old_paths.intersection(new_paths)
    assert {item["path"] for item in generated["queries"]} == set(new_paths)
    for item in generated["queries"]:
        assert sha(request(item["path"],network_frame)) == item["request_sha256"]
    for path in old_paths:
        expect_stop(lambda: request(path,network_frame),"path-outside-commissioning")
    clock = Clock()
    paths = []
    name_by_path = {item["path"]:(item["name"],2023+i%2) for i,item in enumerate(REPLICATION["projects"])}

    def source(path, frame, deadline):
        assert path not in old_paths and clock.tick()<deadline
        paths.append((path,clock.tick()))
        name,year = name_by_path[path]
        from bounded_http_e383 import verified_response
        from fixture_physical_e383 import receiver, response
        return verified_response(receiver(response(sample(name,year)))[1],path,frame)

    output,audit = run_replication(FRAME,source,b"k"*32,"1"*64,tick=clock.tick,wait=clock.wait)
    assert [p for p,_ in paths]==new_paths and all(b[1]-a[1]==1 for a,b in zip(paths,paths[1:]))
    assert output["capacity"]["pairs"]==20 and output["capacity"]["status"]=="provisional-capacity-pass"
    assert len(audit["typed"])==len(audit["transport"])==10 and output["attempted"]==10
    assert not any(x in canonical(output) for x in (b"sphinx",b"py3-none-any",b">=3.7"))
    halted_clock = Clock()
    paths.clear()
    def final_limit(path,frame,deadline):
        if len(paths)==9:
            raise SourceStop("http-rate-limit")
        return source(path,frame,deadline)
    denied,_=run_replication(FRAME,final_limit,b"q"*32,"1"*64,tick=halted_clock.tick,wait=halted_clock.wait)
    assert denied["attempted"]==10 and denied["capacity"]["status"]=="round-stopped"


if __name__=="__main__":
    check_guard()
    check_round()
    print("Generated E383 replication passed: confirmation and private-prefix replay, negative custody guards, "
          "ten disjoint exact paths and provisional replica census with final-slot stop.")
