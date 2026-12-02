"""Generated custody, exact-prefix, repeated-wire and decision controls."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import stat

from bounded_http_e383 import verified_response
from capture_e383 import run_round
from confirm_e387 import (
    AUTHORIZATION, PARENT_PIN, PROTOCOL_PIN, authenticate_parent, cohort_prefix, compare,
    owner_capture, read_parent_private, rebuild, run_confirmation,
)
from fixture_e383 import COHORT, FRAME, artifact, expect_stop, stamp
from fixture_physical_e383 import Clock, receiver, response, sample
from prospect_e383 import canonical, DAY, sha, SourceStop, utc_us

END = utc_us(COHORT["anchor_end_utc_exclusive"])
OMITTED = COHORT["projects"][2]["name"]
BY_PATH = {m["path"]: (m["name"], 2020+i%2) for i,m in enumerate(COHORT["projects"])}
EARLY = "201.20.0"
RIGHT = "201.21.0"
FAR = "201.23.0"
YANK = "201.15.0"


def doc_for(name, year, *, newer=False):
    doc = json.loads(sample(name, year))

    def insert(version, ts, literal=">=3.8", kind="wheel", yank=False, build=""):
        if version not in doc["versions"]:
            doc["versions"].append(version)
        doc["files"].append(artifact(name, version, stamp(ts), literal, kind, yank, build))

    insert(EARLY, END-500_000)
    insert(EARLY, END+2*DAY, kind="sdist")
    insert(RIGHT, END+200_000)
    insert(YANK, END-4*DAY, yank="retired in synthetic fixture")
    insert("201.16.0", END-3*DAY, yank=True)
    insert("201.16.0", END+9*DAY, kind="sdist")
    if newer:
        insert(FAR, END+300*DAY)
        doc["meta"]["_last-serial"] = 124
    return doc


def wire_for(path, doc, frame=FRAME):
    raw = canonical(doc)
    serial = doc["meta"]["_last-serial"]
    wire = response(raw, fields=(b"Content-Type: application/vnd.pypi.simple.v1+json",
                    f"X-PyPI-Last-Serial: {serial}".encode(),
                    f'ETag: "synthetic-{serial}"'.encode()))
    return verified_response(receiver(wire, 71)[1], path, frame)


def parent():
    clock = Clock()

    def first(path, frame, deadline):
        assert clock.tick() < deadline
        name, year = BY_PATH[path]
        if name == OMITTED:
            raise SourceStop("body-cap")
        return wire_for(path, doc_for(name, year), frame)

    original, private = run_round(FRAME, first, b"p"*32, tick=clock.tick, wait=clock.wait)
    original.update(capture_started_utc="2026-12-02T00:00:00Z",capture_ended_utc="2026-12-02T00:00:10Z")
    data = canonical(original)+b"\n"
    seal = sha(data)
    first_safe, ended, rebuilt = authenticate_parent(data, private, FRAME, expected=seal)
    assert canonical(first_safe) == canonical(original) and ended == utc_us("2026-12-02T00:00:10Z")
    assert len(rebuilt) == 9 and OMITTED not in rebuilt
    return data, seal, private, first_safe, rebuilt


def check_authentication(data, seal, private):
    expect_stop(lambda: authenticate_parent(data+b" ", private, FRAME, expected=seal), "first-safe-digest")
    bad = deepcopy(private)
    bad["nonce_hex"] = "0"*64
    expect_stop(lambda: authenticate_parent(data, bad, FRAME, expected=seal), "first-private-commitment")
    bad = deepcopy(private)
    bad["transport"][OMITTED]=deepcopy(bad["transport"]["black"])
    expect_stop(lambda: authenticate_parent(data, bad, FRAME, expected=seal), "first-private-admitted-set")
    bad = deepcopy(private)
    bad["typed"]["black"]["typed_files"].pop()
    expect_stop(lambda: authenticate_parent(data, bad, FRAME, expected=seal), "first-private-commitment")
    bad = deepcopy(private["typed"]["black"])
    bad["release_observations"].pop()
    expect_stop(lambda: rebuild("black", bad, FRAME), "typed-release-reconstruction")
    bad = deepcopy(private["typed"]["black"])
    bad["typed_files"] = [list(r) for r in bad["typed_files"]]
    bad["typed_files"][0][0] = "different-201.1.0-py3-none-any.whl"
    expect_stop(lambda: rebuild("black", bad, FRAME), "typed-file-version")


def direct_prefix(name, doc):
    from capture_e383 import private_project
    from prospect_e383 import project
    states, _ = project(canonical(doc), name, FRAME)
    own = private_project(doc, name, states, FRAME)
    files, states = rebuild(name, own, FRAME)
    return cohort_prefix(files, states, COHORT, FRAME)


def check_prefix():
    name = "black"
    first = doc_for(name, 2021)
    newer = doc_for(name, 2021, newer=True)
    old, new = direct_prefix(name, first), direct_prefix(name, newer)
    assert old == new and FAR not in new["cohorts"]
    assert old["right_neighbors"] == [RIGHT]
    assert YANK in old["cohorts"] and YANK not in old["observations"]
    assert "201.16.0" in old["cohorts"] and old["observations"]["201.16.0"][2] == "mixed-yank"
    assert len(old["cohorts"][EARLY]) == 2
    assert any(r[2] >= END for r in old["cohorts"][EARLY])

    def modified(action):
        changed = deepcopy(newer)
        action(changed)
        return compare(old, direct_prefix(name, changed))

    def target(doc, release, extension=None):
        return next(row for row in doc["files"]
                    if f"-{release}" in row["filename"] and (not extension or row["filename"].endswith(extension)))

    assert modified(lambda d: target(d, EARLY, ".tar.gz").update({"requires-python": ">= 3.8"})) == "prefix-file-disagreement"
    assert modified(lambda d: target(d, EARLY, ".tar.gz").update({"upload-time": stamp(END+4*DAY)})) == "prefix-file-disagreement"
    assert modified(lambda d: d["files"].remove(target(d, EARLY, ".tar.gz"))) == "prefix-file-disagreement"
    assert modified(lambda d: target(d, YANK).update(yanked=True)) == "prefix-equal"
    assert modified(lambda d: target(d, YANK).update(yanked=False)) == "prefix-file-disagreement"
    assert modified(lambda d: target(d, RIGHT).update({"upload-time": stamp(END+500_000)})) == "right-neighbor-disagreement"
    assert modified(lambda d: target(d, RIGHT).update({"upload-time": stamp(END+300_000)})) == "prefix-file-disagreement"
    assert modified(lambda d: target(d, FAR).update({"requires-python": ">=4.0"})) == "prefix-equal"

    def tied_right(doc):
        doc["versions"].append("201.22.0")
        doc["files"].append(artifact(name, "201.22.0", stamp(END+200_000)))
    assert modified(tied_right) == "right-neighbor-disagreement"

    def added_late_build(doc):
        doc["files"].append(artifact(name, EARLY, stamp(END+3*DAY), build="2"))
    assert modified(added_late_build) == "prefix-file-disagreement"


def check_round(original, seal, rebuilt):
    clock = Clock()
    started = []

    def repeat(path, frame, deadline):
        name, year = BY_PATH[path]
        assert name != OMITTED and clock.tick() < deadline
        started.append((path, clock.tick()))
        return wire_for(path, doc_for(name, year, newer=True), frame)

    good, private = run_confirmation(FRAME, original, rebuilt, repeat, b"q"*32,
                                     tick=clock.tick, wait=clock.wait,parent_pin=seal)
    assert [p for p,_ in started] == [m["path"] for m in COHORT["projects"] if m["name"] != OMITTED]
    assert all(y[1]-x[1]==1 for x,y in zip(started,started[1:]))
    assert good["decision"]=="confirmed" and good["equal_prefix_projects"]==good["attempted"]==9
    assert good["all_original_cutoff_capacity_equal"] and good["parent_safe_sha256"] == seal
    assert private["first_prefix"] == private["observed_prefix"]
    assert not any(word in canonical(good) for word in (b"black", b"201.20.0", b">=3.8", b"synthetic-124", OMITTED.encode()))
    changed_clock = Clock()
    started.clear()

    def changed(path, frame, deadline):
        name, year = BY_PATH[path]
        doc = doc_for(name, year, newer=True)
        if name == "black":
            row = next(f for f in doc["files"] if f["filename"].endswith(f"{EARLY}.tar.gz"))
            row["requires-python"] = ">=3.9"
        return wire_for(path, doc, frame)

    stopped, _ = run_confirmation(FRAME, original, rebuilt, changed, b"q"*32,
                                    tick=changed_clock.tick, wait=changed_clock.wait)
    assert stopped["decision"] == "confirmation-failed" and stopped["equal_prefix_projects"] == 8
    assert stopped["dispositions"]["prefix-file-disagreement"] == 1

    short_clock=Clock()
    def interrupted(path, frame, deadline):
        name, year = BY_PATH[path]
        if short_clock.tick() >= 8:
            raise SourceStop("http-rate-limit")
        return wire_for(path, doc_for(name, year), frame)
    halted,_=run_confirmation(FRAME,original,rebuilt,interrupted,b"z"*32,tick=short_clock.tick,wait=short_clock.wait)
    assert halted["decision"]=="confirmation-stopped" and halted["attempted"]==9 and halted["halt"]=="http-rate-limit"


def check_owner(private, original, rebuilt):
    with TemporaryDirectory() as temporary:
        root = Path(temporary).resolve()
        first = root / "first.json"
        first.write_bytes(canonical(private)+b"\n")
        first.chmod(0o644)
        expect_stop(lambda: read_parent_private(first), "first-private-permissions")
        first.chmod(0o600)
        assert canonical(read_parent_private(first)) == canonical(private)
        alias = root / "alias.json"
        alias.symlink_to(first)
        try:
            read_parent_private(alias)
        except OSError:
            pass
        else:
            raise AssertionError("symlink accepted")
        dest = root/"result"
        args = SimpleNamespace(authorize="invalid", expected_protocol_sha256=PROTOCOL_PIN,
                               expected_parent_sha256=PARENT_PIN, output_directory=dest,parent_private=first)
        with patch("confirm_e387.fetch", side_effect=AssertionError("unexpected network")):
            expect_stop(lambda: owner_capture(args,FRAME),"owner-authorization")
            args.authorize=AUTHORIZATION
            with patch("confirm_e387.authenticate_parent",return_value=(original,utc_us("2099-01-01T00:00:00Z"),rebuilt)):
                expect_stop(lambda: owner_capture(args,FRAME),"confirmation-before-parent-close")
                assert not dest.exists()
        token = b"local-generated-only"
        result = {"decision":"confirmed"}
        with patch("confirm_e387.authenticate_parent",return_value=(original,utc_us("2020-01-01T00:00:00Z"),rebuilt)), \
             patch("confirm_e387.run_confirmation",return_value=(result,{"synthetic":token.decode()})), \
             patch("confirm_e387.fetch",side_effect=AssertionError("unexpected network")), patch("builtins.print"):
            owner_capture(args,FRAME)
        assert stat.S_IMODE(dest.stat().st_mode)==0o700
        assert {p.name for p in dest.iterdir()}=={"confirmation.private.json","confirmation.safe.json"}
        assert all(stat.S_IMODE(p.stat().st_mode)==0o600 for p in dest.iterdir())
        assert token not in (dest/"confirmation.safe.json").read_bytes()


if __name__ == "__main__":
    data, seal, private, original, rebuilt = parent()
    check_authentication(data,seal,private)
    check_prefix()
    check_round(original,seal,rebuilt)
    check_owner(private,original,rebuilt)
    print("Generated E387 passed: authenticated parent and nine-path omission, exact retained-prefix "
          "and later-file/yank maps, right-neighbor mutations, original census and owner custody.")
