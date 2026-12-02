"""Generated-only coverage for the Simple Index transport plan and census."""
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
import json
import random

from prospect_e383 import (
    DAY, SourceStop, at, cadence_bin, capacity, canonical, load_frame, match_changes, paired_weights,
    plan, probe_versions, project, qualify, requirement_mask, sha, strict_document, utc_us,
)

FRAME = load_frame()
COHORT = FRAME["roles"]["commissioning"]
MISSING = object()


def expect_stop(runner, reason):
    try:
        runner()
    except SourceStop as failure:
        assert str(failure) == reason, (str(failure), reason)
    else:
        raise AssertionError(reason)


def artifact(name, version, stamp, literal=">=3.8", kind="wheel", yank=False, build=""):
    file_name = name.replace("-", "_") + "-" + version
    if kind == "wheel":
        file_name += (f"-{build}" if build else "") + "-py3-none-any.whl"
    elif kind == "sdist":
        file_name += ".tar.gz"
    else:
        file_name += ".egg"
    row = {"filename": file_name, "upload-time": stamp, "size": 1, "hashes": {"sha256": "a" * 64},
           "url": "https://example.invalid/never-follow", "yanked": yank, "provenance": "offline"}
    if literal is not MISSING:
        row["requires-python"] = literal
    return row


def fixture(name, versions, files):
    return {"name": name, "meta": {"api-version": "1.4"}, "versions": versions, "files": files}


def stamp(value):
    return datetime.fromtimestamp(value // 1_000_000, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{value%1_000_000:06d}Z"


def check_plan():
    generated = plan(FRAME)
    assert generated["contacted"] is False and len(generated["queries"]) == 10
    assert [x["path"] for x in generated["queries"]] == [x["path"] for x in COHORT["projects"]]
    assert {x["authority"] for x in generated["queries"]} == {"pypi.org"}
    assert {x["method"] for x in generated["queries"]} == {"GET"}
    assert len({x["request_sha256"] for x in generated["queries"]}) == 10
    assert sha(canonical(generated)) != "0" * 64
    assert not ({x["path"] for x in generated["queries"]}
                & {x["path"] for x in FRAME["roles"]["replication"]["projects"]})


def check_files():
    name = "black"
    rows = [
        artifact(name, "1.0", "2017-12-31T23:59:59Z"),
        artifact(name, "2.0.0", "2020-01-01T00:00:00.000100Z"),
        artifact(name, "2.0.0", "2020-01-01T00:00:03.021001Z", kind="sdist"),
        artifact(name, "2.1.0", "2020-02-01T00:00:00Z", ">=3.9"),
        artifact(name, "2.1.0", "2020-02-01T00:00:00.600003Z", ">= 3.9", kind="sdist"),
        artifact(name, "2.2.0", "2020-03-01T00:00:00Z", MISSING),
        artifact(name, "2.3.0", "2020-04-01T00:00:00Z", yank="publisher-withdrew"),
        artifact(name, "2.3.0", "2020-04-01T00:04:00Z", kind="sdist"),
        artifact(name, "2.4.0", "2020-05-01T00:00:00.1Z", yank=True),
        artifact(name, "2.5.0", "2020-06-01T00:00:00Z", ""),
        artifact(name, "2.6.0", "2020-07-01T00:00:00Z", ">=3.10"),
        artifact(name, "2.6.0", "2020-08-01T00:00:00Z", ">=3.10", kind="sdist"),
        artifact(name, "2.7.0rc1", "2020-09-01T00:00:00Z"),
        artifact(name, "2.8.0", "2020-10-01T00:00:00Z", kind="other"),
        artifact(name, "2.9.0", "2020-11-01T00:00:00Z", ">=3.10"),
    ]
    versions = ["2.0.0", "2.1.0", "2.2.0", "2.3.0", "2.4.0", "2.5.0", "2.6.0", "2.7.0rc1", "2.8.0", "2.9.0", "3.0.0"]
    record = fixture(name, versions, rows)
    states, summary = project(canonical(record), name, FRAME)
    assert [s.status for s in states] == ["exact", "file-literal-disagreement", "missing-requirement",
                                         "mixed-yank", "invalid-requirement", "long-file-cohort", "exact"]
    assert summary["before-artifact-floor"] == summary["nonplain-version"] == summary["unsupported-format"] == 1
    assert summary["all-yanked-release"] == 1 and summary["versions-without-in-scope-files"] == 2
    changed = deepcopy(record)
    random.Random(383).shuffle(changed["files"])
    random.Random(400).shuffle(changed["versions"])
    assert project(canonical(changed), name, FRAME) == (states, summary)
    open_us = utc_us(rows[1]["upload-time"])
    assert at(states, open_us - 1) == ("no-retained-support", None)
    state, support = at(states, open_us)
    assert state == "exact" and support.literal == ">=3.8" and support.topology == ("sdist", "wheel")
    assert at(states, utc_us(rows[3]["upload-time"]))[0] == "file-literal-disagreement"
    assert at(states, utc_us(rows[6]["upload-time"]))[0] == "missing-requirement"
    assert at(states, utc_us(rows[7]["upload-time"]))[0] == "mixed-yank"
    assert at(states, utc_us(rows[8]["upload-time"]))[0] == "mixed-yank"

    def altered(change):
        doc = deepcopy(record)
        change(doc)
        return canonical(doc)

    checks = [
        lambda d: d.update(name="wrong-project"),
        lambda d: d.update(meta={"api-version": "1.0"}),
        lambda d: d.update(meta={"api-version": "2.0"}),
        lambda d: d["versions"].append("2.0.0"),
        lambda d: d["versions"].append("2.0"),
        lambda d: d["versions"].remove("2.0.0"),
        lambda d: d["files"].append(d["files"][0]),
        lambda d: d["files"][1].update(filename="wrong-2.0.0-py3-none-any.whl"),
        lambda d: d["files"][1].update(filename="black-truncated.whl"),
        lambda d: d["files"][1].pop("upload-time"),
        lambda d: d["files"][1].update({"upload-time":"2020-02-30T13:00:00Z"}),
        lambda d: d["files"][1].update({"upload-time":"2020-02-29T13:00:00+00:00"}),
        lambda d: d["files"][1].update({"requires-python": True}),
        lambda d: d["files"][1].update(yanked=""),
        lambda d: d["files"][1].update(size=False),
    ]
    reasons = ["project-document", "api-version", "api-version", "inventory-identity",
               "inventory-membership-or-alias", "inventory-membership-or-alias", "file-identity",
               "file-project-or-version", "file-project-or-version", "clock-shape", "clock-civil-time",
               "clock-shape", "requires-python-shape", "yanked-shape", "file-required-metadata"]
    for change, reason in zip(checks, reasons):
        expect_stop(lambda: project(altered(change), name, FRAME), reason)
    assert len(checks) == len(reasons)
    expect_stop(lambda: strict_document(b'{"name":"x","name":"y"}', FRAME), "duplicate-json-key")
    expect_stop(lambda: strict_document(b'{"value":NaN}', FRAME), "non-json-number")
    expect_stop(lambda: strict_document(b'x' * (2_097_152+1), FRAME), "body-size")
    expect_stop(lambda: project(canonical(record), "attrs", FRAME), "project-outside-frame")
    assert utc_us("2020-02-29T13:00:00.1Z") == utc_us("2020-02-29T13:00:00.100000Z")
    assert utc_us("1970-01-01T00:00:00.000001Z") == 1
    assert utc_us("1969-12-31T23:59:59.999999Z") == -1


def positive(name, year):
    start = utc_us(f"{year}-04-01T00:00:00Z")
    versions = [f"1.0.{i}" for i in range(9)]
    requirements = [">=3.7", ">=3.8", ">=3.8", ">=3.8", ">=3.8", ">=3.9", ">=3.9", ">=3.9", ">=3.9"]
    files = [artifact(name, version, stamp(start+10*i*DAY), text)
             for i, (version, text) in enumerate(zip(versions, requirements))]
    return project(canonical(fixture(name, versions, files)), name, FRAME)[0]


def brute_cardinality(candidates):
    changed = [c for c in candidates if c.label != "stable"]
    stable = [c for c in candidates if c.label == "stable"]
    allowed = []
    for change in changed:
        for control in stable:
            if (change.versions.isdisjoint(control.versions)
                and abs(change.timestamp - control.timestamp) <= FRAME["clock"]["maximum_anchor_separation_us"]
                and abs(cadence_bin(change.gap)-cadence_bin(control.gap)) <= 2):
                allowed.append(change.versions | control.versions)
    return 2 if any(p.isdisjoint(q) for p, q in combinations(allowed, 2)) else int(bool(allowed))


def check_census():
    sources = {row["name"]: positive(row["name"], 2020+i%2)
               for i,row in enumerate(COHORT["projects"])}
    outcome = capacity(sources, "commissioning", FRAME)
    assert outcome["provisional-pass"] and outcome["components"] == 10 and outcome["pairs"] == 20
    assert outcome["strata"] == {"development-workflow": 10, "data-science": 10}
    assert outcome["years"] == {2020: 10, 2021: 10}
    narrow = {m["name"]: sources[m["name"]] for m in COHORT["projects"][:5]}
    assert not capacity(narrow, "commissioning", FRAME)["provisional-pass"]
    weighted = paired_weights([2, 1, 2])
    assert sum(sum(w) for w in weighted) == 1
    assert [sum(w) for w in weighted] == [Fraction(1, 3)] * 3
    assert paired_weights([0, 0]) == []
    candidates, stats = qualify(sources["black"], COHORT, FRAME)
    assert stats["narrowed"] == 2 and stats["stable"] == 6
    assert len(match_changes("black", candidates, FRAME)) == brute_cardinality(candidates) == 2
    for _ in range(120):
        sample = [item for item in candidates if random_state.random() < 0.6]
        assert len(match_changes("black", sample, FRAME)) == brute_cardinality(sample)


def check_chronology():
    name = "black"
    start = utc_us("2021-01-01T00:00:00Z")
    clocks = [start, start+2*DAY, start+3*DAY, start+3*DAY+999_999, start+4*DAY, start+4*DAY,
              start+5*DAY, start+6*DAY, start+7*DAY, start+8*DAY]
    releases = ["1.9.0", "1.10.0", "1.10.1", "1.10.2", "1.10.3", "1.10.4",
                "1.10.5", "1.8.4", "1.11.0", "1.11.1"]
    texts = [">=3.8", ">=3.8", ">=3.9", ">=3.9", ">=3.9", ">=3.9",
             ">=3.9", ">=3.9", ">=3.9", ">= 3.9"]
    raw = canonical(fixture(name, releases, [artifact(name,v,stamp(t),r)
                                             for v,t,r in zip(releases,clocks,texts)]))
    rows, _ = project(raw, name, FRAME)
    assert at(rows, start+2*DAY-1)[1].version.public == "1.9.0"
    assert at(rows, start+2*DAY)[1].version.public == "1.10.0"
    assert at(rows, start+4*DAY)[0] == "equal-release-clock"
    _, statuses = qualify(rows, COHORT, FRAME)
    assert statuses == {"no-retained-support": 1, "stable": 1, "near-tie": 2,
                        "equal-release-clock": 2, "late-lower-line": 2, "lexical-only": 1}
    probes = probe_versions(FRAME)
    assert len(probes) == 68 and sum(requirement_mask(">=3.9,<3.11", probes)) == 12
    assert sum(requirement_mask("==3.9.*", probes)) == 6
    assert sum(requirement_mask(">= 3.9,!=3.10.*", probes)) == 36
    assert requirement_mask(">=3.9 or <3.4", probes) is None


random_state = random.Random(383)
if __name__ == "__main__":
    check_plan()
    check_files()
    check_chronology()
    check_census()
    print("Generated E383 passed: ten-request offline plan; strict identity/cross-file/yank/cutoff "
          "controls; 68 runtime probes; 120 independent small matching checks; project-balanced "
          "weights and two-stratum/year capacity gate.")
