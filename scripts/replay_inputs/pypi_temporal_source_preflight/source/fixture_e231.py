"""Generated-only exact source and exhaustive uncertain-winner fixtures."""

from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import json

from packaging.specifiers import SpecifierSet
from packaging.version import Version

import oracle_e231 as source


def check(ok, reason):
    if not ok:
        raise AssertionError(reason)


def expect_stop(fn, expected):
    try:
        fn()
    except source.Stop as e:
        check(str(e) == expected, "fixture stopped for an unexpected reason")
    else:
        raise AssertionError("invalid generated capture did not stop")


def file(name, version, when="2024-08-01T00:00:00Z", requires=">=3.8", yanked=False, suffix=".tar.gz",
         identity=True):
    filename = f"{name}-{version}{suffix}"
    return {"filename": filename, "size": 313, "url": "https://example.invalid/opaque/never-fetched",
            "hashes": {"sha256": "3" * 64} if identity else {}, "upload-time": when,
            "requires-python": requires, "yanked": yanked}


def snapshot(name, files, versions):
    return {"name": name, "meta": {"api-version": "1.4", "_last-serial": 7}, "files": files, "versions": versions}


def independent_dominance():
    cutoff = source.timestamp("2024-10-01T00:00:00Z")
    old, future = source.timestamp("2024-08-01T00:00:00Z"), source.timestamp("2024-11-01T00:00:00Z")
    required = SpecifierSet(">=3.8")
    runtime = Version("3.8.20")
    variants = ([Version(s) for s in ("1.0", "2.1", "2.1.0", "1!1.0")],
                [Version(s) for s in ("2.9", "2.10", "3.2", "3.2.post1")])
    n = 0
    for versions in variants:
        for states in product((0, 1, 2), repeat=len(versions)):
            # Witness model: 0 false due to future, 1 definite, 2 unresolved timestamp.
            time = {0: future, 1: old, 2: None}
            files = [source.Artifact(v, str(i), time[state], required, False, True)
                     for i, (v, state) in enumerate(zip(versions, states, strict=True))]
            switches = [(False,) if state == 0 else (True,) if state == 1 else (False, True) for state in states]
            worlds = set()
            for world in product(*switches):
                worlds.add(max((v for v, eligible in zip(versions, world, strict=True) if eligible), default=None))
            actual = source.newest(files, cutoff, runtime)
            if len(worlds) > 1:
                check(actual.state == "unknown" and actual.version is None, "possible outranker missed")
            else:
                a, = worlds
                check(actual.state == ("empty" if a is None else "known") and actual.version == a,
                      "version winner not sharp under independently unresolved records")
            n += 1
    return n


def semantic_cases(lock):
    scope = lock["oracle"]
    project = "example-project"
    a = file(project, "2.9", "2024-09-30T09:00:00Z")
    b = file(project, "2.10", "2024-10-01T00:00:00.001Z", ">=3.9")
    post = file(project, "2.10.post1", "2026-01-01T00:00:00Z", ">=3.9")
    wheel = file(project, "999", suffix="-py3-none-any.whl")
    release_candidates = [
        file(project, "4.0.dev0", "2025-02-01T00:00:00Z", ">=3.1"),
        file(project, "4.0rc1", "2025-02-01T00:00:00Z", ">=3.1"),
        file(project, "5.1+abc", "2025-02-01T00:00:00Z", ">=3.1"),
        file(project, "1!3.0", "2025-02-01T00:00:00Z", ">=3.1", yanked="test-only witness"),
    ]
    all_files = [a, b, post, wheel, *release_candidates]
    versions = ["2.9", "2.10", "2.10.post1", "4.0.dev0", "4.0rc1", "5.1+abc", "1!3.0", "999"]
    coherent = snapshot(project, all_files, versions)
    s1 = json.dumps(coherent).encode()
    s2 = json.dumps(snapshot(project, list(reversed(all_files)), list(reversed(versions))), indent=2).encode()
    s, pin = source.pair_snapshot(s1, s2, project)
    check(s1 != s2 and pin == source.digest(source.canonical(s)), "content order canonicalization failed")
    entries, counts = source.project_artifacts(s, project, scope)
    state, q = source.classify(entries, scope, "transition")
    check(state == "transition_qualified" and q["late_new"].version == Version("2.10.post1")
          and q["early_new"].version == q["early_old"].version == q["late_old"].version == Version("2.9"),
          "time/support intersection or final/post rule wrong")
    check(counts["other_format_files"] == 1 and counts["other_pep440_release_class_files"] == 3
          and counts["currently_yanked_profile_files"] == 1, "profile exclusions wrong")
    stable, _ = source.classify(tuple(row for row in entries if row.version == Version("2.9")), scope, "stable")
    check(stable == "stable_sentinel_qualified", "registered stable control fails")

    cutoff = source.timestamp("2026-01-01T00:00:00Z")
    old = Version("3.8.20")
    new = Version("3.12.5")
    younger_older_version = file(project, "2.1", "2025-12-01T00:00:00Z", ">=3.8,!=3.8.*")
    if_missing = [
        (file(project, "9.2", "2025-01-02T00:00:00Z", None), "unknown"),
        (file(project, "9.2", None, ">=3.8"), "unknown"),
        (file(project, "9.2", "2025-01-02T00:00:00Z", ">=3.8", identity=False), "unknown"),
        (file(project, "9.2", None, ">=3.9"), "known"),
        (file(project, "2.1", None, None), "known"),
    ]
    for later, expected in if_missing:
        generated = snapshot(project, [a, later], ["2.9", "9.2", "2.1"])
        artifacts, _ = source.project_artifacts(generated, project, scope)
        got = source.newest(artifacts, cutoff, old)
        check(got.state == expected and (got.version == Version("2.9") if expected == "known" else got.version is None),
              "incorrect conservative handling of incomplete file constraints")
    older_released_later, _ = source.project_artifacts(snapshot(project, [a, younger_older_version], ["2.9", "2.1"]), project, scope)
    check(source.newest(older_released_later, cutoff, old).version == Version("2.9")
          and source.newest(older_released_later, cutoff, new).version == Version("2.9"), "timestamp mistaken for PEP version order")
    equiv = file(project, "2.9.0", "2025-12-01T00:00:00Z", None, suffix=".zip")
    equal_value_files, _ = source.project_artifacts(snapshot(project, [a, equiv], ["2.9"]), project, scope)
    check(source.newest(equal_value_files, cutoff, old).version == Version("2.9"),
          "same-version unknown witness changed known identity")

    mirror = deepcopy(coherent)
    mirror["files"][0]["requires-python"] = ">=3.9"
    expect_stop(lambda: source.pair_snapshot(s1, json.dumps(mirror).encode(), project), "canonical-repeated-metadata-differs")
    expect_stop(lambda: source.canonical_snapshot(s1, "foreign-name"), "wrong-project-identity")
    bad_api = {**coherent, "meta": {"api-version": "1.0"}}
    expect_stop(lambda: source.canonical_snapshot(json.dumps(bad_api).encode(), project), "unsupported-simple-api-version")
    expect_stop(lambda: source.canonical_snapshot(b'{"name":"fake","name":"repeated"}', project), "duplicate-json-object-key")
    expect_stop(lambda: source.canonical_snapshot(b'{"n":NaN}', project), "non-json-numeric-constant")
    invalid_dist = snapshot(project, [file("other-project", "1")], ["1"])
    expect_stop(lambda: source.project_artifacts(invalid_dist, project, scope), "typed-file-project-or-version-not-attested")
    return True


def complete_synthetic_capture(lock):
    names = source.roster_check(lock)
    with TemporaryDirectory(prefix="e231-generated-private-capture-") as scratch:
        scratch = Path(scratch)
        for j in (1, 2):
            (scratch / f"round-{j}").mkdir()
        responses = {}
        remaining = 0
        for phase in source.ROLES:
            for slot, row in enumerate(lock["roster"][phase]):
                name = row["project"]
                docs = [file(name, "2.9")]
                if row["purpose"] == "transition":
                    docs.append(file(name, "2.10", "2025-06-01T00:00:00Z", ">=3.9"))
                versions = ["2.9", "2.10"]
                responses[name] = []
                for j in (1, 2):
                    entries = docs if j == 1 else list(reversed(docs))
                    body = json.dumps(snapshot(name, entries, versions), indent=j).encode()
                    (scratch / f"round-{j}" / f"{name}.json").write_bytes(body)
                    route = "https://pypi.org/simple/" + name + "/"
                    responses[name].append({"request_url": route, "final_url": route, "status": 200,
                                            "content_type": lock["request"]["accept"], "content_encoding": None,
                                            "body_sha256": source.digest(body), "body_bytes": len(body),
                                            "captured_at_utc": f"2026-07-05T01:{j:02d}:{slot:02d}Z"})
                    remaining += len(body)
        receipt = {"study": lock["study"], "complete": True, "network_metadata_gets": 32, "distribution_or_auxiliary_requests": 0,
                   "sum_body_bytes": remaining, "responses": responses}
        snapshots, n, pin = source.hydrate(scratch, receipt, lock, names)
        qualified = source.assess(lock, snapshots)
        check(qualified["source_qualified"] and n == remaining and len(pin) == 64
              and all(qualified["roles"][r]["classification"] == {"stable_sentinel_qualified": 1, "transition_qualified": 7}
                      for r in source.ROLES), "whole-source admission or independent family counts changed")
        no_grade = deepcopy(snapshots)
        for row in lock["roster"]["held"]:
            if row["purpose"] == "transition":
                no_grade[row["project"]]["files"] = no_grade[row["project"]]["files"][:1]
        failed = source.assess(lock, no_grade)
        check(failed["role_gates"] == {"development": True, "held": False} and not failed["source_qualified"],
              "positive other phase suppresses held source stop")
        wrong = deepcopy(receipt)
        wrong["responses"][names[0]][0]["final_url"] += "unapproved"
        expect_stop(lambda: source.hydrate(scratch, wrong, lock, names), "response-identity-or-total-cap-differs")
        wrong = deepcopy(receipt)
        wrong["responses"][names[0]][0]["body_bytes"] = lock["request"]["max_body_bytes_per_request"] + 1
        expect_stop(lambda: source.hydrate(scratch, wrong, lock, names), "response-identity-or-total-cap-differs")
        wrong = deepcopy(receipt)
        wrong["responses"][names[-1]][1]["body_sha256"] = "8" * 64
        expect_stop(lambda: source.hydrate(scratch, wrong, lock, names), "captured-response-bytes-differ")
    return True


def main(output):
    lock_path = source.HERE / "SOURCE_LOCK_E231.json"
    lock = json.loads(lock_path.read_bytes())
    out = {
        "study": lock["study"], "generated_only": True, "network_calls": 0, "distribution_bodies_accessed": 0,
        "independent_exhaustive_completion_cases": independent_dominance(),
        "canonicalization_and_typed_cases": semantic_cases(lock),
        "complete_synthetic_two_phase_capture_and_negative_controls": complete_synthetic_capture(lock),
        "source_lock_sha256": source.digest(lock_path.read_bytes()),
        "oracle_sha256": source.digest(Path(source.__file__).read_bytes()),
        "fixture_sha256": source.digest(Path(__file__).read_bytes()),
    }
    print("E231 generated source fixture", source.store(output, out))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args().output)
