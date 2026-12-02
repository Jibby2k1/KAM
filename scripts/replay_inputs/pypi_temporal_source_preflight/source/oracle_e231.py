"""Offline source qualification of two immutable PyPI Simple JSON captures."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version as dependency_version
import json
import os
from pathlib import Path
import re

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import InvalidName, InvalidSdistFilename, canonicalize_name, parse_sdist_filename
from packaging.version import InvalidVersion, Version


HERE = Path(__file__).resolve().parent
ROLES = ("development", "held")
HEX = re.compile("[0-9a-f]{64}")
TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z")
API = re.compile(r"1\.(\d+)")


class Stop(ValueError):
    """A code-only failure without raw package metadata in messages."""


def need(ok, why):
    if not ok:
        raise Stop(why)


def canonical(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(data):
    return sha256(data).hexdigest()


def store(path, obj):
    data = canonical(obj)
    f = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(f, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return digest(data)


def unique_dict(fields):
    data = {}
    for key, value in fields:
        need(key not in data, "duplicate-json-object-key")
        data[key] = value
    return data


def bad_constant(_):
    raise Stop("non-json-numeric-constant")


def parse(data):
    try:
        return json.loads(data.decode("utf-8", errors="strict"), object_pairs_hook=unique_dict, parse_constant=bad_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise Stop("invalid-capture-json") from None


def canonical_snapshot(data, expected):
    obj = parse(data)
    need(isinstance(obj, dict) and isinstance(obj.get("meta"), dict), "missing-api-metadata")
    name = obj.get("name")
    try:
        need(isinstance(name, str) and canonicalize_name(name, validate=True) == expected, "wrong-project-identity")
    except InvalidName:
        raise Stop("wrong-project-identity") from None
    api = obj["meta"].get("api-version")
    allowed = API.fullmatch(api) if isinstance(api, str) else None
    need(allowed is not None and int(allowed[1]) >= 1, "unsupported-simple-api-version")
    versions, files = obj.get("versions"), obj.get("files")
    need(isinstance(versions, list) and all(isinstance(x, str) and bool(x) for x in versions),
         "invalid-project-version-list")
    need(len(versions) == len(set(versions)), "duplicated-project-version-literal")
    need(isinstance(files, list) and all(isinstance(x, dict) and isinstance(x.get("filename"), str)
                                        and bool(x["filename"]) for x in files), "invalid-file-metadata-list")
    need(len(files) == len({x["filename"] for x in files}), "duplicate-artifact-filename")
    for f in files:
        need(isinstance(f.get("hashes"), dict) and isinstance(f.get("url"), str)
             and type(f.get("size")) is int and f["size"] >= 0, "mandatory-file-metadata-differs")
    return {**obj, "versions": sorted(versions), "files": sorted(files, key=lambda f: f["filename"])}


def pair_snapshot(first, second, expected):
    a, b = (canonical_snapshot(x, expected) for x in (first, second))
    x, y = canonical(a), canonical(b)
    need(x == y, "canonical-repeated-metadata-differs")
    return a, digest(x)


def timestamp(value):
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value):
        return None
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00").astimezone(timezone.utc)
    except ValueError:
        return None


def exact_version(value):
    try:
        return Version(value)
    except InvalidVersion:
        return None


@dataclass(frozen=True)
class Artifact:
    version: Version
    filename: str
    upload: datetime | None
    specifier: SpecifierSet | None
    yanked: bool
    identified: bool


@dataclass(frozen=True)
class Winner:
    state: str
    version: Version | None
    witness: str | None


def project_artifacts(snapshot, name, scope):
    # Sort order and exact input origin were verified before applying these rules.
    entries = []
    census = Counter()
    version_labels = [exact_version(text) for text in snapshot["versions"]]
    declared = {v for v in version_labels if v is not None}
    census["legacy_unparseable_declared_versions"] = version_labels.count(None)
    for f in snapshot["files"]:
        census["all_files_seen"] += 1
        filename = f["filename"]
        if not filename.endswith(tuple(scope["literal_filename_suffixes"])):
            census["other_format_files"] += 1
            continue
        try:
            actual_name, v = parse_sdist_filename(filename)
        except (InvalidSdistFilename, InvalidVersion):
            census["out_of_profile_legacy_sdist_filename"] += 1
            continue
        need(actual_name == name and v in declared, "typed-file-project-or-version-not-attested")
        if v.is_devrelease or v.is_prerelease or v.local is not None:
            census["other_pep440_release_class_files"] += 1
            continue
        y = f.get("yanked", False)
        need(type(y) is bool or (type(y) is str and y != ""), "invalid-yanked-metadata-shape")
        when = timestamp(f.get("upload-time"))
        constraint = f.get("requires-python")
        specifier = None
        if isinstance(constraint, str) and constraint.strip():
            try:
                specifier = SpecifierSet(constraint)
            except InvalidSpecifier:
                pass
        sha = f["hashes"].get("sha256")
        identified = isinstance(sha, str) and bool(HEX.fullmatch(sha)) and f["size"] > 0
        entries.append(Artifact(v, filename, when, specifier, bool(y), identified))
        census["in_profile_files"] += 1
        census["currently_yanked_profile_files"] += bool(y)
        census["missing_or_invalid_upload_time_profile_files"] += when is None
        census["missing_or_invalid_requires_python_profile_files"] += specifier is None
        census["missing_file_identity_profile_files"] += not identified
    return tuple(entries), census


def accepts(artifact, runtime):
    if artifact.specifier is None:
        return None
    return artifact.specifier.contains(runtime, prereleases=False)


def eligible(artifact, cutoff, runtime):
    support = accepts(artifact, runtime)
    if artifact.yanked or support is False or (artifact.upload is not None and artifact.upload > cutoff):
        return False
    if support is None or artifact.upload is None or not artifact.identified:
        return None
    return True


def newest(artifacts, cutoff, runtime):
    certain, possible = [], []
    for a in artifacts:
        state = eligible(a, cutoff, runtime)
        if state is True:
            certain.append(a)
        elif state is None:
            possible.append(a.version)
    known = max((a.version for a in certain), default=None)
    maybe = max(possible, default=None)
    if maybe is not None and (known is None or maybe > known):
        return Winner("unknown", None, None)
    if known is None:
        return Winner("empty", None, None)
    witness = min((a for a in certain if a.version == known), key=lambda a: (a.upload, a.filename))
    return Winner("known", witness.version, witness.filename)


def classify(artifacts, scope, purpose):
    early, late = (timestamp(scope[key]) for key in ("cutoff_early", "cutoff_late"))
    old, new = (Version(scope[key]) for key in ("runtime_old", "runtime_new"))
    need(early is not None and late is not None and early < late and old < new, "invalid-fixed-time-or-runtime-lock")
    q = {
        "early_old": newest(artifacts, early, old), "early_new": newest(artifacts, early, new),
        "late_old": newest(artifacts, late, old), "late_new": newest(artifacts, late, new),
    }
    if any(v.state != "known" for v in q.values()):
        return "unresolved_or_empty", q
    old_early, new_early, old_late, new_late = (x.version for x in q.values())
    if purpose == "stable":
        return ("stable_sentinel_qualified" if old_early == new_early == old_late == new_late else "stable_sentinel_failed"), q
    need(purpose == "transition", "unknown-roster-purpose")
    if not (old_early == new_early == old_late and new_late > new_early):
        return "matched_transition_pattern_failed", q
    changed_artifacts = [x for x in artifacts if x.version == new_late]
    future_at_early = bool(changed_artifacts) and all(a.upload is not None and a.upload > early for a in changed_artifacts)
    before_late = [a for a in changed_artifacts if not a.yanked and (a.upload is None or a.upload <= late)]
    incompatible_late_old = bool(before_late) and all(accepts(a, old) is False for a in before_late)
    return ("transition_qualified" if future_at_early and incompatible_late_old else "matched_distractor_pattern_failed"), q


def roster_check(lock):
    phases = lock["roster"]
    need(set(phases) == set(ROLES), "source-roles-differ")
    names, families = [], []
    for r in ROLES:
        need(len(phases[r]) == 8 and sum(x["purpose"] == "transition" for x in phases[r]) == 7
             and sum(x["purpose"] == "stable" for x in phases[r]) == 1, "roster-size-or-intent-differs")
        for row in phases[r]:
            need(canonicalize_name(row["project"], validate=True) == row["project"], "noncanonical-project-roster")
            names.append(row["project"])
            families.append(row["family"])
    need(len(names) == len(set(names)) == len(set(families)) == 16, "overlapping-project-or-family-reservation")
    need(dependency_version("packaging") == lock["oracle"]["packaging"], "packaging-version-pin-differs")
    return names


def hydrate(cap_root, capture, lock, names):
    # No oracle can be evaluated until all 32 response bodies verify twice.
    cl = lock["request"]
    need(capture["complete"] is True and capture["study"] == lock["study"]
         and capture["network_metadata_gets"] == cl["max_requests"] == 2 * len(names)
         and capture["distribution_or_auxiliary_requests"] == 0, "incomplete-capture-receipt")
    found = capture["responses"]
    need(set(found) == set(names), "capture-project-names-differ")
    snapshots, commitments = {}, {}
    total = 0
    for name in names:
        records = found[name]
        need(isinstance(records, list) and len(records) == cl["requests_per_project"] == 2, "missing-repeated-project-response")
        raw = []
        for j, r in enumerate(records, start=1):
            url = cl["origin"] + cl["path_template"].format(canonical_project=name)
            path = cap_root / f"round-{j}" / f"{name}.json"
            length = r["body_bytes"]
            need(r["status"] == 200 and r["request_url"] == r["final_url"] == url and r["content_type"] == cl["accept"]
                 and r["content_encoding"] in (None, "identity") and timestamp(r["captured_at_utc"]) is not None
                 and type(length) is int and 0 < length <= cl["max_body_bytes_per_request"]
                 and total + length <= cl["max_body_bytes_total"], "response-identity-or-total-cap-differs")
            with path.open("rb") as f:
                data = f.read(length + 1)
            need(len(data) == length and digest(data) == r["body_sha256"], "captured-response-bytes-differ")
            total += length
            raw.append(data)
        snapshots[name], commitments[name] = pair_snapshot(*raw, name)
    need(capture["sum_body_bytes"] == total, "capture-total-bytes-differ")
    return snapshots, total, digest(canonical(commitments))


def assess(lock, snapshots):
    cap = {}
    status = {}
    for phase in ROLES:
        tally = Counter()
        row_kinds = Counter()
        file_kinds = Counter()
        query_states = Counter()
        for row in lock["roster"][phase]:
            name = row["project"]
            artifacts, counters = project_artifacts(snapshots[name], name, lock["oracle"])
            result, labels = classify(artifacts, lock["oracle"], row["purpose"])
            file_kinds.update(counters)
            tally[result] += 1
            row_kinds[row["purpose"]] += 1
            query_states.update(x.state for x in labels.values())
        enough = (tally["transition_qualified"] >= lock["oracle"]["minimum_main_transition_families_per_role"]
                  and tally["stable_sentinel_qualified"] == 1)
        cap[phase] = {"fixed_purposes": dict(row_kinds), "classification": dict(tally),
                      "oracle_query_states": dict(query_states), "file_census": dict(file_kinds),
                      "eligible_families": tally["transition_qualified"] + tally["stable_sentinel_qualified"]}
        status[phase] = enough
    return {"roles": cap, "role_gates": status, "source_qualified": all(status.values()),
            "role_family_overlap": 0, "model_calls": 0, "native_prompts_materialized": 0}


def main(a):
    lpath = HERE / "SOURCE_LOCK_E231.json"
    lock_bytes = lpath.read_bytes()
    lock = parse(lock_bytes)
    names = roster_check(lock)
    capture_bytes = (a.capture / "capture.json").read_bytes()
    need(digest(capture_bytes) == a.capture_sha, "capture-receipt-sha-pin-differs")
    capture = parse(capture_bytes)
    need(capture["source_lock_sha256"] == digest(lock_bytes), "registration-sha-pin-differs")
    snapshots, total, canonical_pin = hydrate(a.capture, capture, lock, names)
    out = {"study": lock["study"], "source_lock_sha256": digest(lock_bytes), "capture_receipt_sha256": a.capture_sha,
           "canonical_capture_commitment": canonical_pin, "total_physical_metadata_body_bytes": total,
           "strict_retained_artifact_scope": True, "historical_index_state_reconstructed": False,
           "network_requests_by_oracle": 0, "published_raw_project_artifact_rows": 0, **assess(lock, snapshots)}
    print("E231 source qualification", store(a.output, out))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--capture-sha", required=True)
    p.add_argument("--output", type=Path, required=True)
    main(p.parse_args())
