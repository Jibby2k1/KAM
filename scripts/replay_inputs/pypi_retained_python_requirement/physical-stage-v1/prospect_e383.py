"""Offline-only E383 plan and projection for generated Simple Index documents."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re

import packaging
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import (
    InvalidName, InvalidSdistFilename, InvalidWheelFilename, canonicalize_name,
    parse_sdist_filename, parse_wheel_filename,
)
from packaging.version import InvalidVersion, Version

HERE = Path(__file__).resolve().parent
FRAME_PIN = "345da416ce3349097883a4619245dcd0f0c6fb60578b9b4349c2a766bccc9231"
UTC = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.([0-9]{1,6}))?Z")
IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+!-]{0,511}")
DAY = 86_400_000_000


class SourceStop(ValueError):
    """Allowlisted stop reason with no source values."""


def checked(condition, reason):
    if not condition:
        raise SourceStop(reason)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sha(value):
    return hashlib.sha256(value).hexdigest()


def load_frame():
    raw = (HERE / "FRAME_E383.json").read_bytes()
    checked(sha(raw) == FRAME_PIN, "frame-pin")
    frame = json.loads(raw)
    names, projects = set(frame["excluded_prior_names"]), set()
    for spec in frame["roles"].values():
        checked(len(spec["projects"]) == 10, "frame-project-count")
        checked(Counter(m["stratum"] for m in spec["projects"]) ==
                {"development-workflow": 5, "data-science": 5}, "frame-strata")
        for row in spec["projects"]:
            name, project = row["name"], row["component"].lower()
            checked(name == norm_name(name) and name not in names and project not in projects,
                    "frame-overlap")
            checked(row["path"] == f"/simple/{name}/", "frame-path")
            names.add(name)
            projects.add(project)
    checked(packaging.__version__ == frame["probe"]["packaging_version"], "packaging-version")
    return frame


def norm_name(value):
    checked(isinstance(value, str), "project-name")
    try:
        return canonicalize_name(value, validate=True)
    except InvalidName:
        raise SourceStop("project-name") from None


def plan(frame):
    wire = frame["transport"]
    requests = []
    for member in frame["roles"]["commissioning"]["projects"]:
        path = member["path"]
        data = (f"GET {path} HTTP/1.1\r\nHost: {wire['authority']}\r\n"
                f"Accept: {wire['accept']}\r\nAccept-Encoding: {wire['accept_encoding']}\r\n"
                f"User-Agent: {wire['user_agent']}\r\nConnection: close\r\n\r\n").encode("ascii")
        requests.append({"method": "GET", "authority": wire["authority"], "path": path,
                         "request_sha256": sha(data)})
    return {"study": frame["study"], "frame_sha256": FRAME_PIN, "plan_only": True,
            "contacted": False, "queries": requests, "bounds": wire}


def utc_us(value):
    checked(isinstance(value, str), "clock-shape")
    match = UTC.fullmatch(value)
    checked(match is not None, "clock-shape")
    base, fraction = match.groups()
    try:
        stamp = datetime.fromisoformat(base).replace(tzinfo=timezone.utc)
    except ValueError:
        raise SourceStop("clock-civil-time") from None
    delta = stamp - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return delta.days * DAY + delta.seconds * 1_000_000 + int((fraction or "0").ljust(6, "0"))


def unique_keys(pairs):
    out = {}
    for key, value in pairs:
        checked(key not in out, "duplicate-json-key")
        out[key] = value
    return out


def invalid_constant(_):
    raise SourceStop("non-json-number")


def strict_document(raw, frame):
    checked(0 < len(raw) <= frame["transport"]["body_bytes_per_object"], "body-size")
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys, parse_constant=invalid_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError):
        raise SourceStop("json-syntax") from None


def plain(version):
    return (not (version.epoch or version.is_prerelease or version.is_postrelease or version.local)
            and 2 <= len(version.release) <= 4
            and all(x < 10**9 for x in version.release))


def inventoried(versions):
    checked(isinstance(versions, list) and 0 < len(versions) <= 12000, "inventory-shape")
    declared = defaultdict(set)
    names = set()
    for text in versions:
        checked(isinstance(text, str) and 0 < len(text) <= 128 and text not in names, "inventory-identity")
        names.add(text)
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if plain(version):
            declared[version].add(text)
    return declared


def probe_versions(frame):
    cfg = frame["probe"]
    first, last = cfg["python_3_minor_inclusive"]
    probes = cfg["python_2"] + [f"3.{minor}.{patch}" for minor in range(first, last+1)
                                 for patch in cfg["patches"]]
    checked(len(probes) == cfg["expected_count"], "probe-size")
    return tuple(Version(s) for s in probes)


def requirement_mask(literal, probes):
    if not isinstance(literal, str) or not 1 <= len(literal) <= 160:
        return None
    if not literal.strip() or any(not 32 <= ord(c) <= 126 for c in literal):
        return None
    try:
        predicate = SpecifierSet(literal)
        return tuple(predicate.contains(v, prereleases=False) for v in probes)
    except (InvalidSpecifier, InvalidVersion):
        return None


def yanked_value(value):
    if type(value) is bool:
        return value
    checked(isinstance(value, str) and len(value) > 0, "yanked-shape")
    return True


def file_type(name):
    if name.endswith(".whl"):
        return "wheel"
    return "sdist" if name.endswith((".tar.gz", ".zip")) else None


def parse_artifact(name, kind):
    try:
        if kind == "wheel":
            candidate, version, _, _ = parse_wheel_filename(name)
        else:
            candidate, version = parse_sdist_filename(name)
        return candidate, version
    except (InvalidSdistFilename, InvalidWheelFilename):
        return None


@dataclass(frozen=True)
class Artifact:
    uploaded: int
    kind: str
    yanked: bool
    literal: object


@dataclass(frozen=True)
class Release:
    version: Version
    opened: int
    literal: object
    mask: object
    status: str
    topology: tuple


def form_release(version, artifacts, frame, probes):
    surviving = [f for f in artifacts if not f.yanked]
    if not surviving:
        return None
    opened = min(f.uploaded for f in surviving)
    closed = max(f.uploaded for f in surviving)
    topology = tuple(sorted({f.kind for f in surviving}))
    if len(surviving) != len(artifacts):
        return Release(version, opened, None, None, "mixed-yank", topology)
    if closed - opened > frame["clock"]["maximum_file_cohort_span_us"]:
        return Release(version, opened, None, None, "long-file-cohort", topology)
    literals = {f.literal for f in surviving}
    if None in literals:
        return Release(version, opened, None, None, "missing-requirement", topology)
    masks = [requirement_mask(s, probes) for s in sorted(literals)]
    if any(m is None for m in masks):
        return Release(version, opened, None, None, "invalid-requirement", topology)
    if len(literals) != 1:
        return Release(version, opened, None, None, "file-literal-disagreement", topology)
    return Release(version, opened, literals.pop(), masks[0], "exact", topology)


def project(raw, name, frame):
    checked(any(m["name"] == name for role in frame["roles"].values() for m in role["projects"]),
            "project-outside-frame")
    doc = strict_document(raw, frame)
    checked(isinstance(doc, dict) and norm_name(doc.get("name")) == name, "project-document")
    api = doc.get("meta")
    checked(isinstance(api, dict), "api-schema")
    api_version = api.get("api-version")
    checked(isinstance(api_version, str) and re.fullmatch(r"1\.[1-9][0-9]{0,3}", api_version),
            "api-version")
    declared = inventoried(doc.get("versions"))
    rows = doc.get("files")
    checked(isinstance(rows, list) and 0 < len(rows) <= 12000, "files-shape")
    seen, groups, counts = set(), defaultdict(list), Counter()
    floor = utc_us(frame["clock"]["artifact_floor_utc_inclusive"])
    for row in rows:
        checked(isinstance(row, dict), "file-object")
        file = row.get("filename")
        checked(isinstance(file, str) and IDENT.fullmatch(file) and file not in seen, "file-identity")
        seen.add(file)
        kind = file_type(file)
        if kind is None:
            counts["unsupported-format"] += 1
            continue
        parsed = parse_artifact(file, kind)
        if parsed and parsed[0] == name and not plain(parsed[1]):
            counts["nonplain-version"] += 1
            continue
        uploaded = utc_us(row.get("upload-time"))
        if uploaded < floor:
            counts["before-artifact-floor"] += 1
            continue
        checked(parsed is not None and parsed[0] == name, "file-project-or-version")
        _, version = parsed
        checked(declared.get(version) == {str(version)}, "inventory-membership-or-alias")
        size = row.get("size")
        checked(type(size) is int and size >= 0 and isinstance(row.get("hashes"), dict)
                and isinstance(row.get("url"), str), "file-required-metadata")
        yanked = yanked_value(row.get("yanked", False))
        literal = row.get("requires-python")
        checked(literal is None or isinstance(literal, str), "requires-python-shape")
        groups[version].append(Artifact(uploaded, kind, yanked, literal))

    probes = probe_versions(frame)
    states = []
    for version, files in groups.items():
        observation = form_release(version, files, frame, probes)
        if observation is None:
            counts["all-yanked-release"] += 1
        else:
            states.append(observation)
            counts[observation.status] += 1
    counts["versions-without-in-scope-files"] = len(set(declared) - set(groups))
    return sorted(states, key=lambda s: (s.opened, s.version)), counts


def at(states, cutoff):
    eligible = [s for s in states if s.opened <= cutoff]
    if not eligible:
        return "no-retained-support", None
    latest = max(s.opened for s in eligible)
    leaders = [s for s in eligible if s.opened == latest]
    if len(leaders) != 1:
        return "equal-release-clock", None
    return leaders[0].status, leaders[0]


def direction(before, after):
    if before.literal == after.literal:
        return "stable"
    if before.mask == after.mask:
        return "lexical-only"
    if all(a <= b for a, b in zip(before.mask, after.mask)):
        return "widened"
    return "narrowed" if all(a >= b for a, b in zip(before.mask, after.mask)) else "mixed"


@dataclass(frozen=True)
class Candidate:
    versions: frozenset
    label: str
    timestamp: int
    gap: int
    bump: int
    topology: tuple


def qualify(states, role, frame):
    counters = Counter()
    candidates = []
    clock = frame["clock"]
    role_lo, role_hi = (utc_us(role[key]) for key in ("anchor_start_utc_inclusive", "anchor_end_utc_exclusive"))
    by_time = defaultdict(list)
    for state in states:
        by_time[state.opened].append(state)
    stamps = sorted(by_time)
    checked((clock["before_offset_us"], clock["after_offset_us"]) == (-1, 0), "cutoff-frame")

    def latest(group):
        if not group:
            return "no-retained-support", None
        if len(group) != 1:
            return "equal-release-clock", None
        return group[0].status, group[0]

    top = None
    prior = []
    for index, stamp in enumerate(stamps):
        group = by_time[stamp]
        before_status, before = latest(prior)
        after_status, after = latest(group)
        if role_lo <= stamp < role_hi:
            if after_status != "exact":
                counters[after_status] += 1
            elif before_status != "exact":
                counters[before_status] += 1
            elif ((stamp - before.opened < clock["minimum_gap_us"]) or
                  (index + 1 < len(stamps) and stamps[index+1] - stamp < clock["minimum_gap_us"])):
                counters["near-tie"] += 1
            elif before.version != top or after.version <= top:
                counters["late-lower-line"] += 1
            else:
                label = direction(before, after)
                counters[label] += 1
                if label != "lexical-only":
                    a, b = before.version.release, after.version.release
                    arity = max(len(a), len(b))
                    a, b = a + (0,) * (arity-len(a)), b + (0,) * (arity-len(b))
                    bump = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                    candidates.append(Candidate(frozenset((str(before.version), str(after.version))), label,
                                                stamp, stamp-before.opened, bump, (before.topology, after.topology)))
        group_max = max(s.version for s in group)
        top = group_max if top is None else max(top, group_max)
        prior = group
    return candidates, counters


def cadence_bin(gap):
    return max(1, gap // DAY).bit_length() - 1


def match_changes(name, candidates, frame):
    gate, clock = frame["source_gate"], frame["clock"]
    stable = [s for s in candidates if s.label == "stable"]
    changed = [s for s in candidates if s.label != "stable"]
    edges = []
    for changed_case in changed:
        for stable_case in stable:
            left, right = changed_case, stable_case
            bin_distance = abs(cadence_bin(left.gap) - cadence_bin(right.gap))
            distance = abs(left.timestamp - right.timestamp)
            if (left.versions & right.versions or distance > clock["maximum_anchor_separation_us"]
                    or bin_distance > gate["maximum_cadence_bin_distance"]):
                continue
            keys = (sorted(left.versions), sorted(right.versions))
            token = sha(canonical(["E383-v1", name, keys]))
            score = (left.bump != right.bump, left.topology != right.topology, bin_distance,
                     abs(left.gap-right.gap), distance, token, keys)
            edges.append((score, left.versions | right.versions, left.timestamp))
            checked(len(edges) <= gate["maximum_candidate_edges_per_component"], "matching-edge-cap")
    edges.sort(key=lambda edge: edge[0])
    for i, first in enumerate(edges):
        other = next((edge for edge in edges[i+1:] if first[1].isdisjoint(edge[1])), None)
        if other:
            return [first[2], other[2]]
    return [edges[0][2]] if edges else []


def paired_weights(counts):
    clean = [n for n in counts if n > 0]
    return [[Fraction(1, len(clean)*n)] * n for n in clean]


def capacity(studies, role_name, frame):
    role, gate = frame["roles"][role_name], frame["source_gate"]
    strata, years, dispositions = Counter(), Counter(), Counter()
    per_project = []
    for spec in role["projects"]:
        rows = studies.get(spec["name"])
        if rows is None:
            continue
        candidates, counts = qualify(rows, role, frame)
        dispositions.update(counts)
        try:
            pairs = match_changes(spec["name"], candidates, frame)
        except SourceStop as stop:
            dispositions[str(stop)] += 1
            continue
        if pairs:
            per_project.append(len(pairs))
            strata[spec["stratum"]] += len(pairs)
        for stamp in pairs:
            years[datetime.fromtimestamp(stamp // 1_000_000, tz=timezone.utc).year] += 1
    count = sum(per_project)
    passed = (count >= gate["minimum_pairs"] and len(per_project) >= gate["minimum_components"]
              and len(strata) >= gate["minimum_strata"] and len(years) >= gate["minimum_UTC_years"])
    return {"pairs": count, "components": len(per_project), "strata": dict(strata),
            "years": dict(years), "counts": dict(dispositions), "provisional-pass": passed}
