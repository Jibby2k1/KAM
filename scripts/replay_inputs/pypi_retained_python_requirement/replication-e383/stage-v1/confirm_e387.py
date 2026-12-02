"""Owner-authorized confirmation of only the admitted E383 commissioning objects."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import stat
from time import monotonic, sleep

from packaging.version import InvalidVersion, Version

from bounded_http_e383 import fetch
from capture_e383 import PHYSICAL_PIN, PLAN_PIN, PROSPECT_PIN, private_project, write_fresh
from prospect_e383 import (
    Artifact, FRAME_PIN, HERE, IDENT, SourceStop, canonical, capacity, checked, file_type, form_release,
    load_frame, parse_artifact, plain, probe_versions, project, sha, unique_keys, utc_us,
)

PARENT_PIN = "bcabe4be588e72851b386e1c87f66c1a5d6af1d77f9f51b2a6fea36e72ecfbd4"
PROTOCOL_PIN = "2e2ac783c43e0639c1ec63e9431b1863847640a800af9d89705fa9297496a524"
AUTHORIZATION = "owner-authorizes-E387-nine-admitted-PyPI-commissioning-rereads"
PHASE = "commissioning-confirmation"
STUDY = "kam-e387-pypi-admitted-prefix-confirmation-v1"
MAX_PRIVATE_BYTES = 33_554_432
HEXSHA = re.compile(r"[0-9a-f]{64}")
PRIVATE_FIELDS = {"nonce_hex", "transport", "typed"}
WIRE_FIELDS = {"body_bytes", "header_bytes", "body_sha256", "serial", "etag", "framing"}


def local_json(data, reason):
    try:
        result = json.loads(data.decode("utf-8"), object_pairs_hook=unique_keys)
    except (UnicodeError, ValueError, RecursionError):
        raise SourceStop(reason) from None
    checked(isinstance(result, dict), reason)
    return result


def read_parent_private(path):
    checked(path.is_absolute() and path.parent.resolve() == path.parent, "first-private-path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        checked(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o077 and 0 < info.st_size <= MAX_PRIVATE_BYTES, "first-private-permissions")
        data = stream.read(MAX_PRIVATE_BYTES + 1)
    checked(len(data) == info.st_size, "first-private-size")
    return local_json(data, "first-private-json")


def pinned_text():
    for name, expected in (
        ("PROSPECTIVE_E387.md", PROTOCOL_PIN),
        ("PROSPECTIVE_E383.md", PROSPECT_PIN),
        ("PHYSICAL_E383.md", PHYSICAL_PIN),
        ("COMMISSIONING_PLAN.safe.json", PLAN_PIN),
        ("E383_FIRST_ROUND.safe.json", PARENT_PIN),
    ):
        checked(sha((HERE / name).read_bytes()) == expected, "inherited-or-confirmation-pin")


def original_status(submission, frame):
    checked(submission["study"] == frame["study"] and submission["phase"] == "commissioning-first-metadata"
            and submission["frame_sha256"] == FRAME_PIN and submission["exact_plan_sha256"] == PLAN_PIN
            and submission["prospect_sha256"] == PROSPECT_PIN and submission["physical_protocol_sha256"] == PHYSICAL_PIN,
            "first-safe-provenance")
    checked(all(submission[key] is False for key in ("raw_body_retained", "per_row_exported",
                "package_payload_accessed", "confirmation_contacted", "replication_contacted")),
            "first-safe-scope")
    checked(submission["planned"] == submission["attempted"] == 10
            and submission["verified_representation_count"] == 9
            and submission["representation_dispositions"] == {"body-cap": 1, "verified-representation": 9}
            and submission["projection_dispositions"]["typed-projects"] == 9 and submission["halt"] is None,
            "first-safe-denominator")
    status = submission["capacity"]
    checked(status["provisional-pass"] is True and status["status"] == "provisional-capacity-pass",
            "first-safe-provisional-capacity")
    started, ended = (utc_us(submission[key]) for key in ("capture_started_utc", "capture_ended_utc"))
    checked(started <= ended, "first-safe-order")
    return ended


def valid_transport(row, frame):
    cfg = frame["transport"]
    checked(isinstance(row, dict) and set(row) == WIRE_FIELDS, "first-private-wire-fields")
    checked(type(row["body_bytes"]) is int and 0 < row["body_bytes"] <= cfg["body_bytes_per_object"]
            and type(row["header_bytes"]) is int and 0 < row["header_bytes"] <= cfg["header_bytes_per_object"],
            "first-private-wire-measurement")
    checked(isinstance(row["body_sha256"], str) and HEXSHA.fullmatch(row["body_sha256"])
            and type(row["serial"]) is int and 0 < row["serial"] < 10**20
            and isinstance(row["etag"], str) and re.fullmatch(r'(?:W/)?"[!#-~]{1,256}"', row["etag"])
            and row["framing"] in ("length", "chunked", "close"), "first-private-wire-binding")


def rebuild(name, typed, frame):
    checked(isinstance(typed, dict) and set(typed) == {"typed_files", "release_observations"},
            "typed-project-fields")
    files, original = typed["typed_files"], typed["release_observations"]
    checked(isinstance(files, list) and len(files) <= 12000 and isinstance(original, list), "typed-project-shape")
    groups = defaultdict(list)
    file_rows = defaultdict(list)
    seen = set()
    floor = utc_us(frame["clock"]["artifact_floor_utc_inclusive"])
    for row in files:
        checked(isinstance(row, (list, tuple)) and len(row) == 5, "typed-file-shape")
        filename, spelling, uploaded, yanked, literal = row
        checked(isinstance(filename, str) and IDENT.fullmatch(filename)
                and filename not in seen and isinstance(spelling, str), "typed-file-identity")
        seen.add(filename)
        kind = file_type(filename)
        parsed = parse_artifact(filename, kind) if kind else None
        checked(parsed and parsed[0] == name and plain(parsed[1]) and str(parsed[1]) == spelling,
                "typed-file-version")
        checked(type(uploaded) is int and floor <= uploaded <= 253402300799999999
                and type(yanked) is bool and (literal is None or isinstance(literal, str)), "typed-file-value")
        groups[parsed[1]].append(Artifact(uploaded, kind, yanked, literal))
        file_rows[spelling].append(tuple(row))
    probes = probe_versions(frame)
    states = [form_release(version, artifacts, frame, probes) for version, artifacts in groups.items()]
    active = sorted((state for state in states if state), key=lambda s: (s.opened, s.version))
    observed = [(str(s.version), s.opened, s.literal, s.status, s.topology) for s in active]
    checked(canonical(observed) == canonical(original), "typed-release-reconstruction")
    return {version: tuple(sorted(rows)) for version, rows in file_rows.items()}, active


def original_summary(sources, frame):
    return {"status": "provisional-capacity-pass", **capacity(sources, "commissioning", frame)}


def authenticate_parent(safe_data, owner, frame, expected=PARENT_PIN):
    checked(sha(safe_data) == expected, "first-safe-digest")
    safe = local_json(safe_data, "first-safe-json")
    try:
        ended = original_status(safe, frame)
    except (KeyError, TypeError):
        raise SourceStop("first-safe-required-fields") from None
    checked(isinstance(owner, dict) and set(owner) == PRIVATE_FIELDS, "first-private-fields")
    nonce_hex = owner["nonce_hex"]
    checked(isinstance(nonce_hex, str) and HEXSHA.fullmatch(nonce_hex), "first-private-nonce")
    nonce = bytes.fromhex(nonce_hex)
    transport, typed = owner["transport"], owner["typed"]
    role = frame["roles"]["commissioning"]
    curated = {m["name"] for m in role["projects"]}
    checked(isinstance(transport, dict) and isinstance(typed, dict) and len(transport) == 9
            and set(transport) == set(typed) and set(typed) <= curated, "first-private-admitted-set")
    checked(sha(b"E383-wire-v1\0" + nonce + canonical(transport)) == safe["wire_commitment_sha256"]
            and sha(b"E383-typed-v1\0" + nonce + canonical(typed)) == safe["projection_commitment_sha256"],
            "first-private-commitment")
    for row in transport.values():
        valid_transport(row, frame)
    checked(sum(row["body_bytes"] for row in transport.values()) == safe["verified_representation_body_bytes"]
            and sum(row["header_bytes"] for row in transport.values()) == safe["verified_initial_header_bytes"],
            "first-private-byte-audit")
    rebuilt = {name: rebuild(name, row, frame) for name, row in typed.items()}
    checked(sum(s.status == "exact" for _, states in rebuilt.values() for s in states)
            == safe["projection_dispositions"]["exact"], "first-private-exact-count")
    checked(canonical(original_summary({name: states for name, (_, states) in rebuilt.items()}, frame))
            == canonical(safe["capacity"]),
            "first-private-census-replay")
    return safe, ended, rebuilt


def cohort_prefix(files, release_states, role, frame):
    end = utc_us(role["anchor_end_utc_exclusive"])
    gap = frame["clock"]["minimum_gap_us"]
    selected = {name for name, rows in files.items() if min(r[2] for r in rows) < end}
    left = [s.opened for s in release_states if s.opened < end]
    right = [s.opened for s in release_states if s.opened >= end]
    neighbors = set()
    if left and right and min(right) - max(left) < gap:
        first = min(right)
        neighbors.update(str(s.version) for s in release_states if s.opened == first)
        selected.update(neighbors)
    reached = {str(s.version): (s.opened, s.literal, s.status, s.topology)
               for s in release_states if str(s.version) in selected}
    return {
        "cohorts": {name: files[name] for name in sorted(selected)},
        "observations": reached,
        "right_neighbors": sorted(neighbors),
    }


def compare(old, new):
    if old["right_neighbors"] != new["right_neighbors"]:
        return "right-neighbor-disagreement"
    if set(old["cohorts"]) != set(new["cohorts"]):
        return "prefix-domain-disagreement"
    if old["cohorts"] != new["cohorts"]:
        return "prefix-file-disagreement"
    if old["observations"] != new["observations"]:
        return "prefix-release-disagreement"
    return "prefix-equal"


def run_confirmation(frame, original, rebuilt, reader, nonce, *, tick=monotonic, wait=sleep, parent_pin=PARENT_PIN):
    checked(isinstance(nonce, bytes) and len(nonce) == 32, "confirmation-nonce")
    cfg, role = frame["transport"], frame["roles"]["commissioning"]
    chosen = [m for m in role["projects"] if m["name"] in rebuilt]
    checked(len(chosen) == len(rebuilt) == 9, "confirmation-path-set")
    old = {name: cohort_prefix(files, states, role, frame) for name, (files, states) in rebuilt.items()}
    clock_end = tick() + cfg["maximum_round_s"]
    recent = None
    outcomes, transport_summary = Counter(), Counter()
    new, typed, states, transport, agree = {}, {}, {}, {}, {}
    tried, bytes_read, halt = 0, 0, None
    for member in chosen:
        if recent is not None:
            rest = min(clock_end, recent + cfg["minimum_start_gap_s"]) - tick()
            if rest > 0:
                wait(rest)
        if tick() >= clock_end:
            halt = "round-deadline"
            break
        recent = tick()
        tried += 1
        name = member["name"]
        try:
            raw, doc, row = reader(member["path"], frame, clock_end)
            valid_transport(row, frame)
            checked(len(raw) == row["body_bytes"] and sha(raw) == row["body_sha256"],
                    "confirmation-body-binding")
            bytes_read += row["body_bytes"]
            checked(bytes_read <= len(chosen)*cfg["body_bytes_per_object"] <= cfg["body_bytes_per_round"],
                    "confirmation-round-cap")
            transport[name] = row
            transport_summary["verified-representation"] += 1
            observed, _ = project(raw, name, frame)
            typed[name] = private_project(doc, name, observed, frame)
            files, states[name] = rebuild(name, typed[name], frame)
            new[name] = cohort_prefix(files, states[name], role, frame)
            result = compare(old[name], new[name])
            outcomes[result] += 1
            agree[name] = result == "prefix-equal"
        except SourceStop as error:
            cause = str(error)
            outcomes[cause] += 1
            if cause in {"http-rate-limit", "confirmation-round-cap"}:
                halt = cause
                break
    if tick() >= clock_end and halt is None:
        halt = "round-deadline"
    capacity_equal = (len(states) == len(chosen) and canonical(original_summary(states, frame))
                      == canonical(original["capacity"]))
    passed = tried == len(chosen) == len(transport) == len(agree) and all(agree.values()) and capacity_equal and not halt
    decision = "confirmed" if passed else "confirmation-stopped" if halt else "confirmation-failed"
    owner = {"nonce_hex": nonce.hex(), "first_prefix": old, "observed_prefix": new, "typed": typed,
             "transport": transport, "paired_agreement": agree}
    safe = {
        "study": STUDY, "parent_study": frame["study"], "phase": PHASE, "frame_sha256": FRAME_PIN,
        "parent_safe_sha256": parent_pin, "e387_protocol_sha256": PROTOCOL_PIN, "parent_plan_sha256": PLAN_PIN,
        "original_planned_projects": original["planned"], "original_admitted_projects": len(chosen),
        "original_excluded_projects": original["planned"] - len(chosen), "attempted": tried,
        "verified_representation_count": len(transport), "verified_representation_body_bytes": bytes_read,
        "verified_initial_header_bytes": sum(row["header_bytes"] for row in transport.values()),
        "equal_prefix_projects": sum(agree.values()), "parsed_prefix_projects": len(new),
        "all_original_cutoff_capacity_equal": capacity_equal,
        "parent_capacity": original["capacity"], "decision": decision, "halt": halt,
        "dispositions": dict(outcomes), "transport_dispositions": dict(transport_summary),
        "original_prefix_commitment_sha256": sha(b"E387-original-v1\0" + nonce + canonical(old)),
        "observed_prefix_commitment_sha256": sha(b"E387-observed-v1\0" + nonce + canonical(new)),
        "transport_commitment_sha256": sha(b"E387-wire-v1\0" + nonce + canonical(transport)),
        "raw_body_retained": False, "per_row_exported": False, "replication_contacted": False,
        "package_payload_accessed": False,
    }
    return safe, owner


def utc_clock():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def owner_capture(args, frame):
    checked(args.authorize == AUTHORIZATION and args.expected_protocol_sha256 == PROTOCOL_PIN
            and args.expected_parent_sha256 == PARENT_PIN, "owner-authorization")
    pinned_text()
    path = Path(args.output_directory)
    checked(path.is_absolute() and path.parent.is_dir() and path.parent.resolve() == path.parent
            and not path.exists() and not path.is_symlink(), "fresh-owner-output")
    owner = read_parent_private(Path(args.parent_private))
    original, ended, rebuilt = authenticate_parent((HERE / "E383_FIRST_ROUND.safe.json").read_bytes(), owner, frame)
    now = utc_clock()
    checked(utc_us(now) >= ended, "confirmation-before-parent-close")
    path.mkdir(mode=0o700)
    result, private = run_confirmation(frame, original, rebuilt, fetch, os.urandom(32))
    result["capture_started_utc"] = now
    result["capture_ended_utc"] = utc_clock()
    write_fresh(path / "confirmation.private.json", private)
    write_fresh(path / "confirmation.safe.json", result)
    print("E387 confirmation finished in owner custody")


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="mode", required=True)
    commands.add_parser("describe")
    action = commands.add_parser("confirm")
    for name in ("authorize", "expected-protocol-sha256", "expected-parent-sha256", "parent-private", "output-directory"):
        action.add_argument("--" + name, required=True)
    args = cli.parse_args()
    try:
        frame = load_frame()
        if args.mode == "confirm":
            owner_capture(args, frame)
        else:
            pinned_text()
            print(canonical({"study": STUDY, "phase": PHASE, "contacted": False,
                  "admitted_paths_resolved_only_in_owner_custody": 9, "fixed_plan_sha256": PLAN_PIN,
                  "parent_safe_sha256": PARENT_PIN, "protocol_sha256": PROTOCOL_PIN}).decode("ascii"))
    except SourceStop as stop:
        cli.exit(2, f"E387 stopped ({stop})\n")
    except (OSError, KeyError, TypeError, InvalidVersion):
        cli.exit(2, "E387 stopped (local-custody-or-contract-error)\n")


if __name__ == "__main__":
    main()
