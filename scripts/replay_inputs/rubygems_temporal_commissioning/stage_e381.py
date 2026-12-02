"""Exact first-round plan and separately authorized owner-local entry point."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from compact_e378 import (
    FRAME_SHA256, HERE, Stop, canonical, census, load_frame, project, require, sha,
)
from transport_e381 import HOST, fetch, request_bytes

STUDY = "kam-e381-rubygems-digest-format-repair-v1"
PHASE = "commissioning-e381"
PROTOCOL_SHA256 = "ef32b5c3017c70d2253aadb55063534ad0b8e354bfd53e5b34dbbe32dc834d7f"
PARENT_STOP_SHA256 = "ee1834d361993dbaa25d3308c5f3ca38df548aea0528a297ebe90e4847fd1b30"
PARENT_PROTOCOL_SHA256 = "eedfcdd438591c5612e35f4058e67d448ed5614373f1fe8f95c41dc8c945763d"
TOKEN = "owner-authorizes-E381-one-distinct-eight-GET-round"
RUBY = "/usr/bin/ruby"


def dual_project(body, frame):
    local = None
    category = None
    try:
        local = project(body, frame)
    except Stop as error:
        category = str(error)
    try:
        check = subprocess.run(
            [RUBY, str(HERE / "independent_e378.rb")], input=body, capture_output=True,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C"},
            check=True, timeout=40, cwd=HERE,
        )
        independent = json.loads(check.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Stop("independent-parser-stopped") from None
    require(local == independent, "parser-disagreement")
    if local is None:
        raise Stop(category)
    return local


def bound_parents():
    for name, expected in (
        ("PROSPECTIVE_E381.md", PROTOCOL_SHA256),
        ("PROSPECTIVE_E378.md", PARENT_PROTOCOL_SHA256),
        ("E378_COMMISSIONING_STOP.safe.json", PARENT_STOP_SHA256),
    ):
        try:
            got = sha((HERE / name).read_bytes())
        except OSError:
            raise Stop("prospect-or-parent-pin") from None
        require(got == expected, "prospect-or-parent-pin")


def provenance(frame):
    return {"study": STUDY, "phase": PHASE, "e381_protocol_sha256": PROTOCOL_SHA256,
            "frame_sha256": FRAME_SHA256, "parent_study": frame["study"],
            "parent_transport_stop_sha256": PARENT_STOP_SHA256}


def only_plan(frame):
    planned = []
    for member in frame["roles"]["commissioning"]["members"]:
        path = member["path"]
        request = request_bytes(path, frame)
        planned.append({"method": "GET", "authority": HOST, "path": path,
                        "request_sha256": sha(request)})
    return {**provenance(frame),
            "plan_only": True, "contacted": False, "exact_requests": planned, "bounds": frame["request"]}


def run_round(frame, reader, min_spacing):
    projections = {}
    wire_receipts = []
    outcomes = Counter()
    support = Counter()
    repr_shapes = Counter()
    legacy_shapes = Counter()
    last_started = None
    attempts = 0
    round_stopped = False
    for member in frame["roles"]["commissioning"]["members"]:
        if last_started is not None:
            sleep(max(0, last_started + min_spacing - monotonic()))
        last_started = monotonic()
        attempts += 1
        name = member["name"]
        try:
            body, receipt = reader(member["path"], frame)
            wire_receipts.append([name, receipt])
            repr_shapes[receipt["repr_digest_shape"]] += 1
            legacy_shapes[receipt["legacy_digest_shape"]] += 1
            typed = dual_project(body, frame)
            support.update(typed["excluded"])
            support["plain"] += len(typed["rows"])
            outcomes["dual-projection-agreed"] += 1
            projections[name] = typed
        except Stop as error:
            reason = str(error)
            outcomes[reason] += 1
            if reason in {"http-rate-limit", "parser-disagreement", "independent-parser-stopped"}:
                round_stopped = True
                break
    analysis = census(projections, "commissioning", frame)
    if round_stopped:
        analysis["status"] = "round-stopped"
    normalized = {name: [row[:4] for row in typed["rows"]]
                  for name, typed in sorted(projections.items())}
    private = {name: sorted(rows, key=lambda row: (row[1] is None, row[1], row[0]))
               for name, rows in normalized.items()}
    report = {**provenance(frame),
              "attempts": attempts, "verified_representation_count": len(wire_receipts),
              "all_eight_dual_projection_pass": len(projections) == 8,
              "verified_repr_digest_shape_counts": dict(repr_shapes),
              "verified_legacy_digest_shape_counts": dict(legacy_shapes),
              "verified_representation_body_bytes": sum(r["body_bytes"] for _, r in wire_receipts),
              "wire_commitment_sha256": sha(canonical(wire_receipts)),
              "typed_projection_commitment_sha256": sha(canonical(private)),
              "transport_or_projection_counts": dict(outcomes), "projected_support_counts": dict(support),
              "source_capacity": analysis, "raw_body_retained": False, "per_row_exported": False,
              "replication_contacted": False, "confirmation_contacted": False}
    return report, private


def fresh_write(path, value):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(canonical(value))
        handle.flush()
        os.fsync(handle.fileno())


def capture(args, frame):
    require(args.authorize == TOKEN and args.expected_frame_sha256 == FRAME_SHA256
            and args.expected_protocol_sha256 == PROTOCOL_SHA256, "owner-authorization")
    bound_parents()
    path = Path(args.output_directory)
    require(path.is_absolute() and path.parent.is_dir() and path.parent.resolve() == path.parent,
            "owner-output-directory")
    require(not path.exists() and not path.is_symlink(), "fresh-output-directory")
    require(Path(RUBY).is_file(), "independent-parser-missing")
    path.mkdir(mode=0o700)
    try:
        started = datetime.now(timezone.utc)
        report, private = run_round(frame, fetch, frame["request"]["minimum_start_spacing_seconds"])
        ended = datetime.now(timezone.utc)
        report["capture_started_utc"] = started.isoformat(timespec="seconds").replace("+00:00", "Z")
        report["capture_ended_utc"] = ended.isoformat(timespec="seconds").replace("+00:00", "Z")
        fresh_write(path / "typed-projection.private.json", private)
        fresh_write(path / "commissioning-e381.safe.json", report)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Stop("owner-output-or-run-stopped") from None
    print("E381 commissioning local custody complete")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("plan")
    actual = sub.add_parser(PHASE)
    actual.add_argument("--authorize", required=True)
    actual.add_argument("--expected-frame-sha256", required=True)
    actual.add_argument("--expected-protocol-sha256", required=True)
    actual.add_argument("--output-directory", required=True)
    args = parser.parse_args()
    try:
        frame = load_frame()
        if args.mode == "plan":
            bound_parents()
            print(canonical(only_plan(frame)).decode("ascii"), end="")
        else:
            capture(args, frame)
    except Stop as stop:
        parser.exit(2, f"E381 stopped ({stop})\n")


if __name__ == "__main__":
    main()
