"""Exact first-round plan and separately authorized owner-local entry point."""
import argparse
import json
from collections import Counter
import os
from pathlib import Path
import subprocess
from time import monotonic, sleep

from compact_e378 import (
    FRAME_SHA256, HERE, Stop, canonical, census, load_frame, project, require, sha,
)
from transport_e378 import HOST, fetch, request_bytes

TOKEN = "owner-authorizes-E378-commissioning-first-eight-read-only"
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


def only_plan(frame):
    planned = []
    for member in frame["roles"]["commissioning"]["members"]:
        path = member["path"]
        request = request_bytes(path, frame)
        planned.append({"method": "GET", "authority": HOST, "path": path,
                        "request_sha256": sha(request)})
    return {"study": frame["study"], "frame_sha256": FRAME_SHA256, "phase": "commissioning-a",
            "plan_only": True, "contacted": False, "exact_requests": planned, "bounds": frame["request"]}


def run_round(frame, reader, min_spacing):
    projections = {}
    wire_receipts = []
    outcomes = Counter()
    support = Counter()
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
    report = {"study": frame["study"], "frame_sha256": FRAME_SHA256, "phase": "commissioning-a",
              "attempts": attempts, "verified_representation_count": len(wire_receipts),
              "all_eight_dual_projection_pass": len(projections) == 8,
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
    require(args.authorize == TOKEN and args.expected_frame_sha256 == FRAME_SHA256,
            "owner-authorization")
    path = Path(args.output_directory)
    require(path.is_absolute() and path.parent.is_dir() and path.parent.resolve() == path.parent,
            "owner-output-directory")
    require(not path.exists() and not path.is_symlink(), "fresh-output-directory")
    require(Path(RUBY).is_file(), "independent-parser-missing")
    path.mkdir(mode=0o700)
    try:
        report, private = run_round(frame, fetch, frame["request"]["minimum_start_spacing_seconds"])
        fresh_write(path / "typed-projection.private.json", private)
        fresh_write(path / "commissioning-a.safe.json", report)
    except (OSError, ValueError, subprocess.SubprocessError):
        raise Stop("owner-output-or-run-stopped") from None
    print("E378 commissioning-a local custody complete")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("plan")
    actual = sub.add_parser("commissioning-a")
    actual.add_argument("--authorize", required=True)
    actual.add_argument("--expected-frame-sha256", required=True)
    actual.add_argument("--output-directory", required=True)
    args = parser.parse_args()
    try:
        frame = load_frame()
        if args.mode == "plan":
            print(canonical(only_plan(frame)).decode("ascii"), end="")
        else:
            capture(args, frame)
    except Stop as stop:
        parser.exit(2, f"E378 stopped ({stop})\n")


if __name__ == "__main__":
    main()
