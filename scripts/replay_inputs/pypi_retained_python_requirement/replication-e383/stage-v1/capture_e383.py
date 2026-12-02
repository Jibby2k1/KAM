"""Owner-authorized, exact-path E383 commissioning first round."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
from time import monotonic, sleep

from bounded_http_e383 import fetch
from prospect_e383 import (
    FRAME_PIN, HERE, SourceStop, canonical, capacity, checked, file_type, load_frame, parse_artifact,
    plain, plan, project, sha, utc_us, yanked_value,
)

PROSPECT_PIN = "883026f070c316f617252a537943d0ab18d5948a8109fa13189aa13d565e6e9d"
PHYSICAL_PIN = "65c3db3d30f660d69e03390d196cd792d7c4eed894e29e72f7d43b0679a0f496"
PLAN_PIN = "5a9af6d671ed5214ea915f2982516e4a261c6be494031fd622cc3408257e9c71"
AUTHORIZATION = "owner-authorizes-E383-first-ten-Simple-Index-metadata-reads"


def check_stage(frame):
    for name, pin in (("PROSPECTIVE_E383.md", PROSPECT_PIN), ("PHYSICAL_E383.md", PHYSICAL_PIN),
                      ("COMMISSIONING_PLAN.safe.json", PLAN_PIN)):
        try:
            data = (HERE / name).read_bytes()
        except OSError:
            raise SourceStop("stage-pin") from None
        checked(sha(data) == pin, "stage-pin")
    checked((HERE / "COMMISSIONING_PLAN.safe.json").read_bytes() == canonical(plan(frame)) + b"\n",
            "exact-plan-mismatch")


def private_project(doc, name, states, frame):
    admitted = []
    floor = utc_us(frame["clock"]["artifact_floor_utc_inclusive"])
    for row in doc["files"]:
        filename = row["filename"]
        kind = file_type(filename)
        parsed = parse_artifact(filename, kind) if kind else None
        if parsed and parsed[0] == name and plain(parsed[1]):
            uploaded = utc_us(row.get("upload-time"))
            if uploaded >= floor:
                admitted.append((filename, str(parsed[1]), uploaded,
                                 yanked_value(row.get("yanked", False)), row.get("requires-python")))
    versions = [(str(state.version), state.opened, state.literal, state.status, state.topology)
                for state in states]
    return {"typed_files": sorted(admitted), "release_observations": versions}


def run_round(frame, reader, nonce, *, wait=sleep, tick=monotonic):
    checked(isinstance(nonce, bytes) and len(nonce) == 32, "owner-commitment-nonce")
    role = frame["roles"]["commissioning"]
    cfg = frame["transport"]
    deadline = tick() + cfg["maximum_round_s"]
    last_start = None
    wire_rows, private, sources = {}, {}, {}
    transports, dispositions = Counter(), Counter()
    bytes_read = 0
    attempted = 0
    halt = None
    for slot in role["projects"]:
        if last_start is not None:
            allowance = min(deadline, last_start + cfg["minimum_start_gap_s"]) - tick()
            if allowance > 0:
                wait(allowance)
        if tick() >= deadline:
            halt = "round-deadline"
            break
        last_start = tick()
        attempted += 1
        name = slot["name"]
        try:
            data, doc, wire = reader(slot["path"], frame, deadline)
            checked(wire["body_bytes"] == len(data), "body-bytes-binding")
            bytes_read += wire["body_bytes"]
            checked(bytes_read <= cfg["body_bytes_per_round"], "round-body-cap")
            wire_rows[name] = wire
            transports["verified-representation"] += 1
            states, counts = project(data, name, frame)
            typed = private_project(doc, name, states, frame)
            private[name] = typed
            sources[name] = states
            dispositions.update(counts)
            dispositions["typed-projects"] += 1
        except SourceStop as error:
            reason = str(error)
            transports[reason] += 1
            if reason in {"http-rate-limit", "round-body-cap"}:
                halt = reason
                break
    if tick() >= deadline and halt is None:
        halt = "round-deadline"
    summary = capacity(sources, "commissioning", frame)
    if halt:
        summary["provisional-pass"] = False
    summary["status"] = ("round-stopped" if halt else
                         "provisional-capacity-pass" if summary["provisional-pass"] else "capacity-below-floor")
    safe = {
        "study": frame["study"], "phase": "commissioning-first-metadata",
        "prospect_sha256": PROSPECT_PIN, "frame_sha256": FRAME_PIN,
        "exact_plan_sha256": PLAN_PIN, "physical_protocol_sha256": PHYSICAL_PIN,
        "planned": len(role["projects"]), "attempted": attempted,
        "verified_representation_count": len(wire_rows),
        "verified_representation_body_bytes": bytes_read,
        "verified_initial_header_bytes": sum(row["header_bytes"] for row in wire_rows.values()),
        "representation_dispositions": dict(transports), "projection_dispositions": dict(dispositions),
        "capacity": summary, "halt": halt,
        "wire_commitment_sha256": sha(b"E383-wire-v1\0" + nonce + canonical(wire_rows)),
        "projection_commitment_sha256": sha(b"E383-typed-v1\0" + nonce + canonical(private)),
        "raw_body_retained": False, "per_row_exported": False, "package_payload_accessed": False,
        "confirmation_contacted": False, "replication_contacted": False,
    }
    owner = {"nonce_hex": nonce.hex(), "transport": wire_rows, "typed": private}
    return safe, owner


def write_fresh(path, report):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(canonical(report) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def start_capture(args, frame):
    checked(args.authorize == AUTHORIZATION and args.expected_frame_sha256 == FRAME_PIN
            and args.expected_physical_sha256 == PHYSICAL_PIN, "owner-authorization")
    check_stage(frame)
    path = Path(args.output_directory)
    checked(path.is_absolute() and path.parent.is_dir() and path.parent.resolve() == path.parent,
            "owner-output-parent")
    checked(not path.exists() and not path.is_symlink(), "owner-output-new")
    path.mkdir(mode=0o700)
    start = datetime.now(timezone.utc)
    safe, owner = run_round(frame, fetch, os.urandom(32))
    end = datetime.now(timezone.utc)
    safe["capture_started_utc"] = start.isoformat(timespec="seconds").replace("+00:00", "Z")
    safe["capture_ended_utc"] = end.isoformat(timespec="seconds").replace("+00:00", "Z")
    write_fresh(path / "typed-projection.private.json", owner)
    write_fresh(path / "commissioning.safe.json", safe)
    print("E383 commissioning capture finished in owner custody")


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="mode", required=True)
    sub.add_parser("plan")
    owner = sub.add_parser("commissioning")
    owner.add_argument("--authorize", required=True)
    owner.add_argument("--expected-frame-sha256", required=True)
    owner.add_argument("--expected-physical-sha256", required=True)
    owner.add_argument("--output-directory", required=True)
    args = cli.parse_args()
    try:
        frame = load_frame()
        if args.mode == "commissioning":
            start_capture(args, frame)
        else:
            check_stage(frame)
            print(canonical(plan(frame)).decode("ascii"))
    except SourceStop as failure:
        cli.exit(2, f"E383 stopped ({failure})\n")
    except OSError:
        cli.exit(2, "E383 stopped (local-stage-or-output-error)\n")


if __name__ == "__main__":
    main()
