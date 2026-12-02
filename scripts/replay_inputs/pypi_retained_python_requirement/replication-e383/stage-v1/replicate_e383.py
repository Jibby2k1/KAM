"""First E383 replication read, gated by the measured E387 dual custody receipt."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import os
from pathlib import Path
import stat
from time import monotonic, sleep

from bounded_http_e383 import fetch
from capture_e383 import PLAN_PIN, private_project, write_fresh
from confirm_e387 import (
    HEXSHA, PARENT_PIN, PHASE as CONFIRMATION_PHASE, PROTOCOL_PIN as CONFIRMATION_PROTOCOL_PIN,
    STUDY as CONFIRMATION_STUDY, authenticate_parent, cohort_prefix, local_json, original_summary,
    pinned_text, read_parent_private, rebuild, valid_transport,
)
from prospect_e383 import FRAME_PIN, HERE, SourceStop, canonical, capacity, checked, load_frame, plan, project, sha, utc_us

REPLICATION_PROTOCOL_PIN = "185e1e5f4b1c7d638efae029c5e71a92e296d8f6d9013f901a01c98b6914a282"
AUTHORIZATION = "owner-authorizes-E383-separate-first-replication-after-E387"
PHASE = "replication-first-metadata"
MAX_SAFE_BYTES = 65_536


def transport_allowlist(frame):
    """Present the frozen replication list to the original transport's single-role allowlist."""
    return {**frame, "roles": {"commissioning": frame["roles"]["replication"]}}


def replication_plan(frame):
    inherited = plan(transport_allowlist(frame))
    return {**inherited, "phase": PHASE, "requires_positive_E387": True,
            "replication_protocol_sha256": REPLICATION_PROTOCOL_PIN}


def read_small_safe(path):
    checked(path.is_absolute() and path.parent.resolve() == path.parent, "confirmation-safe-path")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        checked(stat.S_ISREG(info.st_mode) and 0 < info.st_size <= MAX_SAFE_BYTES, "confirmation-safe-size")
        data = handle.read(MAX_SAFE_BYTES + 1)
    checked(len(data) == info.st_size, "confirmation-safe-size")
    return data


def authenticate_confirmation(safe_data, safe_pin, owner, first_safe, first_ended, baseline, frame, parent_pin=PARENT_PIN):
    checked(isinstance(safe_pin, str) and HEXSHA.fullmatch(safe_pin) and sha(safe_data) == safe_pin,
            "confirmation-safe-digest")
    safe = local_json(safe_data, "confirmation-safe-json")
    expected = {"study": CONFIRMATION_STUDY, "parent_study": frame["study"],
                "phase": CONFIRMATION_PHASE, "frame_sha256": FRAME_PIN, "parent_safe_sha256": parent_pin,
                "e387_protocol_sha256": CONFIRMATION_PROTOCOL_PIN, "parent_plan_sha256": PLAN_PIN}
    checked(all(safe.get(k) == v for k, v in expected.items()), "confirmation-safe-provenance")
    checked(safe.get("decision") == "confirmed" and safe.get("halt", False) is None
            and safe.get("all_original_cutoff_capacity_equal") is True
            and all(safe.get(k) is False for k in ("raw_body_retained", "per_row_exported",
                                                     "replication_contacted", "package_payload_accessed")),
            "confirmation-safe-decision")
    checked(all(type(safe.get(k)) is int and safe[k] == v for k, v in {
        "original_planned_projects": 10, "original_admitted_projects": 9, "original_excluded_projects": 1,
        "attempted": 9, "verified_representation_count": 9, "equal_prefix_projects": 9,
        "parsed_prefix_projects": 9}.items())
        and safe.get("dispositions") == {"prefix-equal": 9}
        and safe.get("transport_dispositions") == {"verified-representation": 9},
        "confirmation-safe-denominator")
    checked(canonical(safe.get("parent_capacity")) == canonical(first_safe["capacity"]), "confirmation-capacity-parent")
    started = utc_us(safe.get("capture_started_utc"))
    ended = utc_us(safe.get("capture_ended_utc"))
    checked(first_ended <= started <= ended, "confirmation-chronology")
    checked(isinstance(owner, dict) and set(owner) == {
        "nonce_hex", "first_prefix", "observed_prefix", "typed", "transport", "paired_agreement"},
        "confirmation-private-schema")
    nonce_hex = owner["nonce_hex"]
    checked(isinstance(nonce_hex, str) and HEXSHA.fullmatch(nonce_hex), "confirmation-private-nonce")
    nonce = bytes.fromhex(nonce_hex)
    checked(all(isinstance(owner[k], dict) and set(owner[k]) == set(baseline)
                for k in ("first_prefix", "observed_prefix", "typed", "transport", "paired_agreement"))
            and all(v is True for v in owner["paired_agreement"].values()), "confirmation-private-complete")
    for part, domain, key in (
        ("first_prefix", b"E387-original-v1\0", "original_prefix_commitment_sha256"),
        ("observed_prefix", b"E387-observed-v1\0", "observed_prefix_commitment_sha256"),
        ("transport", b"E387-wire-v1\0", "transport_commitment_sha256"),
    ):
        checked(sha(domain + nonce + canonical(owner[part])) == safe.get(key), "confirmation-private-commitment")
    for row in owner["transport"].values():
        valid_transport(row, frame)
    checked(sum(v["body_bytes"] for v in owner["transport"].values()) == safe.get("verified_representation_body_bytes")
            and sum(v["header_bytes"] for v in owner["transport"].values()) == safe.get("verified_initial_header_bytes"),
            "confirmation-wire-total")
    role = frame["roles"]["commissioning"]
    rebuilt = {name: rebuild(name, typed, frame) for name, typed in owner["typed"].items()}
    recompute_first = {name: cohort_prefix(files, states, role, frame) for name, (files, states) in baseline.items()}
    recompute_second = {name: cohort_prefix(files, states, role, frame) for name, (files, states) in rebuilt.items()}
    checked(canonical(recompute_first) == canonical(owner["first_prefix"])
            == canonical(owner["observed_prefix"]) == canonical(recompute_second), "confirmation-private-prefix-replay")
    stats = original_summary({name: states for name, (_, states) in rebuilt.items()}, frame)
    checked(canonical(stats) == canonical(first_safe["capacity"]), "confirmation-private-census-replay")
    return ended


def live_reader(path, frame, deadline):
    return fetch(path, transport_allowlist(frame), deadline)


def run_replication(frame, reader, nonce, confirmation_pin, *, tick=monotonic, wait=sleep):
    checked(isinstance(nonce, bytes) and len(nonce) == 32, "replication-nonce")
    role = frame["roles"]["replication"]
    config = frame["transport"]
    deadline = tick() + config["maximum_round_s"]
    wire, observations, typed = {}, {}, {}
    transport_counts, projection_counts = Counter(), Counter()
    attempts, bytes_read, last_start, halt = 0, 0, None, None
    for member in role["projects"]:
        if last_start is not None:
            delay = min(deadline, last_start + config["minimum_start_gap_s"]) - tick()
            if delay > 0:
                wait(delay)
        if tick() >= deadline:
            halt = "round-deadline"
            break
        last_start = tick()
        attempts += 1
        name = member["name"]
        try:
            body, doc, receipt = reader(member["path"], frame, deadline)
            valid_transport(receipt, frame)
            checked(len(body) == receipt["body_bytes"] and sha(body) == receipt["body_sha256"],
                    "replication-body-binding")
            bytes_read += receipt["body_bytes"]
            checked(bytes_read <= config["body_bytes_per_round"], "round-body-cap")
            wire[name] = receipt
            transport_counts["verified-representation"] += 1
            states, counts = project(body, name, frame)
            typed[name] = private_project(doc, name, states, frame)
            observations[name] = states
            projection_counts.update(counts)
            projection_counts["typed-projects"] += 1
        except SourceStop as failure:
            reason = str(failure)
            transport_counts[reason] += 1
            if reason in {"http-rate-limit", "round-body-cap"}:
                halt = reason
                break
    if tick() >= deadline and halt is None:
        halt = "round-deadline"
    result = capacity(observations, "replication", frame)
    if halt:
        result["provisional-pass"] = False
    result["status"] = ("round-stopped" if halt else
                        "provisional-capacity-pass" if result["provisional-pass"] else "capacity-below-floor")
    safe = {
        "study": frame["study"], "phase": PHASE, "frame_sha256": FRAME_PIN,
        "first_safe_sha256": PARENT_PIN, "e387_confirmed_safe_sha256": confirmation_pin,
        "replication_protocol_sha256": REPLICATION_PROTOCOL_PIN,
        "replication_plan_sha256": sha(canonical(replication_plan(frame)) + b"\n"),
        "planned": 10, "attempted": attempts, "halt": halt, "capacity": result,
        "verified_representation_count": len(wire), "verified_representation_body_bytes": bytes_read,
        "verified_initial_header_bytes": sum(value["header_bytes"] for value in wire.values()),
        "representation_dispositions": dict(transport_counts), "projection_dispositions": dict(projection_counts),
        "wire_commitment_sha256": sha(b"E383-replication-wire-v1\0" + nonce + canonical(wire)),
        "projection_commitment_sha256": sha(b"E383-replication-typed-v1\0" + nonce + canonical(typed)),
        "raw_body_retained": False, "per_row_exported": False, "package_payload_accessed": False,
        "replication_confirmation_contacted": False,
    }
    return safe, {"nonce_hex": nonce.hex(), "transport": wire, "typed": typed}


def verify_stage(frame):
    pinned_text()
    checked(sha((HERE / "PROSPECTIVE_REPLICATION_E383.md").read_bytes()) == REPLICATION_PROTOCOL_PIN
            and (HERE / "REPLICATION_PLAN.safe.json").read_bytes() == canonical(replication_plan(frame)) + b"\n",
            "replication-stage-pin")


def clock_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def owner_replicate(args, frame):
    checked(args.authorize == AUTHORIZATION and args.expected_replication_sha256 == REPLICATION_PROTOCOL_PIN,
            "replication-owner-authorization")
    verify_stage(frame)
    dest = Path(args.output_directory)
    checked(dest.is_absolute() and dest.parent.is_dir() and dest.parent.resolve() == dest.parent
            and not dest.exists() and not dest.is_symlink(), "replication-fresh-owner-output")
    first, first_ended, baseline = authenticate_parent(
        (HERE / "E383_FIRST_ROUND.safe.json").read_bytes(),
        read_parent_private(Path(args.first_private)), frame,
    )
    measured = read_small_safe(Path(args.confirmation_safe))
    checked(sha(measured) == args.expected_confirmation_sha256, "confirmation-safe-digest")
    confirmed_ended = authenticate_confirmation(
        measured, args.expected_confirmation_sha256, read_parent_private(Path(args.confirmation_private)),
        first, first_ended, baseline, frame,
    )
    start = clock_utc()
    checked(utc_us(start) >= confirmed_ended, "replication-before-confirmation-close")
    dest.mkdir(mode=0o700)
    result, private = run_replication(frame, live_reader, os.urandom(32), args.expected_confirmation_sha256)
    result["capture_started_utc"], result["capture_ended_utc"] = start, clock_utc()
    write_fresh(dest / "replication.private.json", private)
    write_fresh(dest / "replication.safe.json", result)
    print("E383 provisional replication capture finished in owner custody")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("plan")
    live = sub.add_parser("replicate")
    for name in ("authorize", "expected-replication-sha256", "confirmation-safe", "expected-confirmation-sha256",
                 "first-private", "confirmation-private", "output-directory"):
        live.add_argument("--" + name, required=True)
    args = parser.parse_args()
    try:
        frame = load_frame()
        if args.mode == "replicate":
            owner_replicate(args, frame)
        else:
            verify_stage(frame)
            print(canonical(replication_plan(frame)).decode("ascii"))
    except SourceStop as stop:
        parser.exit(2, f"E383 replication stopped ({stop})\n")
    except (OSError, KeyError, TypeError, ValueError):
        parser.exit(2, "E383 replication stopped (local-custody-or-contract-error)\n")


if __name__ == "__main__":
    main()
