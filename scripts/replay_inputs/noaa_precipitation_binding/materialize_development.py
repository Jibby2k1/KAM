"""Admit exact local NOAA development packets and build a private source handoff."""

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import date
import hmac
import json
import os
from pathlib import Path
import re
import stat

from qualify import HOME, digest, is_checkerboard, label
from qualify_development import (
    PROSPECT_COMMIT, aggregate_capacity, load_design, packet_directory, plan, read_daily,
)


PROTOCOL = "kam-noaa-ghcnd-western-development-materialization-v1"
METADATA_SHA256 = "67a1d2e3076833786e5ee8e85f40cb94c637441b337cb1183f0e42d73490f5b4"
CAPACITY_SHA256 = "078a460564b8a3f190571170a19b0dece559aac6f7c1fa26228fbb6a0fa35c3d"
PACKET_SET_SHA256 = "bab000c706b11b7ce050c09b3c2b4692c4f3e26cc24fda7ce260f85538a6b973"
ASSIGNMENT_SHA256 = "31aa597d66610b5f7559b83da5049f2fe0b66093e0aeb129f33dab471a2f3be4"


@dataclass(frozen=True)
class NativeContext:
    block: str
    lane: str
    stations: tuple[str, str]
    days: tuple[date, date]
    labels: tuple[tuple[bool, bool], tuple[bool, bool]]


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def checked_document(path, expected_sha):
    raw = path.read_bytes()
    if digest(raw) != expected_sha:
        raise ValueError(f"the published development receipt changed: {path.name}")
    return json.loads(raw)


def private_directory(path):
    packet_directory(path)
    if path.stat().st_uid != os.geteuid():
        raise ValueError("the private input or output directory must be owned by this process user")


def read_private(path, cap):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("a raw response or alias key is not an owner-only file")
        if not 0 < info.st_size <= cap:
            raise ValueError("a raw response or alias key exceeds its permitted size")
        raw = stream.read(cap + 1)
    if not raw or len(raw) > cap or len(raw) != info.st_size:
        raise ValueError("a private raw input changed length during admission")
    return raw


def exact_batches(directory, expected, expected_bytes, cfg):
    """Authenticate all response packets as a group before any CSV decode."""
    private_directory(directory)
    if not expected or any(re.fullmatch(r"[0-9a-f]{64}", pin) is None for pin in expected):
        raise ValueError("the public safe receipt is missing an exact response commitment")
    names = [f"value-{i:02}.csv" for i in range(1, len(expected) + 1)]
    if set(names) != {path.name for path in directory.iterdir()}:
        raise ValueError("the raw response directory must contain exactly the published ordered batches")
    packets = tuple(read_private(directory / name, cfg["station_batch_bytes"]) for name in names)
    mismatches = [i for i, (raw, pin) in enumerate(zip(packets, expected, strict=True), 1) if digest(raw) != pin]
    if mismatches:
        slots = ", ".join(f"{i:02}" for i in mismatches)
        raise ValueError(f"exact NOAA response bytes unavailable for batch slots {slots}")
    actual_bytes = sum(map(len, packets))
    if actual_bytes != expected_bytes or actual_bytes > cfg["weather_value_transfer_bytes_max"]:
        raise ValueError("the raw response byte count differs from the passing NOAA receipt")
    return packets


def recover_contexts(roster, values, cfg):
    selected = []

    def take(block, lane, stations, chosen):
        first, second, labels = chosen
        selected.append(NativeContext(block, lane, stations, (first, second), labels))

    capacity = aggregate_capacity(roster, values, cfg, on_selected=take)
    return capacity, selected


def decode_roster(roster, packets, safe, cfg):
    size = cfg["station_batch_size"]
    ordered = [station for _, _, station in roster]
    batches = [ordered[i:i+size] for i in range(0, len(ordered), size)]
    values, counts = {}, Counter()
    for stations, raw in zip(batches, packets, strict=True):
        decoded, exclusions = read_daily(raw, stations, cfg)
        values.update(decoded)
        counts.update(exclusions)
    if dict(counts) != safe["value_source_counts"]:
        raise ValueError("recomputed NOAA endpoint eligibility differs from the passing receipt")

    capacity, selected = recover_contexts(roster, values, cfg)
    if capacity != safe["capacity"] or capacity.get("passes") is not True:
        raise ValueError("recomputed context capacity differs from the passing receipt")
    reversed_values = {station: dict(reversed(series.items())) for station, series in reversed(values.items())}
    if recover_contexts(roster, reversed_values, cfg) != (capacity, selected):
        raise ValueError("western context assignments depend on response iteration order")
    return selected, values


def exact_native_inputs(metadata_dir, response_dir):
    cfg, lock, scout, scout_lock = load_design()
    private_directory(metadata_dir)
    metadata = checked_document(HOME / "development_metadata_snapshot.safe.json", METADATA_SHA256)
    safe = checked_document(HOME / "development_capacity.safe.json", CAPACITY_SHA256)
    if (safe["decision"] != "development_capacity_pass" or safe["prospective_git_commit"] != PROSPECT_COMMIT
            or safe["protocol"] != cfg["protocol"] or metadata["protocol"] != cfg["protocol"]
            or safe["metadata_receipt_sha256"] != METADATA_SHA256
            or metadata["metadata_packet_set_sha256"] != PACKET_SET_SHA256
            or metadata["value_files_opened"] is not False
            or safe["independent_role_opened"] is not False or safe["model_inputs_or_scores_produced"] is not False):
        raise ValueError("the source-only western 2025 admission chain changed")
    roster, reconstructed = plan(cfg, lock, scout, scout_lock, replay=metadata_dir)
    if reconstructed != metadata or len(roster) != 72 or safe["ordered_roster_sha256"] != metadata["ordered_roster_sha256"]:
        raise ValueError("the retained NOAA packets did not replay the exact western roster")
    pins = safe["station_value_batches_sha256_in_metadata_order"]
    if len(pins) != 18 or safe["station_value_batches"] != 18:
        raise ValueError("the frozen western development release requires all 18 response batches")
    packets = exact_batches(response_dir, pins, safe["station_value_bytes_total"], cfg)
    selected, values = decode_roster(roster, packets, safe, cfg)
    if Counter(case.lane for case in selected) != {"diagnostic": 14, "filler": 14}:
        raise ValueError("reconstructed NOAA assignment did not preserve the exact 14 plus 14 panel")
    if assignment_commitment(selected) != ASSIGNMENT_SHA256:
        raise ValueError("the true selected NOAA contexts differ from their verified assignment commitment")
    return cfg, safe, roster, selected, values


def opaque(secret, domain, *items):
    return hmac.digest(secret, encode((PROTOCOL, domain, *items)), "sha256").hex()


def assignment_commitment(cases):
    return digest(encode(sorted((case.block, case.lane, case.stations,
                                 [day.isoformat() for day in case.days]) for case in cases)))


def handoff(cases, values, cfg, secret, batch_by_station):
    """Prepare typed observation contexts, separate requests and separate grading."""
    if len(secret) != 32:
        raise ValueError("a private 32-byte alias key is required")
    worker_contexts, worker_requests, source_keys, grade_keys = [], [], [], []
    seen_stations, seen_days = set(), set()

    for case in cases:
        stations, days = case.stations, case.days
        if (len(set(stations)) != 2 or len(set(days)) != 2
                or (days[1] - days[0]).days < cfg["minimum_days_between_dates"]
                or set(stations) & seen_stations or set(days) & seen_days):
            raise ValueError("selected contexts lost original station or calendar independence")
        if case.lane not in ("diagnostic", "filler") or (case.lane == "diagnostic") != is_checkerboard(case.labels):
            raise ValueError("the passing western roster lost its diagnostic or natural-filler role")
        seen_stations.update(stations)
        seen_days.update(days)
        identity = (stations, tuple(day.isoformat() for day in days))
        context_id = opaque(secret, "context", identity)
        station_slots = sorted(range(2), key=lambda index: opaque(secret, "station-slot", context_id, index))
        date_slots = sorted(range(2), key=lambda index: opaque(secret, "date-slot", context_id, index))
        context = {"context_id": context_id, "observations": []}
        same_source = set()

        for date_slot, date_index in enumerate(date_slots):
            for station_slot, station_index in enumerate(station_slots):
                day, station = days[date_index], stations[station_index]
                amount, flag = values[station][day]
                truth = label(amount, cfg)
                if truth is None or truth != case.labels[date_index][station_index]:
                    raise ValueError("the selected observation no longer supports its independently decoded endpoint")
                same_source.add(flag)
                scope = [station_slot, date_slot]
                observation_id = opaque(secret, "observation", context_id, scope)
                view_id = opaque(secret, "query", context_id, scope)
                context["observations"].append({"observation_id": observation_id, "scope": scope,
                                                "amount_tenths": amount})
                worker_requests.append({"view_id": view_id, "context_id": context_id, "scope": scope})
                source_keys.append({"observation_id": observation_id, "facility_family": station,
                                    "publisher_date": day.isoformat(), "measurement_source_flag": flag,
                                    "response_batch": batch_by_station[station], "geography_block": case.block})
                grade_keys.append({
                    "view_id": view_id, "context_id": context_id, "source_lane": case.lane,
                    "world": "observed", "answer_endpoint": "at_least_1_mm" if truth else "recorded_zero",
                    "evidence_observation_id": observation_id,
                })
        if len(same_source) != 1:
            raise ValueError("the native context lost its common publisher measurement source")
        worker_contexts.append(context)

    documents = {
        "worker/evidence.json": {"contexts": sorted(worker_contexts, key=lambda row: row["context_id"])},
        "worker/requests.json": {"requests": sorted(worker_requests, key=lambda row: row["view_id"])},
        "custody/source_key.json": {"observations": sorted(source_keys, key=lambda row: row["observation_id"])},
        "custody/grade_key.json": {"views": sorted(grade_keys, key=lambda row: row["view_id"])},
    }
    for file_path, content in documents.items():
        rows = next(iter(content.values()))
        first_key = ("context_id" if file_path.endswith("evidence.json") else
                     "observation_id" if file_path.endswith("source_key.json") else "view_id")
        if len({entry[first_key] for entry in rows}) != len(rows):
            raise ValueError("opaque source handoff identifiers collided")
    return documents


def write_private(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def publish_private(output, documents, manifest):
    # The private completion manifest is published last. An interrupted output
    # folder without it has no successful release and cannot be overwritten.
    private_directory(output.parent)
    output.mkdir(mode=0o700)
    (output / "worker").mkdir(mode=0o700)
    (output / "custody").mkdir(mode=0o700)
    for path, content in documents.items():
        write_private(output / path, encode(content))
    write_private(output / "custody/release.private.json", encode(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-packets", type=Path, required=True)
    parser.add_argument("--value-responses", type=Path, required=True)
    parser.add_argument("--alias-key", type=Path, help="Required only to create a private release")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--release", type=Path, metavar="NEW_OWNER_ONLY_DIRECTORY")
    args = parser.parse_args()

    if args.release and not args.alias_key:
        parser.error("--release requires an owner-only 32-byte --alias-key")
    cfg, safe, roster, cases, values = exact_native_inputs(args.metadata_packets, args.value_responses)
    receipt = {
        "protocol": PROTOCOL, "pre_value_metadata_sha256": METADATA_SHA256,
        "public_capacity_sha256": CAPACITY_SHA256, "metadata_packet_set_sha256": PACKET_SET_SHA256,
        "ordered_roster_sha256": safe["ordered_roster_sha256"], "assignment_sha256": assignment_commitment(cases),
        "complete_contexts": len(cases), "individual_query_views": 4 * len(cases),
        "verified_response_packets": len(safe["station_value_batches_sha256_in_metadata_order"]),
        "verified_response_bytes": safe["station_value_bytes_total"],
        "release_created": bool(args.release),
    }
    if args.release:
        secret = read_private(args.alias_key, 32)
        batch_by_station = {station: index // cfg["station_batch_size"] + 1
                            for index, (_, _, station) in enumerate(roster)}
        documents = handoff(cases, values, cfg, secret, batch_by_station)
        manifest = receipt | {"world": "observed",
                              "output_sha256": {path: digest(encode(document)) for path, document in documents.items()}}
        publish_private(args.release, documents, manifest)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
