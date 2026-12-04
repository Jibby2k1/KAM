"""Qualify a locked, bounded western 2025 NOAA development source only."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import date
from decimal import Decimal, InvalidOperation
from io import StringIO
from itertools import combinations, product
import json
import os
from pathlib import Path
import re
import stat
from urllib.parse import urlencode

from qualify import (
    HOME, Facility, digest, distance_km, fetch, greedy_lane, isolated_axis_oracle,
    is_checkerboard, label, load_prospect, same_source_days, tie_key,
)


PROSPECT_FILES = ("development_prospect.json", "DEVELOPMENT_PROSPECTIVE.md")
PROSPECT_COMMIT = "532edd7f79707b0915c614f18e914dfc53aed7fc"
CATALOG_DIGESTS = "metadata_catalog_sha256_by_block"
LANES = ("filler", "diagnostic")
NON_MAINLAND = {"AK", "HI", "PR", "PI", "GU", "VI"}


def load_design():
    lock = dict(reversed(line.split()) for line in (HOME / "DEVELOPMENT_PROSPECT.sha256").read_text().splitlines())
    if set(lock) != set(PROSPECT_FILES) or any(digest((HOME / name).read_bytes()) != lock[name] for name in PROSPECT_FILES):
        raise ValueError("development prospect changed")
    cfg = json.loads((HOME / PROSPECT_FILES[0]).read_text())
    scout, scout_lock = load_prospect()
    if (cfg["start"], cfg["end"]) != ("2025-01-01", "2025-12-31"):
        raise ValueError("this executable admits western 2025 only")
    if cfg["longitude_edges"][-1] > scout["future_role_plan"]["development_maximum_longitude"]:
        raise ValueError("a geography outside the development role was requested")
    if cfg["station_batch_size"] > 4 or cfg["stations_per_block"] > 8 or cfg["fetch_workers"] > 3:
        raise ValueError("the bounded development cap changed")
    return cfg, lock, scout, scout_lock


def blocks(cfg):
    lat, lon = cfg["latitude_edges"], cfg["longitude_edges"]
    for i, j in product(range(len(lat) - 1), range(len(lon) - 1)):
        yield f"{i+1}-{j+1}", (lat[i+1], lon[j], lat[i], lon[j+1])


def in_block(facility, box):
    north, west, south, east = box
    return (facility.state not in NON_MAINLAND and south <= facility.lat < north
            and west <= facility.lon < east)


def query_url(root, fields):
    return root + "?" + urlencode(fields)


def catalog_query(cfg, box):
    return query_url(cfg["search_url"], {
        "dataset": "daily-summaries", "startDate": cfg["start"] + "T00:00:00",
        "endDate": cfg["end"] + "T23:59:59", "bbox": ",".join(map(str, box)),
        "dataTypes": "PRCP", "limit": cfg["metadata_results_per_block"], "offset": 0,
    })


def accepted_catalog(raw, cfg):
    result = {}
    doc = json.loads(raw)
    files = doc["results"]
    if len(files) > cfg["metadata_results_per_block"]:
        raise ValueError("catalog returned more than its registered metadata page")
    for entry in files:
        for record in entry["stations"]:
            station = record["id"]
            if not re.fullmatch(cfg["station_id_pattern"], station):
                continue
            precipitation = [r for r in record["dataTypes"] if r["id"] == "PRCP"]
            if len(precipitation) != 1:
                continue
            item = precipitation[0]
            if (item["startDate"][:10] <= cfg["start"] and item["endDate"][:10] >= cfg["end"]
                    and float(item["coverage"]) >= cfg["minimum_catalog_prcp_coverage_percent"]):
                result[station] = record["id"]
    return set(result), len(files), int(doc["totalCount"])


def registry_for(raw, wanted):
    facilities, aliases = {}, {}
    for row in raw.decode("latin-1").splitlines():
        station = row[:11]
        if station not in wanted:
            continue
        site = Facility(station, float(row[12:20]), float(row[21:30]), row[38:40])
        alias = re.sub(r"[^a-z0-9]+", " ", row[41:71].casefold()).strip()
        if (not alias or site.station in facilities or not (-90 <= site.lat <= 90 and -180 <= site.lon <= 180)
                or not site.state.isalpha()):
            raise ValueError("an eligible facility has missing or ambiguous registry metadata")
        facilities[station], aliases[station] = site, alias
    return facilities, aliases


def choose_roster(metadata, facilities, aliases, cfg, reserved):
    selected, cells, reserved_aliases = [], {}, {aliases[station] for station in reserved}
    bound = list(sorted(reserved))
    run_salt = {"salt": cfg["source_selector_salt"]}
    for block, box in blocks(cfg):
        candidates = metadata[block] & facilities.keys()
        picked = []
        for station in sorted(candidates, key=lambda name: tie_key(run_salt, "registry-roster", block, name)):
            if station in reserved or not in_block(facilities[station], box):
                continue
            if aliases[station] in reserved_aliases or any(
                distance_km(facilities[station], facilities[prior]) <= cfg["facility_radius_km"] for prior in bound
            ):
                continue
            picked.append(station)
            bound.append(station)
            reserved_aliases.add(aliases[station])
            if len(picked) == cfg["stations_per_block"]:
                break
        cells[block] = Counter()
        for index, station in enumerate(picked):
            lane = "diagnostic" if index % 2 == 0 else "filler"
            selected.append((block, lane, station))
            cells[block][lane] += 1
    return selected, cells


def packet_directory(path):
    if path and (path.is_symlink() or stat.S_IMODE(path.stat().st_mode) != 0o700 or not path.is_dir()):
        raise ValueError("publisher metadata packets require a mode-0700 private directory")


def metadata_packet(name, url, cap, timeout, preserve, replay):
    retained = preserve / name if preserve else None
    source = replay / name if replay else (retained if retained and retained.exists() else None)
    if source:
        if source.is_symlink() or stat.S_IMODE(source.stat().st_mode) & 0o077:
            raise ValueError("a retained publisher metadata file is not owner-only")
        with source.open("rb") as stream:
            payload = stream.read(cap + 1)
        if not payload or len(payload) > cap:
            raise ValueError("a retained publisher metadata file violates the frozen cap")
        return payload
    payload = fetch(url, cap, timeout)
    if preserve:
        with os.fdopen(os.open(preserve / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    return payload


def plan(cfg, lock, scout, scout_lock, preserve=None, replay=None):
    timeout = cfg["read_timeout_s"]

    def one(item):
        block, box = item
        payload = metadata_packet("catalog-" + block + ".json", catalog_query(cfg, box),
                                  cfg["search_bytes_per_block"], timeout, preserve, replay)
        return block, digest(payload), accepted_catalog(payload, cfg)

    with ThreadPoolExecutor(max_workers=cfg["fetch_workers"]) as workers:
        catalog = list(workers.map(one, blocks(cfg)))
    metadata = {block: row[0] for block, _, row in catalog}
    origins = set(scout["pilot_station_ids"])
    all_sites = set().union(origins, *metadata.values())
    raw_registry = metadata_packet("station-registry.txt", scout["archive"] + "ghcnd-stations.txt",
                                   scout["registry_bytes_maximum"], timeout, preserve, replay)
    facilities, aliases = registry_for(raw_registry, all_sites)
    if not origins <= facilities.keys():
        raise ValueError("the registry no longer binds all reserved pilot facilities")
    roster, table = choose_roster(metadata, facilities, aliases, cfg, origins)
    ceiling = {lane: sum(count[lane] // 2 for count in table.values()) for lane in LANES}
    blocks_with_room = {lane: sum(count[lane] >= 2 for count in table.values()) for lane in LANES}
    possible = (ceiling["diagnostic"] >= cfg["minimum_diagnostic_contexts"]
                and ceiling["filler"] >= cfg["minimum_natural_noncheckerboard_fillers"]
                and min(blocks_with_room.values()) >= cfg["minimum_distinct_blocks_per_lane"])
    packets = {"station-registry.txt": digest(raw_registry)}
    packets.update({"catalog-" + block + ".json": pin for block, pin, _ in catalog})
    return roster, {
        "protocol": cfg["protocol"], "phase": "metadata", "independent_role_opened": False,
        "model_inputs_or_scores_produced": False, "value_files_opened": False,
        "prospect_sha256": lock, "scout_prospect_sha256": scout_lock,
        "station_registry_sha256": digest(raw_registry),
        "metadata_packet_set_sha256": digest(json.dumps(packets, sort_keys=True, separators=(",", ":")).encode()),
        "ordered_roster_sha256": digest(json.dumps(roster, separators=(",", ":")).encode()),
        "metadata_catalog_sha256_by_block": {block: pin for block, pin, _ in catalog},
        "catalog_returned_by_block": {block: row[1] for block, _, row in catalog},
        "catalog_total_matches_by_block": {block: row[2] for block, _, row in catalog},
        "catalog_active_precip_station_candidates_by_block": {block: len(row[0]) for block, _, row in catalog},
        "roster_counts_by_block": {block: dict(count) for block, count in table.items()},
        "distinct_new_sites_planned": len(roster), "reserved_prior_station_ids": len(origins),
        "maximum_possible_contexts_by_lane": ceiling,
        "blocks_with_capacity_by_lane": blocks_with_room,
        "decision": "metadata_capacity_pass" if possible else "metadata_capacity_stop",
    }


def values_url(cfg, stations):
    return query_url(cfg["data_url"], {
        "dataset": "daily-summaries", "stations": ",".join(stations), "startDate": cfg["start"],
        "endDate": cfg["end"], "dataTypes": "PRCP", "units": "metric", "format": "csv",
        "includeAttributes": "true",
    })


def read_daily(raw, stations, cfg):
    bounds = date.fromisoformat(cfg["start"]), date.fromisoformat(cfg["end"])
    fields = ("STATION", "DATE", "PRCP", "PRCP_ATTRIBUTES")
    reader = csv.DictReader(StringIO(raw.decode("utf-8-sig"), newline=""))
    if reader.fieldnames is None or tuple(reader.fieldnames) != fields:
        raise ValueError("the NOAA 2025 subset response is missing its expected metric PRCP columns")
    source = {station: {} for station in stations}
    counts = Counter()
    prior = set()
    for row in reader:
        station, day = row["STATION"], date.fromisoformat(row["DATE"])
        if station not in source or not bounds[0] <= day <= bounds[1] or (station, day) in prior:
            raise ValueError("out-of-scope or duplicate station-day in NOAA subset")
        prior.add((station, day))
        amount = row["PRCP"]
        if not amount:
            counts["missing_amount"] += 1
            continue
        attributes = row["PRCP_ATTRIBUTES"].split(",")
        if len(attributes) != 4:
            counts["excluded_missing_or_unrecognized_flags"] += 1
            continue
        measurement, quality, code, _ = [item.strip() for item in attributes]
        if measurement or quality or code not in cfg["source_codes"]:
            counts["excluded_measurement_quality_or_source"] += 1
            continue
        try:
            native = Decimal(amount) * 10
        except InvalidOperation:
            counts["excluded_non_native_or_invalid_amount"] += 1
            continue
        if not native.is_finite() or native < 0 or native != native.to_integral_value():
            counts["excluded_non_native_or_invalid_amount"] += 1
            continue
        counts["clean_precipitation_days"] += 1
        if label(int(native), cfg) is None:
            counts["clean_days_between_endpoints"] += 1
            continue
        source[station][day] = int(native), code
        counts["usable_endpoint_days"] += 1
        counts[f"native_source_flag_{code}_days"] += 1
    counts["reported_station_days"] = len(prior)
    return source, counts


def aggregate_capacity(roster, values, cfg, *, on_selected=None):
    by_cell = {(block, lane): [] for block, _ in blocks(cfg) for lane in LANES}
    minimum = cfg["minimum_station_usable_endpoint_dates"]
    for block, lane, station in roster:
        if len(values[station]) >= minimum:
            by_cell[block, lane].append(station)
    run_cfg = {"salt": cfg["source_selector_salt"], "min_days_between_dates": cfg["minimum_days_between_dates"]}
    counts = {lane: {} for lane in LANES}
    used_dates = set()
    for lane in LANES:
        for block, _ in blocks(cfg):
            members = by_cell[block, lane]
            pairs = sorted(combinations(members, 2), key=lambda pair: tie_key(run_cfg, "block-station-pair", *pair))
            ranked = [(a, b, same_source_days(values[a], values[b], cfg)) for a, b in pairs]
            tally = Counter({"qualified_stations": len(members), "contexts": 0, "noncheckerboard": 0, "checkerboard": 0})
            callback = None
            if on_selected is not None:
                def callback(stations, chosen):
                    on_selected(block, lane, stations, chosen)
            for _, _, cells in greedy_lane(lane, ranked, dict(zip(members, members, strict=True)), run_cfg,
                                            used_dates, on_selected=callback):
                check = is_checkerboard(cells)
                tally.update({"contexts": 1, "checkerboard": int(check), "noncheckerboard": int(not check)})
                if lane == "diagnostic" and isolated_axis_oracle(cells) != (2, 2):
                    raise AssertionError("the diagnostic set leaked to a one-factor oracle")
                if tally["contexts"] >= cfg["cap_qualified_contexts_per_block_per_lane"]:
                    break
            counts[lane][block] = dict(tally)

    def lane_summary(lane, tally):
        entries = counts[lane].values()
        return sum(row[tally] for row in entries), sum(row[tally] > 0 for row in entries)

    diagnostic, diag_blocks = lane_summary("diagnostic", "checkerboard")
    filler, filler_blocks = lane_summary("filler", "noncheckerboard")
    selected = sum(row["contexts"] for lane in counts.values() for row in lane.values())
    if len(used_dates) != 2 * selected:
        raise AssertionError("selected contexts reused a calendar date")
    return {
        "capacity_by_block_and_lane": counts,
        "selected_diagnostic_checkerboards": diagnostic, "selected_filler_noncheckerboards": filler,
        "diagnostic_geographic_blocks": diag_blocks, "noncheckerboard_filler_geographic_blocks": filler_blocks,
        "station_only_oracle_correct": 2 * diagnostic, "date_only_oracle_correct": 2 * diagnostic,
        "checked_diagnostic_views": 4 * diagnostic, "selected_distinct_facilities": 2 * selected,
        "selected_distinct_calendar_dates": len(used_dates),
        "filler_geometry_selected_before_diagnostic_labels": True,
        "passes": (diagnostic >= cfg["minimum_diagnostic_contexts"]
                   and filler >= cfg["minimum_natural_noncheckerboard_fillers"]
                   and min(diag_blocks, filler_blocks) >= cfg["minimum_distinct_blocks_per_lane"]),
    }


def admit_reconstructed_metadata(metadata, sealed):
    # The API can revise transport metadata in place. Both byte receipts are
    # retained. Roster, site-registry bytes, eligibility, counts and decisions
    # must match exactly before any value request can proceed.
    changed = {name for name in metadata.keys() | sealed.keys()
               if name != CATALOG_DIGESTS and metadata.get(name) != sealed.get(name)}
    if changed or CATALOG_DIGESTS not in sealed or metadata["decision"] != "metadata_capacity_pass":
        raise ValueError("sealed western metadata admission failed: " + ", ".join(sorted(changed or {"capacity"})))


def qualify(cfg, roster, metadata, sealed, sealed_hash):
    admit_reconstructed_metadata(metadata, sealed)
    size = cfg["station_batch_size"]
    ordered = [station for _, _, station in roster]
    batches = [ordered[i:i+size] for i in range(0, len(ordered), size)]
    if len(batches) * cfg["station_batch_bytes"] > cfg["weather_value_transfer_bytes_max"]:
        raise ValueError("the maximum cumulative western measurement download exceeds the prospect")

    def one(stations):
        raw = fetch(values_url(cfg, stations), cfg["station_batch_bytes"], cfg["read_timeout_s"])
        source, exclusions = read_daily(raw, stations, cfg)
        return len(raw), digest(raw), source, exclusions

    with ThreadPoolExecutor(max_workers=cfg["fetch_workers"]) as workers:
        complete = list(workers.map(one, batches))
    records, counts = {}, Counter()
    for _, _, admitted, reasons in complete:
        records.update(admitted)
        counts.update(reasons)
    capacity = aggregate_capacity(roster, records, cfg)
    return {
        "protocol": cfg["protocol"], "phase": "western_2025_source_capacity",
        "decision": "development_capacity_pass" if capacity["passes"] else "development_capacity_stop",
        "prospective_git_commit": PROSPECT_COMMIT,
        "metadata_receipt_sha256": sealed_hash, "ordered_roster_sha256": metadata["ordered_roster_sha256"],
        "catalog_sha256_during_measurement_revalidation_by_block": metadata[CATALOG_DIGESTS],
        "raw_catalog_byte_mismatches_on_revalidation": sum(
            pin != sealed[CATALOG_DIGESTS][block] for block, pin in metadata[CATALOG_DIGESTS].items()
        ),
        "station_value_batches_sha256_in_metadata_order": [pin for _, pin, _, _ in complete],
        "station_value_bytes_total": sum(n for n, _, _, _ in complete), "station_value_batches": len(complete),
        "value_source_counts": dict(counts), "capacity": capacity,
        "independent_role_opened": False, "model_inputs_or_scores_produced": False,
        "measurement_scope": "western roster only, 2025 daily PRCP",
    }


def seal_metadata(path, metadata):
    """Commit aggregate planning metadata without emitting site assignments."""
    payload = (json.dumps(metadata, sort_keys=True, allow_nan=False) + "\n").encode()
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--metadata", action="store_true")
    modes.add_argument("--qualify", type=Path, metavar="SEALED_METADATA_RECEIPT")
    modes.add_argument("--seal-and-qualify", type=Path, metavar="NEW_METADATA_RECEIPT")
    packet_args = parser.add_mutually_exclusive_group()
    packet_args.add_argument("--preserve-metadata-packets", type=Path, metavar="PRIVATE_DIRECTORY")
    packet_args.add_argument("--replay-metadata-packets", type=Path, metavar="PRIVATE_DIRECTORY")
    args = parser.parse_args()
    cfg, lock, scout, scout_lock = load_design()
    phase = "metadata"
    try:
        packet_directory(args.preserve_metadata_packets)
        packet_directory(args.replay_metadata_packets)
        roster, metadata = plan(cfg, lock, scout, scout_lock, args.preserve_metadata_packets,
                                args.replay_metadata_packets)
        result = metadata
        if args.seal_and_qualify:
            sealed_hash = seal_metadata(args.seal_and_qualify, metadata)
            if metadata["decision"] == "metadata_capacity_pass":
                phase = "western_2025_source_capacity"
                result = qualify(cfg, roster, metadata, metadata, sealed_hash)
        elif args.qualify:
            phase = "western_2025_source_capacity"
            saved = args.qualify.read_bytes()
            result = qualify(cfg, roster, metadata, json.loads(saved), digest(saved))
    except (OSError, ValueError, KeyError) as error:
        result = {"protocol": cfg["protocol"], "phase": phase, "decision": "source_stop",
                  "reason": f"{type(error).__name__}: {error}", "independent_role_opened": False,
                  "model_inputs_or_scores_produced": False}
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
