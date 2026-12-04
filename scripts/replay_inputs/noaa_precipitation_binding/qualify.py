"""Read and qualify only the bounded NOAA source-design pilot."""

import argparse
import calendar
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from itertools import combinations
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re
from urllib import parse, request


HOME = Path(__file__).resolve().parent
STATION_CODE = re.compile(r"USW[0-9]{8}")


@dataclass(frozen=True)
class Facility:
    station: str
    lat: float
    lon: float
    state: str


def digest(payload):
    return sha256(payload).hexdigest()


def load_prospect():
    paths = ("prospect.json", "PROSPECTIVE.md")
    expected = {}
    for line in (HOME / "PROSPECT.sha256").read_text().splitlines():
        check, name = line.split()
        expected[name] = check
    if set(expected) != set(paths) or any(digest((HOME / name).read_bytes()) != expected[name] for name in paths):
        raise ValueError("source design and narrative differ from the prospective lock")
    conf = json.loads((HOME / "prospect.json").read_text())
    pilot = conf["pilot_station_ids"]
    if (len(pilot) != 20 or len(set(pilot)) != len(pilot)
            or not all(STATION_CODE.fullmatch(x) for x in pilot)
            or conf["future_role_plan"]["independent_role_opened"]
            or conf["pilot_year"] != 2025):
        raise ValueError("the executable admits only the original reserved pilot")
    return conf, expected


def fetch(url, cap, timeout):
    query = request.Request(url, headers={"User-Agent": "KAM source-only research qualification",
                                          "Connection": "close"})
    with request.urlopen(query, timeout=timeout) as response:
        final = parse.urlsplit(response.geturl())
        if final.scheme != "https" or final.hostname != "www.ncei.noaa.gov":
            raise ValueError("the publisher redirected outside its official NOAA host")
        length = response.headers.get("Content-Length")
        if length and int(length) > cap:
            raise ValueError("declared source content length exceeds the frozen cap")
        payload = bytearray()
        while len(payload) <= cap:
            chunk = response.read1(min(65536, cap + 1 - len(payload)))
            if not chunk:
                break
            payload.extend(chunk)
    if not payload or len(payload) > cap:
        raise ValueError("empty or oversized source payload")
    return bytes(payload)


def registry(payload, pilot):
    result = {}
    for line in payload.decode("latin-1").splitlines():
        station = line[:11]
        if station not in pilot:
            continue
        row = Facility(station, float(line[12:20]), float(line[21:30]), line[38:40])
        if station in result or not (-90 <= row.lat <= 90 and -180 <= row.lon <= 180) or not row.state.isalpha():
            raise ValueError("duplicate or invalid pilot facility metadata")
        result[station] = row
    if result.keys() != set(pilot):
        raise ValueError("publisher registry does not bind all pilot station IDs")
    return result


def observations(payload, station, conf):
    result = {}
    visited = set()
    year = conf["pilot_year"]
    for line in payload.decode("ascii").splitlines():
        if line[:11] != station:
            raise ValueError("an unexpected station occurs in a single-station NOAA history")
        if line[11:15] != str(year) or line[17:21] != "PRCP":
            continue
        if len(line) != 269:
            raise ValueError("a NOAA precipitation row changed fixed-width layout")
        month = int(line[15:17])
        for day in range(1, calendar.monthrange(year, month)[1] + 1):
            offset = 21 + 8 * (day - 1)
            amount = int(line[offset:offset+5])
            measurement, quality, source = line[offset+5:offset+8]
            key = date(year, month, day)
            if key in visited:
                raise ValueError("the same station-day occurs more than once in its NOAA precipitation history")
            visited.add(key)
            if amount < 0 or measurement != " " or quality != " " or source not in conf["source_codes"]:
                continue
            result[key] = (amount, source)
    return result


def distance_km(a, b):
    dlat, dlon = radians(a.lat - b.lat), radians(a.lon - b.lon)
    term = sin(dlat / 2)**2 + cos(radians(a.lat)) * cos(radians(b.lat)) * sin(dlon / 2)**2
    return 2 * 6371.009 * asin(sqrt(min(1, term)))


def facility_families(facilities, radius):
    groups = {station: station for station in facilities}

    def representative(station):
        while groups[station] != station:
            station = groups[station]
        return station

    for a, b in combinations(sorted(facilities), 2):
        if distance_km(facilities[a], facilities[b]) <= radius:
            left, right = sorted((representative(a), representative(b)))
            groups[right] = left
    return {station: representative(station) for station in groups}


def geo_role(row, conf):
    if row.state in {"AK", "HI", "PR", "GU", "PI", "VI"}:
        return "outside_mainland"
    role = conf["future_role_plan"]
    if row.lon <= role["development_maximum_longitude"]:
        return "development_band"
    if role["independent_minimum_longitude"] <= row.lon <= role["independent_maximum_longitude"]:
        return "independent_band_geography_only"
    return "geography_buffer_or_other"


def label(value, conf):
    if value == conf["zero_raw_tenths_mm"]:
        return False
    if value >= conf["wet_raw_tenths_mm_at_least"]:
        return True
    return None


def same_source_days(a, b, conf):
    source_days = defaultdict(list)
    for day in sorted(a.keys() & b.keys()):
        value_a, source_a = a[day]
        value_b, source_b = b[day]
        if source_a != source_b:
            continue
        left, right = label(value_a, conf), label(value_b, conf)
        if left is not None and right is not None:
            source_days[source_a].append((day, (left, right)))
    return source_days


def grid_choices(source_days, spacing, checkerboards_only=False):
    for days in source_days.values():
        for (first_day, first), (second_day, second) in combinations(days, 2):
            if (second_day - first_day).days < spacing:
                continue
            cells = (first, second)
            if not checkerboards_only or is_checkerboard(cells):
                yield first_day, second_day, cells


def is_checkerboard(cells):
    (a, b), (c, d) = cells
    return a != b and a != c and a == d


def isolated_axis_oracle(cells):
    first, second = cells
    by_date = sum(max(sum(row), 2 - sum(row)) for row in (first, second))
    by_station = sum(max(sum(col), 2 - sum(col)) for col in zip(first, second, strict=True))
    return by_station, by_date


def tie_key(conf, domain, *items):
    return bytes.fromhex(digest("|".join(map(str, (conf["salt"], domain, *items))).encode()))


def allocate(families, conf):
    names = sorted(set(families.values()), key=lambda f: tie_key(conf, "blind-family-allocation", f))
    lane = {family: ("diagnostic" if index % 2 == 0 else "filler") for index, family in enumerate(names)}
    return {station: lane[family] for station, family in families.items()}


def greedy_lane(lane, ordered, families, conf, used_days, *, on_selected=None):
    used_families = set()
    spacing = conf["min_days_between_dates"]
    for a, b, candidates in ordered:
        if families[a] in used_families or families[b] in used_families:
            continue
        options = (item for item in grid_choices(candidates, spacing, checkerboards_only=(lane == "diagnostic"))
                   if item[0] not in used_days and item[1] not in used_days)
        chosen = min(options, key=lambda item: tie_key(conf, "natural-date-grid", a, b, item[0], item[1]), default=None)
        if chosen is not None:
            first, second, _ = chosen
            used_families.update((families[a], families[b]))
            used_days.update((first, second))
            if on_selected is not None:
                on_selected((a, b), chosen)
            yield chosen


def census(rows, facilities, conf):
    families = facility_families(facilities, conf["facility_family_radius_km"])
    lanes = allocate(families, conf)
    spacing = conf["min_days_between_dates"]
    result = {lane: Counter() for lane in ("diagnostic", "filler")}
    family_counts = Counter(lanes[f] for f in set(families.values()))
    all_eligible = grid_count = 0
    used_days = set()
    prioritized = {lane: [] for lane in result}

    ordered = sorted(combinations(sorted(rows), 2), key=lambda pair: tie_key(conf, "station-pair", *pair))
    for a, b in ordered:
        if families[a] == families[b]:
            continue
        candidates = same_source_days(rows[a], rows[b], conf)
        count = sum(1 for _ in grid_choices(candidates, spacing, checkerboards_only=True))
        all_eligible += (count > 0)
        grid_count += count
        lane = lanes[a]
        if lane == lanes[b]:
            prioritized[lane].append((a, b, candidates))

    # Fix the filler geometry before any diagnostic selector can consume a
    # date. Neither filler eligibility nor its selection reads the label
    # pattern, conditional on having four defined native endpoint classes.
    for lane in ("filler", "diagnostic"):
        for _, _, cells in greedy_lane(lane, prioritized[lane], families, conf, used_days):
            result[lane]["complete_contexts"] += 1
            result[lane]["checkerboard_contexts"] += is_checkerboard(cells)
            result[lane]["noncheckerboard_contexts"] += not is_checkerboard(cells)
            if lane == "diagnostic":
                station, day = isolated_axis_oracle(cells)
                if (station, day) != (2, 2):
                    raise AssertionError("an admitted checkerboard leaked to an isolated-factor oracle")
                result[lane]["station_only_oracle_correct"] += station
                result[lane]["date_only_oracle_correct"] += day

    return {
        "pilot_family_count": len(set(families.values())),
        "family_counts_before_observation_by_lane": dict(family_counts),
        "territory_station_metadata_only": dict(Counter(geo_role(row, conf) for row in facilities.values())),
        "valid_record_count": sum(map(len, rows.values())),
        "stations_with_admissible_daily_rows": sum(bool(row) for row in rows.values()),
        "potential_distinct_family_station_pair_count": all_eligible,
        "potential_checkerboard_date_grids_reusing_source_components": grid_count,
        "independent_greedy_pilot_by_lane": {name: dict(values) for name, values in result.items()},
        "selected_family_count_across_lanes": 2 * sum(values["complete_contexts"] for values in result.values()),
        "selected_distinct_calendar_dates_across_lanes": len(used_days),
        "pilot_scored_presentations": 4 * result["diagnostic"]["complete_contexts"],
    }


def run(conf, lock, expected_receipt):
    host = conf["archive"]
    timeout = conf["connection_timeout_seconds"]
    docs = {name: fetch(host + name, conf["source_document_bytes_maximum"], timeout)
            for name in ("readme.txt", "ghcnd-version.txt")}
    registry_payload = fetch(host + "ghcnd-stations.txt", conf["registry_bytes_maximum"], timeout)
    facilities = registry(registry_payload, conf["pilot_station_ids"])

    # Lock the lane allocation before reading precipitation values.
    families = facility_families(facilities, conf["facility_family_radius_km"])
    closed_allocation = allocate(families, conf)

    def one(station):
        payload = fetch(host + "all/" + station + ".dly", conf["station_bytes_maximum"], timeout)
        return station, digest(payload), observations(payload, station, conf)

    with ThreadPoolExecutor(max_workers=conf["fetch_workers"]) as pool:
        source = list(pool.map(one, conf["pilot_station_ids"]))
    commitment = digest("".join(pin for _, pin, _ in source).encode())
    if expected_receipt and commitment != expected_receipt:
        raise ValueError("the new NOAA release differs from the requested immutable pilot source receipt")
    if closed_allocation != allocate(families, conf):
        raise AssertionError("the frozen facility lane allocation changed")

    return {"protocol": conf["protocol"], "pilot": conf["pilot_id"], "pilot_year_only": conf["pilot_year"],
            "independent_role_opened": False, "scoring_or_model_access_performed": False,
            "immutable_prospect_sha256": lock, "registry_sha256": digest(registry_payload),
            "source_format_sha256": digest(docs["readme.txt"]),
            "release_file_sha256": digest(docs["ghcnd-version.txt"]),
            "station_payload_sha256_in_prospect_order": [pin for _, pin, _ in source],
            "aggregate_station_receipt_sha256": commitment,
            "counts": census({station: rows for station, _, rows in source}, facilities, conf)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", required=True)
    parser.add_argument("--expected-station-receipt", help="Reject any change in committed NOAA station bytes")
    args = parser.parse_args()
    print(json.dumps(run(*load_prospect(), args.expected_station_receipt), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
