#!/usr/bin/env python3
"""Verify paired payload source, publisher clocks, geometry, and retention without exporting rows."""
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
import json

from acquire import ROOT, digest, write_json
from capacity import compare, fixture
from source_format import as_date, csv_tables, read_table, xlsx_tables

EXPECTED_TITLES = {
    "ECY2": "Gross Value Added - Monthly (Index 1dp) :CVM SA",
    "ECY4": "Production Industries - Total (Index 1dp) :CVM SA",
    "ECY9": "Construction (Index 1dp) :CVM SA",
    "ECYC": "Service Industries - Total (Index 1dp) :CVM SA",
}


def month_range(first, last):
    result = []
    current = date.fromisoformat(first + "-01")
    final = date.fromisoformat(last + "-01")
    while current <= final:
        result.append(current.isoformat()[:7])
        current = date(current.year + (current.month == 12), (current.month % 12) + 1, 1)
    return result


def read_pin(name):
    return json.loads((ROOT / name).read_bytes())


def check_response(path, expected):
    data = path.read_bytes()
    if (len(data), digest(data)) != (expected["bytes"], expected["sha256"]):
        raise ValueError("source transport receipt differs from local bytes")


def file_date(headers, birth):
    if "release date" not in headers:
        return False
    dates = {as_date(value) for value in headers["release date"].values()}
    if dates != {birth}:
        raise ValueError("embedded file birth did not match publisher date")
    return True


def inspect_edition(edition, source, codes):
    version = edition["closed_version"]
    prefix = "v" + str(version)
    folder = ROOT / "native-private"
    csv_path, xlsx_path = (folder / (prefix + "." + file_type) for file_type in ("csv", "xlsx"))
    check_response(csv_path, source[csv_path.name])
    check_response(xlsx_path, source[xlsx_path.name])
    from_csv = read_table(csv_tables(csv_path), codes)
    from_xlsx = read_table(xlsx_tables(xlsx_path), codes)
    birth = edition["publisher_time"][:10]
    csv_declared, csv_values = from_csv
    xlsx_declared, xlsx_values = from_xlsx
    independent_headers = [
        file_date(csv_declared, birth), file_date(xlsx_declared, birth),
    ]
    if not independent_headers[0]:
        raise ValueError("missing CSV birth")
    required = ("title", "preunit", "unit")
    if any(csv_declared.get(field) != xlsx_declared.get(field) for field in required):
        raise ValueError("CSV/XLSX semantic headers disagree")
    if csv_declared["title"] != EXPECTED_TITLES:
        raise ValueError("worksheet did not use frozen GVA seasonally adjusted index series headers")
    unit_typing = {field: csv_declared.get(field) for field in required}
    if csv_values != xlsx_values:
        raise ValueError("CSV/XLSX monthly observations disagree")
    for code in codes:
        present = [month for month, data in csv_values.items() if data[code] is not None]
        if not present or max(present) != edition["reference_through"]:
            raise ValueError("latest source observation month disagrees with publisher")
    return csv_values, unit_typing, {
        "closed_version": version,
        "csv_release_header_matches_birth": independent_headers[0],
        "xlsx_release_header_matches_birth": independent_headers[1],
        "full_month_cells_both_formats": len(csv_values) * len(codes),
        "full_month_nonmissing_cells_both_formats": sum(v is not None for row in csv_values.values() for v in row.values()),
    }


def bitemporal_comparison(design, meta, native):
    if meta["protocol"] != design["protocol"] or native["protocol"] != design["protocol"]:
        raise ValueError("mixed protocol sources")
    lock_sha = digest((ROOT / "pre-native-lock.json").read_bytes())
    if native["pre_native_lock_sha256"] != lock_sha:
        raise ValueError("native source acquired outside frozen panel")
    for name, sha in read_pin("pre-native-lock.json")["inputs"].items():
        if digest((ROOT / name).read_bytes()) != sha:
            raise ValueError("preregistered bytes differ")
    if native["total_bytes"] > design["transfer_hard_cap_bytes"]:
        raise ValueError("hard acquisition cap violated")
    sources = {obj["name"]: obj for obj in native["objects"]}
    seen = set()
    panel = {}
    edition_audits = []
    codes = set(design["series"])
    for block in design["blocks"]:
        name = block["name"]
        editions = [rec for rec in meta["editions"] if rec["block"] == name]
        corresponding = [
            (r["publisher_time"][:10], r["reference_through"], r["superseded_publisher_date"], r["closed_version"])
            for r in editions
        ]
        if [tuple(x) for x in block["editions"]] != corresponding:
            raise ValueError("archive chronology drift from specifications")
        releases = [datetime.fromisoformat(r["release_utc"]) for r in editions]
        if releases != sorted(set(releases)):
            raise ValueError("vintage timestamps must be strictly increasing")
        knowledge = [releases[0] - timedelta(seconds=1), *releases]
        months = month_range(block["first_reference_month"], editions[-1]["reference_through"])
        if seen.intersection(months):
            raise ValueError("evaluation reference windows overlap")
        seen.update(months)
        windows = []
        comparable_unit = None
        for r, release in zip(editions, releases, strict=True):
            observations, unit, check = inspect_edition(r, sources, codes)
            if comparable_unit is None:
                comparable_unit = unit
            if comparable_unit != unit:
                raise ValueError("typed series changed within block")
            all_months = {}
            for month in months:
                all_months[month] = observations.get(month, {code: None for code in codes})
                for value in all_months[month].values():
                    if (value is not None) != (month <= r["reference_through"]):
                        raise ValueError("selected block has hole/retraction/future observation")
                    if value is not None and value != value.quantize(Decimal("0.1")):
                        raise ValueError("source published unexpected precision")
            windows.append(all_months)
            edition_audits.append({"block": name, **check})
        by_series = {}
        for code in sorted(codes):
            rows = []
            counts = Counter({"baseline": 0, "introduced": 0, "revised": 0, "stable": 0})
            for i, (release, window) in enumerate(zip(releases, windows, strict=True)):
                for month in months:
                    value = window[month][code]
                    if value is None:
                        continue
                    previous = windows[i - 1][month][code] if i else None
                    if i == 0:
                        counts["baseline"] += 1
                    elif previous is None:
                        counts["introduced"] += 1
                    elif value == previous:
                        counts["stable"] += 1
                    else:
                        counts["revised"] += 1
                    rows.append((month, release, value))
            rows.sort()
            if len(rows) != sum(counts.values()):
                raise ValueError("transition counts no longer match native row count")
            retention, _, _ = compare(rows, months, knowledge)
            by_series[code] = {"native_transitions": dict(counts), **retention}
        panel[name] = by_series
    return panel, edition_audits


def pool(blocks):
    out = Counter()
    for by_series in blocks:
        for series in by_series.values():
            for key, value in series.items():
                if isinstance(value, int):
                    if key != "whole_month_number_of_minimum_subsets":
                        out[key] += value
                elif isinstance(value, dict):
                    for subkey, subtotal in value.items():
                        out[key + "." + subkey] += subtotal
    return dict(out)


def verify():
    design, meta, native = (read_pin(name) for name in ("design.json", "metadata-receipt.json", "native-receipt.json"))
    panel, aud = bitemporal_comparison(design, meta, native)
    report = {
        "protocol": design["protocol"],
        "source_qualification": "passed",
        "attribution": design["source_credit"],
        "source_manifest_sha256": digest((ROOT / "native-receipt.json").read_bytes()),
        "pre_native_lock_sha256": digest((ROOT / "pre-native-lock.json").read_bytes()),
        "format_reader_sha256": digest((ROOT / "source_format.py").read_bytes()),
        "verification_code_sha256": digest(Path(__file__).read_bytes()),
        "bytes": {"native": native["native_bytes"], "metadata": native["metadata_bytes"], "total": native["total_bytes"]},
        "exact_cross_format_source": aud,
        "generated_minimum_fixture": fixture(),
        "by_block_and_series": panel,
        "pooled_within_block": {block: pool([individual]) for block, individual in panel.items()},
        "pooled_descriptive_counts": pool(panel.values()),
    }
    write_json(ROOT / "aggregate.json", report)
    print(json.dumps(report["pooled_descriptive_counts"], indent=2, sort_keys=True))


if __name__ == "__main__":
    verify()
