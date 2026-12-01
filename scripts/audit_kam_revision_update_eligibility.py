#!/usr/bin/env python3
"""Count archived addresses eligible for an answer-changing update pair."""

import argparse
from bisect import bisect_right
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from prepare_kam_eurostat_vintages import INDICATORS, records


def screen(source, indicator, years, selected_countries=None):
    _, countries, dimensions, fixed = INDICATORS[indicator]
    updated, archive = records(source, selected_countries or countries, dimensions, fixed)
    histories = defaultdict(list)
    for country, month, publication, raw in archive:
        histories[country, month].append((publication, Decimal(raw)))
    snapshot = date.fromisoformat(updated[:10])
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE archive (country TEXT, month INT, publication INT, value TEXT,"
               "PRIMARY KEY (country,month,publication))")
    db.executemany("INSERT INTO archive VALUES (?,?,?,?)", archive)
    results = {}
    try:
        for year in years:
            totals = Counter({k: 0 for k in ("addresses", "completed_cutoffs", "both_present",
                                            "distinct_ends", "eligible_updates")})
            by_country, by_month = Counter(), Counter()
            for (country, month), raw in sorted(histories.items()):
                y, m = divmod(month, 12)
                if y != year:
                    continue
                m += 1
                totals["addresses"] += 1
                end = date(year, m, monthrange(year, m)[1])
                cuts = [end + timedelta(days=k) for k in (90, 365)]
                if cuts[1] > snapshot:
                    continue
                totals["completed_cutoffs"] += 1
                trace = sorted(raw)
                stamps = [r[0] for r in trace]
                bounds = [bisect_right(stamps, t.toordinal()) for t in cuts]
                expected = [trace[i-1] if i else None for i in bounds]
                for cutoff, wanted in zip(cuts, expected, strict=True):
                    row = db.execute(
                        "SELECT publication,value FROM archive WHERE country=? AND month=? AND publication<=? "
                        "ORDER BY publication DESC LIMIT 1", (country, month, cutoff.toordinal())).fetchone()
                    observed = (row[0], Decimal(row[1])) if row else None
                    assert observed == wanted
                if None in expected:
                    continue
                totals["both_present"] += 1
                if expected[0][1] == expected[1][1]:
                    continue
                totals["distinct_ends"] += 1
                by_country[country] += 1
                by_month[f"{year}-{m:02}"] += 1
                totals["eligible_updates"] += sum(trace[i][1] != trace[i-1][1] for i in range(*bounds))
            results[str(year)] = {"counts": dict(totals), "by_country": dict(by_country), "by_month": dict(by_month)}
    finally:
        db.close()
    return {"indicator": indicator, "source_sha256": sha256(source.read_bytes()).hexdigest(),
            "snapshot_timestamp": updated, "source_cells": len(archive),
            "cutoffs_days_after_month_end": [90, 365], "years": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--indicator", choices=INDICATORS, default="unemployment")
    p.add_argument("--years", nargs="+", type=int, default=[2020, 2025])
    p.add_argument("--geos", nargs="+", help="Country filter used to request the archived response.")
    args = p.parse_args()
    args.output.write_text(json.dumps(screen(args.source, args.indicator, args.years, args.geos), sort_keys=True, indent=2) + "\n")
