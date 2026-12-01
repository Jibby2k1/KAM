#!/usr/bin/env python3
"""Build archived revision pairs with a common request and simulated arrival."""

import argparse
from bisect import bisect_right
from calendar import monthrange
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from prepare_kam_eurostat_vintages import INDICATORS, records

YEAR = 2025
VERSION = "kam-ld12-natural-update-feasibility-v1"


def digest(data):
    return sha256(data).hexdigest()


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def inspect(path, indicator, filter_countries):
    _, defaults, dimensions, fixed = INDICATORS[indicator]
    updated, archive = records(path, filter_countries or defaults, dimensions, fixed)
    snapshot = date.fromisoformat(updated[:10])
    histories = defaultdict(list)
    for country, month, released, value in sorted(archive):
        histories[country, month].append((released, str(Decimal(value))))
    return updated, snapshot, histories


def prepare(sources, *, years=(YEAR,), countries=None, publication_window=None):
    pairs, labels, pins = [], [], []
    for path, indicator, geos in sources:
        updated, snapshot, histories = inspect(path, indicator, geos)
        if countries is not None:
            histories = {k: v for k, v in histories.items() if k[0] in countries}
        if publication_window is not None:
            first_day, last_day = publication_window
            snapshot = min(snapshot, last_day)
            histories = {k: [(day, value) for day, value in v
                             if first_day.toordinal() <= day <= snapshot.toordinal()]
                         for k, v in histories.items()}
        pins.append({"indicator": indicator, "countries": geos or INDICATORS[indicator][1],
                     "as_of": updated, "source_sha256": digest(path.read_bytes())})
        for (country, month), history in sorted(histories.items()):
            year, month0 = divmod(month, 12)
            if year not in years:
                continue
            month_end = date(year, month0 + 1, monthrange(year, month0 + 1)[1])
            first, second = (month_end + timedelta(days=lag) for lag in (90, 365))
            if second > snapshot:
                continue
            timestamps = [pub for pub, _ in history]
            a, b = (bisect_right(timestamps, cutoff.toordinal()) for cutoff in (first, second))
            if a == 0 or Decimal(history[a-1][1]) == Decimal(history[b-1][1]):
                continue
            changes = [i for i in range(a, b) if Decimal(history[i-1][1]) != Decimal(history[i][1])]
            identifier = f"{indicator}-{country}-{year}-{month0+1:02}"
            chosen = min(changes, key=lambda i: digest(f"{VERSION}:{identifier}:{history[i][0]}".encode()))
            released, payload = history[chosen]
            observation = date(year, month0 + 1, 1).isoformat()[:7]
            cutoff = date.fromordinal(released).isoformat()
            indicator_name = "seasonally adjusted unemployment rate" if indicator == "unemployment" else "industrial production index"
            question = (f"What was the latest published {indicator_name} for {country} in {observation} "
                        f"available to the archive reader by {cutoff}? Give the number.")
            neighbor = [(c, t, v, q) for (c, t), h in histories.items() if c != country and t == month
                        for v, q in h if released-60 <= v <= released]
            if not neighbor:
                continue
            sham_country, sham_month, sham_released, sham_payload = min(
                neighbor, key=lambda r: (released-r[2], digest(packed(r))))
            prefix = [(country, month, published, published, value) for published, value in history[:chosen]]
            # All three views have the same records and request. Only one arrival field is moved.
            update = (country, month, released, released, payload)
            irrelevant = (sham_country, sham_month, sham_released, sham_released, sham_payload)
            events = prefix + [update, irrelevant]
            target_delay = (len(prefix), released + 1)
            sham_delay = (len(prefix) + 1, released + 1)
            variants = {"before": [target_delay], "after": [], "sham": [target_delay, sham_delay]}
            expected = {"before": history[chosen-1][1], "after": payload, "sham": history[chosen-1][1]}
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute("CREATE TABLE release(country TEXT, observed INT, published INT, arrival INT, value TEXT)")
                for view, modifications in variants.items():
                    patched = events.copy()
                    for index, arrival in modifications:
                        c, t, p, _, q = patched[index]
                        patched[index] = (c, t, p, arrival, q)
                    eligible = [(p, q) for c, t, p, arrival, q in patched
                                if c == country and t == month and p <= released and arrival <= released]
                    assert max(eligible)[1] == expected[view]
                    db.execute("DELETE FROM release")
                    db.executemany("INSERT INTO release VALUES (?,?,?,?,?)", patched)
                    before = db.execute("SELECT value FROM release WHERE country=? AND observed=? "
                                        "AND published<=? AND arrival<=? ORDER BY published DESC LIMIT 1",
                                        (country, month, released, released)).fetchone()
                    assert before == (expected[view],)
            assert Decimal(expected["before"]) != Decimal(expected["after"])
            pairs.append({"id": identifier, "indicator": indicator, "country": country, "observation": observation,
                          "publication_and_knowledge_cutoff": released, "request": question, "request_sha256": digest(question.encode()),
                          "memory_events": events, "arrival_edits": variants})
            labels.append({"id": identifier, "answers": expected})
    assert len(pairs) == len({r["id"] for r in pairs})
    return pairs, labels, pins


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unemployment", type=Path)
    parser.add_argument("industry", type=Path)
    parser.add_argument("extra_industry", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    rows, answers, sources = prepare((
        (args.unemployment, "unemployment", None),
        (args.industry, "industry", None),
        (args.extra_industry, "industry", ("BG", "EE", "EL", "HR", "LT", "LU", "LV", "MT", "NO")),
    ))
    args.work.mkdir(parents=True, exist_ok=True)
    inputs, gold = packed(rows), packed(answers)
    (args.work / "requests.json").write_bytes(inputs)
    (args.work / "oracle.json").write_bytes(gold)
    manifest = {"protocol": VERSION, "source_sha256": digest(Path(__file__).read_bytes()), "sources": sources,
                "split": "feasibility_only", "pairs": len(rows), "inputs_sha256": digest(inputs),
                "oracle_sha256": digest(gold), "indicator_counts": dict(Counter(row["indicator"] for row in rows)),
                "calendar_blocks": len({row["observation"] for row in rows}),
                "country_blocks": len({row["country"] for row in rows}), "python_and_sql": "all_views_match",
                "same_request_all_views": True, "changed_answer_all_pairs": True}
    args.manifest.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
