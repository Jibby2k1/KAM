"""Replicate exact shortlist capacity on a pinned Eurostat day-level archive."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from gzip import decompress
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from experiment import Optimizers, encoded, evaluate
from prepare_kam_eurostat_vintages import INDICATORS, records as earlier_parser
from run_starts import shortlist as exact_payload_rows


ROOT = Path(__file__).resolve().parent
SOURCE = "53134c8c29ffd241f90019d5411a2d217f1a0e422e0914026274ec169d022985"
WIDTH = 40
CAPS = (4, 8, 16, 32, WIDTH)


def digest(raw):
    return sha256(raw).hexdigest()


def independent_cells(raw):
    layout = json.loads(raw, parse_float=Decimal)
    dimensions = layout["id"]
    sizes = layout["size"]
    product = prod(sizes)
    ordered = {axis: {i: label for label, i in layout["dimension"][axis]["category"]["index"].items()}
               for axis in ("geo", "time", "revdate")}
    strides = {axis: prod(sizes[i + 1:]) for i, axis in enumerate(dimensions)}
    lengths = dict(zip(dimensions, sizes, strict=True))
    month_map = {label: int(label[:4]) * 12 + int(label[5:]) - 1 for label in ordered["time"].values()}
    day_map = {label: date.fromisoformat(label).toordinal() for label in ordered["revdate"].values()}
    values = []
    for offset, payload in layout["value"].items():
        offset = int(offset)
        assert 0 <= offset < product
        coords = {axis: labels[(offset // strides[axis]) % lengths[axis]] for axis, labels in ordered.items()}
        value = Decimal(payload).normalize()
        assert value.is_finite()
        values.append((coords["geo"], month_map[coords["time"]], day_map[coords["revdate"]], format(value, "f")))
    assert len(values) == len({entry[:3] for entry in values}) == 19302
    return values


def audit_source(path):
    compressed = path.read_bytes()
    assert digest(compressed) == SOURCE
    raw = decompress(compressed)
    _, countries, dimensions, fixed = INDICATORS["unemployment"]
    new = independent_cells(raw)
    with TemporaryDirectory() as stage:
        source = Path(stage) / "source.json"
        source.write_bytes(raw)
        timestamp, previous = earlier_parser(source, countries, dimensions, fixed)
    normalized = {(cc, month, day, format(Decimal(value).normalize(), "f"))
                  for cc, month, day, value in previous}
    assert normalized == set(new)
    return timestamp, countries, new


def choose_histories(countries, values):
    candidates = defaultdict(list)
    for country, month, published, value in values:
        if 2020 <= month // 12 <= 2022:
            candidates[country, month].append((published, value))
    admissible = {country: [] for country in countries}
    for (country, month), history in candidates.items():
        if len(history) >= WIDTH:
            key = digest(f"eurostat-payload-v1:{country}:{month}".encode())
            admissible[country].append((key, tuple(sorted(history)[:WIDTH])))
    return ({country: len(rows) for country, rows in admissible.items()},
            {country: [rows for _, rows in sorted(histories)[:32]] for country, histories in admissible.items()})


def verify_sql(db, original, indices, weights):
    db.execute("DELETE FROM visible")
    db.executemany("INSERT INTO visible VALUES(?,?)", (original[i] for i in indices))
    lookup = "SELECT published, value FROM visible WHERE published <= ? ORDER BY published DESC LIMIT 1"
    assert db.execute(lookup, (original[0][0] - 1,)).fetchone() is None
    s = v = 0
    for expected, weight in zip(original, weights, strict=True):
        chosen = db.execute(lookup, (expected[0],)).fetchone()
        if chosen:
            s += weight * (chosen == expected)
            v += weight * (chosen[1] == expected[1])
    return s, v


def score_country(optimizer, db, histories):
    tables = {kind: {cap: Counter() for cap in CAPS} for kind in ("recorded", "elapsed_days")}
    run_counts = Counter()
    for history in histories:
        publications, values = zip(*history, strict=True)
        full = exact_payload_rows(history)
        exact_indices = tuple(i for i, row in enumerate(history) if row in full)
        run_counts[len(exact_indices)] += 1
        for kind, weights in (("recorded", (1,) * WIDTH),
                              ("elapsed_days", tuple(b - a for a, b in zip(publications, publications[1:])) + (1,))):
            total = sum(weights)
            assert verify_sql(db, history, exact_indices, weights) == (sum(weights[i] for i in exact_indices), total)
            for cap, accum in tables[kind].items():
                packed = encoded(values, weights, cap)
                exact, retained = optimizer.run(0, packed)
                assert optimizer.run(1, packed) == (exact, retained)
                assert (exact == total) == (len(exact_indices) <= cap)
                if exact == total:
                    assert retained == exact_indices
                controls = {
                    "value_optimal": retained,
                    "support_optimal": tuple(sorted(sorted(range(WIDTH), key=lambda i: (-weights[i], i))[:cap])),
                    "even": tuple(i * (WIDTH - 1) // (cap - 1) for i in range(cap)),
                    "recent": tuple(range(WIDTH - cap, WIDTH)),
                }
                accum["queries"] += total
                for name, indices in controls.items():
                    support, value = verify_sql(db, history, indices, weights)
                    assert (support, value) == evaluate(values, weights, indices)
                    if name == "value_optimal":
                        assert value == exact
                    if name == "support_optimal":
                        assert support == sum(sorted(weights, reverse=True)[:cap])
                    accum[name + "_numeric"] += value
                    accum[name + "_support"] += support
                    accum[name + "_rows"] += len(indices)
    return {"counts_by_exact_run_starts": run_counts, "tables": tables}


def run(source, library):
    timestamp, countries, values = audit_source(source)
    admitted, histories = choose_histories(countries, values)
    selected = {country: len(rows) for country, rows in histories.items()}
    total = sum(selected.values())
    passed = min(selected.values()) >= 16 and total >= 120
    report = {"source_sha256": SOURCE, "release_timestamp": timestamp, "cells_independently_equal": len(values),
              "protocol_sha256": digest((ROOT / "PROTOCOL.md").read_bytes()), "code_sha256": digest(Path(__file__).read_bytes()),
              "selected_histories": selected, "selected_total": total, "finite_rosters_before_cap": admitted,
              "source_admitted": passed}
    if not passed:
        return report
    optimizer = Optimizers(library)
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE visible(published INTEGER PRIMARY KEY, value TEXT NOT NULL)")
        report["by_country"] = {country: score_country(optimizer, db, rows) for country, rows in histories.items()}
    caps = [row["tables"]["recorded"][8] for row in report["by_country"].values()]
    report["eight_row_gate"] = all(10 * row["value_optimal_numeric"] >= 9 * row["queries"] and
                                    5 * row["value_optimal_support"] <= row["queries"] for row in caps)
    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.source, args.library)
    with args.output.open("x") as output:
        json.dump(report, output, sort_keys=True, indent=2, allow_nan=False)
        output.write("\n")
