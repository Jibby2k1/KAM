"""Check support and numeric capacity on a finite archive and time exact optimizers."""
from argparse import ArgumentParser
from collections import Counter
from ctypes import CDLL, POINTER, byref, c_int, c_int64
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import platform
from random import Random
import re
from statistics import median
from time import get_clock_info, perf_counter_ns
from xml.dom import minidom
from zipfile import ZipFile

from prepare_kam_vintage_revisions import read_series


HERE = Path(__file__).resolve().parent
CAPS = (4, 8, 16, 32, 64)
WIDTH = 64
TEST_WIDTHS = (128, 512, 2048)
VALUES = (8, 64)
CASES_PER_SHAPE = 12
TIMING_ROUNDS = 7


def hash_bytes(raw):
    return sha256(raw).hexdigest()


def encoded(labels, weights, cap):
    ids = {value: i for i, value in enumerate(dict.fromkeys(labels))}
    length = len(labels)
    assert length == len(weights) and 0 <= cap <= length
    packed_labels = (c_int * length)(*(ids[value] for value in labels))
    packed_weights = (c_int * length)(*weights)
    return packed_labels, packed_weights, length, cap


class Optimizers:
    def __init__(self, path):
        self.library = CDLL(str(path.resolve()))
        self.solve = self.library.kam_frontier
        self.solve.argtypes = (c_int, POINTER(c_int), POINTER(c_int), c_int, c_int, POINTER(c_int64), POINTER(c_int))
        self.solve.restype = c_int

    def run(self, method, packed):
        cap = packed[-1]
        score = c_int64()
        selected = (c_int * max(1, cap))()
        count = self.solve(method, *packed, byref(score), selected)
        assert 0 <= count <= cap
        result = tuple(selected[:count])
        assert tuple(sorted(set(result))) == result
        return score.value, result


def evaluate(payloads, weights, retained):
    by_cutoff = set(retained)
    current = None
    exact_support = exact_payload = 0
    for position, (payload, weight) in enumerate(zip(payloads, weights, strict=True)):
        if position in by_cutoff:
            current = payload
            exact_support += weight
        if current == payload:
            exact_payload += weight
    return exact_support, exact_payload


def check_fixture(optimizer):
    checks = 0
    for length in range(1, 7):
        subsets = [list(combinations(range(length), budget)) for budget in range(length + 1)]
        for labels in product(range(3), repeat=length):
            weights = [tuple(1 for _ in labels), tuple((i + labels[i]) % 4 for i in range(length))]
            for reading in weights:
                outcomes = [[evaluate(labels, reading, retained) for retained in subset] for subset in subsets]
                best_support, best_value = 0, 0
                for cap, outcomes_at_cap in enumerate(outcomes):
                    best_support = max(best_support, *(support for support, _ in outcomes_at_cap))
                    best_value = max(best_value, *(value for _, value in outcomes_at_cap))
                    packed = encoded(labels, reading, cap)
                    exact = optimizer.run(0, packed)
                    streamed = optimizer.run(1, packed)
                    assert exact == streamed and exact[0] == best_value
                    assert evaluate(labels, reading, exact[1])[1] == best_value
                    assert sum(sorted(reading, reverse=True)[:cap]) == best_support
                    checks += 1
    assert evaluate((0, 1, 0), (1, 1, 1), (0, 1))[1] == 2
    assert evaluate((0, 1, 0), (1, 1, 1), (0, 1, 2))[1] == 3
    return {"verified_budget_cases": checks, "recurrent_first_occurrences_correct": 2,
            "recurrent_reference_correct": 3}


def cell_text(element, tag):
    children = element.getElementsByTagName(tag)
    if len(children) != 1 or children[0].firstChild is None:
        return None
    return children[0].firstChild.data


def read_workbook_independent(path, code):
    """Read scalar strings by their explicit XML cell address using DOM."""
    with ZipFile(path) as archive:
        with minidom.parseString(archive.read("xl/sharedStrings.xml")) as dom:
            strings = ["".join(t.firstChild.data for t in item.getElementsByTagName("t") if t.firstChild)
                       for item in dom.getElementsByTagName("si")]
        with minidom.parseString(archive.read("xl/worksheets/sheet1.xml")) as dom:
            rows = []
            for row in dom.getElementsByTagName("row"):
                cells = {}
                for cell in row.getElementsByTagName("c"):
                    key = re.fullmatch(r"([A-Z]+)[0-9]+", cell.getAttribute("r"))[1]
                    value = cell_text(cell, "v")
                    if value is not None:
                        cells[key] = strings[int(value)] if cell.getAttribute("t") == "s" else value
                if cells:
                    rows.append(cells)
    header, *body = rows
    assert header.pop("A") == "DATE"
    named = []
    for column, name in header.items():
        year, quarter = map(int, re.fullmatch(code + r"(\d{2})Q([1-4])", name, re.I).groups())
        named.append((column, (year + (1900 if year >= 65 else 2000)) * 4 + quarter - 1))
    assert [q for _, q in named] == sorted({q for _, q in named})
    result = {}
    for row in body:
        year, quarter = map(int, row["A"].split(":Q"))
        key = year * 4 + quarter - 1
        assert key not in result
        result[key] = {}
        for column, cutoff in named:
            try:
                value = Decimal(row.get(column, ""))
            except InvalidOperation:
                continue
            if value.is_finite():
                result[key][cutoff] = format(value.normalize(), "f")
    return result


def as_of(records, cutoff):
    usable = [(reported, value) for reported, value in records if reported <= cutoff]
    return max(usable, default=None, key=lambda record: record[0])


def score_archive(optimizer, sources):
    selected = {}
    pins = {}
    counts = Counter()
    parser_cells = 0
    for line in (HERE / "SOURCES.sha256").read_text().splitlines():
        digest, name = line.split()
        path = sources / name
        assert hash_bytes(path.read_bytes()) == digest
        code = path.stem.removeprefix("fed-")
        pins[code] = digest
        matrix = read_series(path, code)
        assert matrix == read_workbook_independent(path, code)
        parser_cells += sum(map(len, matrix.values()))
        admitted = [obs for obs, hist in matrix.items() if 1992 <= obs // 4 <= 2010 and len(hist) >= WIDTH]
        admitted.sort(key=lambda obs: hash_bytes(f"payload-frontier-v1:{code}:{obs}".encode()))
        counts[code] = len(admitted)
        selected[code] = [(obs, tuple(sorted(matrix[obs].items()))[:WIDTH]) for obs in admitted[:32]]

    assert len(pins) == 6
    selected_total = sum(map(len, selected.values()))
    base = {"series_source_sha256": pins, "independently_replayed_source_cells": parser_cells,
            "eligible_addresses_by_series": counts, "selected_addresses_by_series": {k: len(v) for k, v in selected.items()},
            "selected_addresses": selected_total}
    if min(map(len, selected.values())) < 16 or selected_total < 120:
        return dict(base, admitted=False)

    results = {}
    for code, histories in selected.items():
        by_weight = {reading: {cap: Counter() for cap in CAPS} for reading in ("recorded", "quarterly")}
        for _, history in histories:
            releases, payloads = zip(*history)
            all_cutoffs = {"recorded": releases, "quarterly": range(releases[0], releases[-1] + 1)}
            references = {reading: [as_of(history, t) for t in cutoffs] for reading, cutoffs in all_cutoffs.items()}
            weights = {"recorded": (1,) * WIDTH, "quarterly": tuple(b - a for a, b in zip(releases, releases[1:])) + (1,)}
            assert as_of(history, releases[0] - 1) is None
            for reading, cell_weights in weights.items():
                assert sum(cell_weights) == len(references[reading])
                supports = {release: i for i, release in enumerate(releases)}
                check = Counter(supports[record[0]] for record in references[reading])
                assert tuple(check[i] for i in range(WIDTH)) == cell_weights
                for cap, table in by_weight[reading].items():
                    packed = encoded(payloads, cell_weights, cap)
                    exact = optimizer.run(0, packed)
                    streamed = optimizer.run(1, packed)
                    assert exact == streamed
                    method_indices = {
                        "recent": tuple(range(WIDTH - cap, WIDTH)),
                        "even": tuple(i * (WIDTH - 1) // (cap - 1) for i in range(cap)),
                        "support_optimal": tuple(sorted(sorted(range(WIDTH), key=lambda i: (-cell_weights[i], i))[:cap])),
                        "payload_optimal": exact[1],
                    }
                    table["cutoffs"] += sum(cell_weights)
                    for method, indices in method_indices.items():
                        shortlist = tuple(history[i] for i in indices)
                        assert as_of(shortlist, releases[0] - 1) is None
                        answers = [as_of(shortlist, t) for t in all_cutoffs[reading]]
                        support = sum(actual == answer for actual, answer in zip(references[reading], answers, strict=True))
                        numeric = sum(answer is not None and actual[1] == answer[1]
                                      for actual, answer in zip(references[reading], answers, strict=True))
                        assert (support, numeric) == evaluate(payloads, cell_weights, indices)
                        if method == "payload_optimal":
                            assert numeric == exact[0]
                        table[method + "_rows"] += len(indices)
                        table[method + "_support"] += support
                        table[method + "_numeric"] += numeric
        results[code] = by_weight

    cells = [result["recorded"][8] for result in results.values()]
    gate = all(10 * row["payload_optimal_numeric"] >= 9 * row["cutoffs"] and
               5 * row["payload_optimal_support"] <= row["cutoffs"] for row in cells)
    return dict(base, admitted=True, per_series=results, eight_row_scope_passed=gate)


def benchmark(optimizer):
    rng = Random(77198428)
    data = {}
    for width, cardinality in product(TEST_WIDTHS, VALUES):
        cases = [(tuple(rng.randrange(cardinality) for _ in range(width)),
                  tuple(rng.randrange(1, 8) for _ in range(width)), 8) for _ in range(CASES_PER_SHAPE)]
        expected = [optimizer.run(0, encoded(*case)) for case in cases]
        assert [optimizer.run(1, encoded(*case)) for case in cases] == expected
        samples = []
        for index in range(TIMING_ROUNDS):
            measurements = {}
            for method in ((0, 1) if index % 2 == 0 else (1, 0)):
                begin = perf_counter_ns()
                observed = [optimizer.run(method, encoded(*case)) for case in cases]
                measurements[method] = perf_counter_ns() - begin
                assert observed == expected
            samples.append((measurements[0], measurements[1]))
        data[f"{width}x{cardinality}"] = {
            "n_inputs": len(cases), "paired_ns": samples,
            "median_ratio": median(streamed / quadratic for quadratic, streamed in samples),
        }
    gate = all(data[f"{width}x{num_values}"]["median_ratio"] <= 0.80
               for width, num_values in product((512, 2048), VALUES))
    clock = get_clock_info("perf_counter")
    return {"cpu": platform.processor(), "machine": platform.machine(), "platform": platform.system(),
            "clock_resolution_seconds": clock.resolution, "cells": data, "registration_passed": gate}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    optimizer = Optimizers(args.library)
    report = {"protocol_sha256": hash_bytes((HERE / "PROTOCOL.md").read_bytes()),
              "source_manifest_sha256": hash_bytes((HERE / "SOURCES.sha256").read_bytes()),
              "code_sha256": {name: hash_bytes((HERE / name).read_bytes()) for name in ("frontier.cpp", "experiment.py")},
              "workbook_base_reader_sha256": hash_bytes(Path(__import__("prepare_kam_vintage_revisions").__file__).read_bytes()),
              "fixture": check_fixture(optimizer)}
    if args.source:
        report["archive"] = score_archive(optimizer, args.source)
    if args.timing:
        report["timing"] = benchmark(optimizer)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, sort_keys=True, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
