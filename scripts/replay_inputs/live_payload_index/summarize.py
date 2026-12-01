"""Compute publication aggregates from the generated-run wall measurements."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


ROUTES = ("scan", "ordered", "fenwick")
SHAPES = ((4096, 32), (4096, 128), (65536, 32), (65536, 1024), (65536, 4096), (262144, 512))


def summarize(csv_file):
    records = defaultdict(dict)
    with csv_file.open() as source:
        for cell in csv.DictReader(source):
            shape = (int(cell["rows"]), int(cell["releases"]))
            repeat = int(cell["repeat"])
            route = cell["route"]
            position = int(cell["position"])
            elapsed = int(cell["elapsed_ns"])
            retained = int(cell["eventually_required"])
            assert shape in SHAPES and route in ROUTES and 0 <= repeat < 9
            assert 0 <= position < 3 and elapsed > 0 and 0 <= retained <= shape[0]
            assert (repeat, route) not in records[shape]
            records[shape][repeat, route] = position, elapsed, retained
    assert tuple(records) == SHAPES
    result = {}
    for (rows, releases), cells in records.items():
        assert len(cells) == 27
        route_positions = Counter((route, info[0]) for (_, route), info in cells.items())
        assert len(route_positions) == 9 and set(route_positions.values()) == {3}
        assert len({info[2] for info in cells.values()}) == 1
        times = {mode: [cells[rep, mode][1] / 1e6 for rep in range(9)] for mode in ROUTES}
        mids = {mode: median(vals) for mode, vals in times.items()}
        result[f"{rows}:{releases}"] = {"median_ms": mids,
            "reduction_of_medians_vs_scan": {mode: 1 - mids[mode] / mids["scan"] for mode in ROUTES[1:]},
            "median_paired_reduction_vs_scan": {mode: median(1 - a/b for a,b in zip(times[mode], times["scan"]))
                                                for mode in ROUTES[1:]},
            "exact_eventually_required_count": cells[0, "scan"][2], "repeats": 9,
            "balanced_each_route_each_position": True}
    return result


def main():
    p = ArgumentParser(description=__doc__)
    for name in ("arm64", "epyc", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    results = {name: summarize(file) for name,file in (("arm64",args.arm64),("epyc",args.epyc))}
    for shape in results["arm64"]:
        assert results["arm64"][shape]["exact_eventually_required_count"] == results["epyc"][shape]["exact_eventually_required_count"]
    gates = {machine: all(row[f"65536:{width}"]["reduction_of_medians_vs_scan"]["fenwick"] >= 0.25
                          for width in (1024,4096)) for machine,row in results.items()}
    record = {"finite_first_witness_histories_per_run":1555,"no_native_values_used":True,
              "measure":"exact first-witness vector, complete prebucketed batch-processing call",
              "source_csv_sha256":{"arm64":sha256(args.arm64.read_bytes()).hexdigest(),
                                  "epyc":sha256(args.epyc.read_bytes()).hexdigest()},
              "metrics":results,"high_release_gate":gates}
    with args.output.open("x") as out:
        json.dump(record,out,sort_keys=True,indent=2,allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
