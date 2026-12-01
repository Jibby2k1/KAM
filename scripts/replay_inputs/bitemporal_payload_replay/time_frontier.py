"""Time exact cutoff-grid and step-function required-row selectors on the same inputs."""
from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

from compare import axes, frontier, sha


ROOT = Path(__file__).resolve().parent
WIDTHS = (256, 1024, 4096)
LAGS = (8, 128)
ROUNDS = 7
CASES = 12


def grid_selector(values, arrivals):
    knowledge = axes(arrivals)
    coordinates = {value: index for index, value in enumerate(knowledge)}
    state = [0] * len(knowledge)
    retained = []
    for issue, (payload, arrival) in enumerate(zip(values, arrivals, strict=True)):
        start = coordinates[arrival]
        with_row = [payload] * (len(knowledge) - start)
        if state[start:] != with_row:
            state[start:] = with_row
            retained.append(issue)
    return tuple(retained)


def generate(random, width, lag):
    last = random.randrange(1, 17)
    values = []
    for _ in range(width):
        if random.random() < .15:
            last = random.randrange(1, 17)
        values.append(last)
    return tuple(values), tuple(i + random.randrange(lag + 1) for i in range(width))


def replay():
    result = {}
    rng = Random(596418012)
    for width, lag in product(WIDTHS, LAGS):
        inputs = [generate(rng, width, lag) for _ in range(CASES)]
        expected = [grid_selector(*case) for case in inputs]
        assert [frontier(*case) for case in inputs] == expected
        measured = []
        for index in range(ROUNDS):
            elapsed = {}
            for fn in ((grid_selector, frontier) if index % 2 == 0 else (frontier, grid_selector)):
                begin = perf_counter_ns()
                measured_outputs = [fn(*case) for case in inputs]
                elapsed[fn.__name__] = perf_counter_ns() - begin
                assert measured_outputs == expected
            measured.append((elapsed["grid_selector"], elapsed["frontier"]))
        result[f"{width}-{lag}"] = {"observations": CASES, "paired_ns": measured,
            "paired_median_ratio": median(fast / full for full, fast in measured),
            "retained_rows_mean": sum(map(len, expected)) / CASES}
    return {"timing_protocol_sha256": sha((ROOT / "TIMING.md").read_bytes()),
            "algorithm_sha256": sha((ROOT / "compare.py").read_bytes()),
            "script_sha256": sha(Path(__file__).read_bytes()), "platform": platform.platform(),
            "exact_selected_index_parity": True, "by_shape": result,
            "practical_gate_passed": all(result[f"{n}-{lag}"]["paired_median_ratio"] <= .80
                                         for n, lag in product(WIDTHS[1:], LAGS))}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = replay()
    with args.output.open("x") as stream:
        json.dump(output, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
