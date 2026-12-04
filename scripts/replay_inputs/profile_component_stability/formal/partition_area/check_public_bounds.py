"""Recheck late labelled partition-area bounds using only the signed public H0 aggregate."""

from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from math import isfinite, isqrt
import json
from pathlib import Path


RECEIPT_SHA256 = "69eb489e2d4afee9da33d52d8a21276fa3e08e12b3fcfaa923025d7ec7a6d005"
SOURCES = {"hotpot": 138, "twowiki": 148}
SEEDS = ("731201", "731211", "731221")
ARMS = ("top4-linear", "top4-silu")
TRANSITIONS = ("64-128", "128-192", "192-256")
U = Fraction(1, 2**52)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sqrt_upper(value):
    """Upper square-root endpoint on an exact dyadic grid."""
    require(value >= 0, "negative square bound")
    scale = 2**64
    n = value.numerator * scale**2
    d = value.denominator
    low = isqrt(n // d)
    return Fraction(low if low**2 * d == n else low + 1, scale)


def decimal_endpoint(value, *, upward, places=9):
    scale = 10**places
    digits, extra = divmod(value.numerator * scale, value.denominator)
    digits += bool(extra and upward)
    return f"{digits // scale}.{digits % scale:0{places}d}"


def mean_area_interval(measured_rms, maximum, pairs):
    """Bounds for the exact mean absolute radius shift under the stated IEEE model."""
    require(type(pairs) is int and 0 < pairs < 2**20 and type(measured_rms) is float
            and isfinite(measured_rms) and measured_rms >= 0, "invalid pair count or represented RMS")
    if maximum == 0:
        require(measured_rms == 0., "a zero exact maximum must have zero measured drift")
        return Fraction(), Fraction()
    require(Fraction(1, 2**64) <= maximum <= 1 and measured_rms > 0.,
            "the public cell exceeds the conservative arithmetic range")
    reported_square = Fraction.from_float(measured_rms)**2
    error = 16 * (pairs + 8) * U * maximum**2
    lower_square = max(Fraction(), reported_square - error)
    upper_square = min(maximum**2, reported_square + error)
    require(lower_square <= upper_square and upper_square >= maximum**2 / pairs,
            "the RMS and exact maximum cannot describe the same finite inventory")
    return lower_square / maximum, sqrt_upper(upper_square)


def summarize(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == RECEIPT_SHA256, "the public H0 aggregate failed its frozen digest")
    record = json.loads(raw)
    require(record["study"] == "kam-held-evidence-profile-component-stability-v1"
            and record["comparisons_reported"] == 72 and set(record["sources"]) == set(SOURCES),
            "the public aggregate does not describe the frozen 72 comparisons")
    totals = {}
    for source, size in SOURCES.items():
        fits = record["sources"][source]["fit_transitions"]
        require(set(fits) == set(SEEDS), "incomplete fixed fit roster")
        m = (size // 2) * (size // 2 - 1) // 2
        for arm in ARMS:
            cells = []
            for seed in SEEDS:
                history = fits[seed][arm]
                require(set(history) == set(TRANSITIONS), "original transition roster differs")
                for fold_index in range(2):
                    intervals = []
                    for transition in TRANSITIONS:
                        folds = history[transition]["folds"]
                        require(len(folds) == 2 and folds[fold_index]["held_fold"] == fold_index, "fold pairing drifted")
                        g = folds[fold_index]["geometry"]
                        require(g["labelled_pairs"] == m, "the finite labelled pair count differs")
                        top = g["uniform_edge_bound"]["max_labelled_drift_exact"]
                        maximum = Fraction(top["numerator"], top["denominator"])
                        intervals.append(mean_area_interval(g["labelled_connections"]["absolute_rms_drift"], maximum, m))
                    cells.append(intervals)
            earlier_lower = sum((cell[0][0] for cell in cells), Fraction()) / len(cells)
            later_upper = sum((cell[-1][1] for cell in cells), Fraction()) / len(cells)
            totals[source, arm] = (sum(cell[-1][1] < cell[0][0] for cell in cells),
                                   earlier_lower, later_upper)
    return totals


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("receipt", type=Path)
    args = cli.parse_args()
    assert sqrt_upper(Fraction(4, 9)) >= Fraction(2, 3) and sqrt_upper(Fraction(9, 16)) == Fraction(3, 4)
    assert mean_area_interval(0., Fraction(), 1) == (0, 0)
    assert decimal_endpoint(Fraction(1, 3), upward=False, places=3) == "0.333"
    assert decimal_endpoint(Fraction(1, 3), upward=True, places=3) == "0.334"
    totals = summarize(args.receipt)
    assert sum(row[0] for row in totals.values()) == 20
    assert all(row[1] > row[2] for row in totals.values())
    for (source, arm), (count, early, late) in totals.items():
        lower, upper = decimal_endpoint(early, upward=False), decimal_endpoint(late, upward=True)
        print(f"{source:7} {arm:11} {count}/6 cells, pooled early lower {lower}, late upper {upper}")


if __name__ == "__main__":
    main()
