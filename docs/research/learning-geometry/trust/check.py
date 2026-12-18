"""Run python3 check.py beside scores.csv, coverage.csv and contrasts.csv.

Check the public aggregate arithmetic and decision rules. The reported interval
and deletion bounds are inputs. Recomputing those bounds requires grouped data.
"""
import csv
import math
from collections import Counter
from itertools import product
from pathlib import Path


SITES = ("CCOS", "Electron")
SUBSETS = ("all", "covered", "uncovered")
METHODS = ("P R M S constant base self cross both distance shape "
           "alignB alignH logB logH squareB squareH").split()
PAIRS = (
    ("constant", "base"), ("constant", "shape"), ("base", "shape"),
    ("base", "both"), ("both", "shape"), ("S", "shape"),
    ("constant", "alignB"), ("alignB", "shape"), ("alignB", "alignH"),
    ("replacement_effect_M", "replacement_effect_R"),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, label):
    require(math.isfinite(x) and abs(x - y) <= 1e-10, f"{label} differs ({x} vs {y})")


def table(name, keys, expected):
    rows = {}
    with Path(__file__).with_name(name).open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = tuple(row[k] for k in keys)
            require(key not in rows, f"Duplicate {key} in {name}")
            rows[key] = row
    require(set(rows) == set(expected), f"Unexpected or missing rows in {name}")
    return rows


def worked_example():
    """Both forecasts have self-collision 5/8. Their cross-collision is 3/8."""
    s, m, outcome = (0.75, 0.25), (0.25, 0.75), (0, 1)
    weight = 0.25

    def dot(x, y):
        return sum(a * b for a, b in zip(x, y))

    def brier(p):
        return sum((a - b) ** 2 for a, b in zip(outcome, p))

    delta = [b - a for a, b in zip(s, m)]
    mix = [a + weight * d for a, d in zip(s, delta)]
    energy = dot(s, s) + dot(m, m) - 2 * dot(s, m)
    alignment = dot(outcome, delta) - dot(s, delta)
    saving = 2 * weight * alignment - weight ** 2 * energy
    require(energy == dot(delta, delta) == 1 / 2, "Collision geometry failed")
    require(saving == brier(s) - brier(mix) == 11 / 32, "Brier identity failed")


def check_scores(site, scores, coverage):
    def row(subset, method):
        return scores[site, subset, method]

    counts = {}
    for subset in SUBSETS:
        denominators = {(int(row(subset, k)["n"]), int(row(subset, k)["days"])) for k in METHODS}
        require(len(denominators) == 1, f"{site} {subset} denominators differ")
        n, days = counts[subset] = denominators.pop()
        require(0 < days <= n, f"{site} invalid {subset} counts")

    matched, matched_days = counts["covered"]
    missed, missed_days = counts["uncovered"]
    total, days = counts["all"]
    require(total == matched + missed == int(coverage["total"]), f"{site} probe total")
    require(total % 8 == 0, f"{site} expected eight probes per window")
    require(max(matched_days, missed_days) <= days <= matched_days + missed_days, f"{site} day counts")
    require((matched, matched_days) == (int(coverage["matched"]), int(coverage["days"])),
            f"{site} matched counts")
    close(matched / total, float(coverage["coverage"]), f"{site} coverage")

    for method in METHODS:
        for field in ("bits", "accuracy", "brier", "weight"):
            if field == "weight" and method in ("P", "R", "M", "S"):
                continue
            pooled = sum(counts[sub][0] * float(row(sub, method)[field])
                         for sub in ("covered", "uncovered")) / total
            close(pooled, float(row("all", method)[field]), f"{site} {method} {field}")

    loss = {k: float(row("all", k)["bits"]) for k in METHODS}
    # Each replacement cost uses only the probes where a donor was available.
    for k in ("M", "R"):
        original = float(row("covered", k)["bits"])
        close(original, float(coverage[k + "_loss"]), f"{site} {k} matched loss")
        loss["replacement_effect_" + k] = float(coverage[k + "_replacement"]) - original
    return counts, loss


def decision(row, mean, starts, history):
    if history and (int(row["n"]) < 100 or int(row["days"]) < 20):
        return "unresolved"
    fields = ("lower", "upper", "min_day", "max_day")
    if any(row[k] == "" for k in fields):
        return "unresolved"
    bounds = [float(row[k]) for k in fields]
    require(all(math.isfinite(x) for x in bounds), "Non-finite bounds")
    low, high, day_min, day_max = bounds
    require(low <= high and day_min <= day_max, "Invalid bounds")
    threshold = 0.002 if history else 0.0005
    if mean >= threshold and low > 0 and day_min > 0 and sum(x > 0 for x in starts) >= 5:
        return "pass"
    if mean <= -threshold and high < 0 and day_max < 0 and sum(x < 0 for x in starts) >= 5:
        return "harm"
    return "unresolved"


def main():
    worked_example()
    scores = table("scores.csv", ("site", "subset", "method"), product(SITES, SUBSETS, METHODS))
    coverage = table("coverage.csv", ("site",), product(SITES))
    contrasts = table("contrasts.csv", ("site", "id"), product(SITES, map(str, range(1, 11))))
    outcomes = Counter()
    print("Site       ID  Probes   Saving (bits)   Decision")
    for site in SITES:
        counts, loss = check_scores(site, scores, coverage[(site,)])
        for i, (left, right) in enumerate(PAIRS, 1):
            row = contrasts[site, str(i)]
            label = f"{site} comparison {i}"
            history = i == 10
            require((row["left"], row["right"]) == (left, right), f"{label} orientation")
            n, days = counts["covered" if history else "all"]
            require((int(row["n"]), int(row["days"])) == (n, days), f"{label} denominator")
            starts = [float(row[f"s{k}"]) for k in range(7311, 7317)]
            mean = math.fsum(starts) / len(starts)
            close(mean, loss[left] - loss[right], label)
            close(mean, float(row["saved"]), label)
            require(sum(x > 0 for x in starts) == int(row["positive"]), f"{label} signs")
            result = decision(row, mean, starts, history)
            require(result == row["result"], f"{label} expected {result}")
            outcomes[result] += 1
            print(f"{site:<9} {i:>3} {n:>7} {mean:>15.6f}   {result}")
    print(f"Verified {len(contrasts)} decisions with the published interval and day-deletion bounds.")
    print(f"{outcomes['pass']} pass, {outcomes['harm']} harm, {outcomes['unresolved']} unresolved.")


if __name__ == "__main__":
    main()
