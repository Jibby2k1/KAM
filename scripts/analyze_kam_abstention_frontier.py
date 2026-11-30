#!/usr/bin/env python3
"""Reconstruct exact finite-panel abstention trade-offs from signed numeric receipts."""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import groupby, pairwise, product
import json
import math
from pathlib import Path
import platform
from statistics import median
from time import perf_counter


@dataclass(frozen=True)
class Point:
    cutoff: float | None
    gain: int
    cost: int


def load(archive, provenance):
    expected = json.loads(provenance.read_bytes())["raw_sha256"]
    contents = json.loads(gzip.decompress(archive.read_bytes()))
    assert contents.keys() == expected.keys()
    for name, raw in contents.items():
        assert sha256(raw.encode()).hexdigest() == expected[name], name
    return {name: json.loads(raw) for name, raw in contents.items()}


def rows_for(receipts, phase):
    manifest = receipts["manifest"]
    cases = manifest["cases"][phase]
    is_native = {r["question_id"]: r["cohort"] == "native_unanswerable" for r in cases}
    seeds = manifest["seeds"]
    outcomes = {}
    for seed in seeds:
        for i in range(len(cases) // manifest["papers_per_shard"]):
            packet = receipts[f"{phase}-{seed}-{i:02d}"]
            assert (packet["split"], packet["seed"], packet["shard"]) == (phase, seed, i)
            for row in packet["records"]:
                if row["policy"] != "tail-32":
                    continue
                qid = row["question_id"]
                assert (seed, qid) not in outcomes and qid in is_native
                assert math.isfinite(row["margin"]) and 0 <= row["answer_f1"] <= 1
                value = Fraction(row["answer_f1"]) if not is_native[qid] else Fraction(0)
                assert value.denominator.bit_count() == 1
                if row["abstained"]:
                    assert value == 0
                outcomes[seed, qid] = row["margin"], int(is_native[qid] and not row["abstained"]), value
    assert outcomes.keys() == {(seed, qid) for seed in seeds for qid in is_native}
    scale = max(row[2].denominator for row in outcomes.values())
    by_seed = {}
    for seed in seeds:
        cells = []
        for qid in is_native:
            score, gain, value = outcomes[seed, qid]
            cells.append((score, gain, value.numerator * (scale // value.denominator)))
        by_seed[seed] = cells
    n = len(seeds) * sum(is_native.values())
    return by_seed, scale, n, len(outcomes) - n


def prefixes(rows):
    """Sort scores once and aggregate all ties before recording a decision."""
    gain = cost = 0
    prefix = [Point(None, gain, cost)]
    for cutoff, tied in groupby(sorted(rows, key=lambda row: row[0], reverse=True), key=lambda row: row[0]):
        for _, added_gain, added_cost in tied:
            gain += added_gain
            cost += added_cost
        prefix.append(Point(cutoff, gain, cost))
    return prefix


def direct(rows, cutoffs):
    """Independent quadratic reference for an exact tie and accounting check."""
    result = [Point(None, 0, 0)]
    for cutoff in cutoffs:
        selected = [(gain, cost) for score, gain, cost in rows if score >= cutoff]
        result.append(Point(cutoff, sum(g for g, _ in selected), sum(c for _, c in selected)))
    return result


def cheapest_per_gain(prefix):
    result = {}
    for point in prefix:
        # The prefix cost cannot fall as the threshold is lowered.
        result.setdefault(point.gain, point)
    return list(result.values())


def lower_hull(points):
    hull = []
    for p in points:
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b.cost - a.cost) * (p.gain - b.gain) < (p.cost - b.cost) * (b.gain - a.gain):
                break
            hull.pop()
        hull.append(p)
    return hull


def separate_cutoffs(by_seed, minimum_gain, minimum_seeds):
    # Exact min-plus composition over gains and the number of seeds that improve.
    states = {(0, 0): (0, [])}
    all_choices = []
    for seed, rows in by_seed.items():
        choices_for_seed = cheapest_per_gain(prefixes(rows))
        all_choices.append(choices_for_seed)
        updated = {}
        for (gain, improving), (cost, choices) in states.items():
            for point in choices_for_seed:
                key = gain + point.gain, improving + int(point.gain > 0)
                new_cost = cost + point.cost
                if key not in updated or new_cost < updated[key][0]:
                    updated[key] = new_cost, [*choices, (seed, point)]
        states = updated
    optimum = min(((cost, gain, improving, choices) for (gain, improving), (cost, choices) in states.items()
                   if gain >= minimum_gain and improving >= minimum_seeds), key=lambda row: row[:3])
    # Three short checkpoint tables also permit independent product enumeration.
    reference = min((sum(p.cost for p in group), sum(p.gain for p in group), sum(p.gain > 0 for p in group))
                    for group in product(*all_choices)
                    if sum(p.gain for p in group) >= minimum_gain and sum(p.gain > 0 for p in group) >= minimum_seeds)
    assert optimum[:3] == reference
    return optimum


def number(value):
    return {"exact": str(value), "decimal": float(value)}


def native_bootstrap(histogram, draws):
    """Exact paired paper-bootstrap distribution for small integer seed counts."""
    ways = Counter({0: 1})
    for _ in range(draws):
        following = Counter()
        for subtotal, multiplicity in ways.items():
            for gain, count in histogram.items():
                following[subtotal + gain] += multiplicity * count
        ways = following
    assert sum(ways.values()) == draws**draws
    return ways


def replay_checkpoint_cutoffs(receipts, cutoffs, phase):
    by_seed, scale, native, supported = rows_for(receipts, phase)
    chosen = {r["seed"]: r["cutoff"] for r in cutoffs}
    assert chosen.keys() == by_seed.keys()
    costs, gains, gain_by_paper = {}, {}, [0] * len(next(iter(by_seed.values())))
    for seed, rows in by_seed.items():
        cutoff = chosen[seed]
        selected = [(i, gain, cost) for i, (score, gain, cost) in enumerate(rows)
                    if cutoff is not None and score >= cutoff]
        costs[seed] = sum(c for _, _, c in selected)
        gains[seed] = sum(g for _, g, _ in selected)
        for i, gain, _ in selected:
            gain_by_paper[i] += gain
    papers = [g for g, r in zip(gain_by_paper, receipts["manifest"]["cases"][phase], strict=True)
              if r["cohort"] == "native_unanswerable"]
    assert sum(papers) == sum(gains.values()) and len(papers) * len(chosen) == native
    hist = Counter(papers)
    ways = native_bootstrap(hist, len(papers))
    total = sum(ways.values())

    def quantile(p):
        cumulative = 0
        for gain, count in sorted(ways.items()):
            cumulative += count
            if cumulative >= p * total:
                return number(Fraction(100 * gain, native))
        raise AssertionError("Missing bootstrap quantile")

    return {"recovered": sum(gains.values()), "by_seed": gains, "paper_gain_histogram": dict(hist),
            "recovery_points": number(Fraction(100 * sum(gains.values()), native)),
            "f1_cost_points": number(Fraction(100 * sum(costs.values()), supported * scale)),
            "seed_f1_cost_points": {seed: number(Fraction(100 * cost * len(chosen), supported * scale))
                                    for seed, cost in costs.items()},
            "exact_paired_paper_bootstrap95": [quantile(Fraction(1, 40)), quantile(Fraction(39, 40))]}


def analyze(receipts, phase):
    by_seed, scale, native, supported = rows_for(receipts, phase)
    rows = [row for cells in by_seed.values() for row in cells]
    prefix = prefixes(rows)
    assert prefix == direct(rows, [p.cutoff for p in prefix[1:]])
    points = cheapest_per_gain(prefix)
    target = Fraction(native, 20)
    count = math.ceil(target)
    critical = next(p for p in prefix if p.gain >= count)
    gains_strict = sum(g for s, g, _ in rows if s > critical.cutoff)
    assert gains_strict < count <= critical.gain
    hull = lower_hull(points)
    lower, upper = next((a, b) for a, b in pairwise(hull) if a.gain <= target <= b.gain)
    dx, dy = upper.gain - lower.gain, upper.cost - lower.cost
    assert dx > 0 and dy >= 0
    residuals = [dx * (p.cost - lower.cost) - dy * (p.gain - lower.gain) for p in prefix]
    assert min(residuals) == 0
    mixing = (target - lower.gain) / dx
    mixed_cost = (1 - mixing) * lower.cost + mixing * upper.cost
    budget_cost = Fraction(scale * supported, 50)
    attainable = max(p.gain for p in prefix if p.cost <= budget_cost)
    cost_scale = Fraction(100, scale * supported)

    def describe(point):
        return {"cutoff": point.cutoff, "recovered": point.gain, "cost_units": str(point.cost),
                "f1_cost_points": number(point.cost * cost_scale)}

    def separate(minimum_seeds):
        cost, gain, improving, choices = separate_cutoffs(by_seed, count, minimum_seeds)
        return {"recovered": gain, "seeds_with_recovery": improving, "f1_cost_points": number(cost * cost_scale),
                "cutoffs": [{"seed": seed, **describe(p)} for seed, p in choices]}

    def gain_at_budget(budget):
        for a, b in pairwise(hull):
            if a.cost <= budget < b.cost:
                return a.gain + (b.gain - a.gain) * (budget - a.cost) / (b.cost - a.cost)
        return Fraction(hull[-1].gain)

    result = {"native_seed_papers": native, "supported_seed_papers": supported, "score_groups": len(prefix) - 1,
              "recoverable": prefix[-1].gain, "cost_units_per_f1": str(scale), "target_recovery_count": number(target),
              "deterministic": {"critical": describe(critical), "strictly_above_critical": gains_strict,
                                "minimum_recovery_count": count,
                                "best_recovered_at_two_f1_points": attainable},
              "randomized_expected": {"lower": describe(lower), "upper": describe(upper),
                                      "upper_probability": number(mixing), "minimum_f1_cost_points": number(mixed_cost * cost_scale),
                                      "best_recovery_points_at_one_f1_point": number(100 * gain_at_budget(budget_cost / 2) / native),
                                      "best_recovery_points_at_two_f1_points": number(100 * gain_at_budget(budget_cost) / native)},
              "checkpoint_specific": {"at_least_one_improving_seed": separate(1), "at_least_two_improving_seeds": separate(2)},
              "frontier": [describe(p) for p in points]}
    return result


def certificate(test):
    critical = test["deterministic"]["critical"]
    low, high = (test["randomized_expected"][key] for key in ("lower", "upper"))
    native = test["native_seed_papers"]
    supported = test["supported_seed_papers"]
    critical_count = test["deterministic"]["minimum_recovery_count"]
    gain0, cost0 = low["recovered"], int(low["cost_units"])
    gain1, cost1 = high["recovered"], int(high["cost_units"])
    entries = ",\n   ".join(f"({r['recovered']}, {r['cost_units']})" for r in test["frontier"])
    n, c = gain1 - gain0, cost1 - cost0
    scale = int(test["cost_units_per_f1"])
    mixing = Fraction(test["randomized_expected"]["upper_probability"]["exact"])
    numerator, denominator = mixing.numerator, mixing.denominator
    complement = denominator - numerator
    return f'''/-!
Replayed QASPER test points from the signed GPU receipts. Costs are sums of
represented binary64 F1 values multiplied by {scale}.
Each pair stores a recovery count and the cheapest deterministic cost at that count.
Reproduce with scripts/analyze_kam_abstention_frontier.py.
-/

namespace KAM.QASPERFrontierCertificate

def points : List (Nat × Nat) :=
  [{entries}]

theorem critical_count_rounding : 20 * ({critical_count} - 1 : Nat) < {native} ∧
    {native} ≤ 20 * ({critical_count} : Nat) := by decide

theorem deterministic_minimum_on_points :
    (points.filter (fun p => decide ({critical_count} ≤ p.1))).all
      (fun p => decide ({critical['cost_units']} ≤ p.2)) = true := by decide

theorem deterministic_minimum_attained : ({critical['recovered']}, {critical['cost_units']}) ∈ points := by decide

theorem deterministic_two_point_budget_insufficient :
    ({scale} : Nat) * {supported} < 50 * {critical['cost_units']} := by decide

theorem mixture_supporting_line_on_points :
    points.all (fun p => decide ({n} * p.2 + {c} * {gain0} ≥ {n} * {cost0} + {c} * p.1)) = true := by decide

theorem mixture_anchors_present : ({gain0}, {cost0}) ∈ points ∧ ({gain1}, {cost1}) ∈ points := by decide

theorem mixture_attains_expected_target :
    20 * ({complement} * {gain0} + {numerator} * {gain1} : Nat) = {denominator} * {native} := by decide

theorem mixture_within_two_point_budget :
    50 * ({complement} * {cost0} + {numerator} * {cost1} : Nat) ≤ {denominator} * {scale} * {supported} := by decide

end KAM.QASPERFrontierCertificate
'''


def timing(receipts):
    seeds, _, _, _ = rows_for(receipts, "test")
    observed = [row for records in seeds.values() for row in records]
    sizes = (observed, [(float(i), row[1], row[2]) for i, row in enumerate(observed * 8)])
    output = []
    for rows in sizes:
        cutoffs = sorted({r[0] for r in rows}, reverse=True)
        assert prefixes(rows) == direct(rows, cutoffs)

        def measure(call):
            durations = []
            for _ in range(5):
                start = perf_counter()
                call()
                durations.append(perf_counter() - start)
            return median(durations)

        fast = measure(lambda: prefixes(rows))
        slow = measure(lambda: direct(rows, sorted({r[0] for r in rows}, reverse=True)))
        output.append({"rows": len(rows), "distinct_scores": len(cutoffs), "prefix_median_seconds": fast,
                       "direct_median_seconds": slow, "speed_ratio": slow / fast})
    return {"repeats": 5, "python": platform.python_version(), "machine": platform.machine(),
            "aggregation": "binary64 score order and exact scaled integer loss", "runs": output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "provenance", "summary", "certificate"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--timing-output", type=Path)
    args = parser.parse_args()
    data = load(args.archive, args.provenance)
    result = {phase: analyze(data, phase) for phase in ("dev", "test")}
    cutoffs = result["dev"]["checkpoint_specific"]["at_least_two_improving_seeds"]["cutoffs"]
    dev_replay = replay_checkpoint_cutoffs(data, cutoffs, "dev")
    assert dev_replay["f1_cost_points"]["decimal"] <= 1
    assert max(r["decimal"] for r in dev_replay["seed_f1_cost_points"].values()) <= 2
    result["development_selected_checkpoint_replay"] = {"cutoffs": cutoffs, "dev": dev_replay,
                                                         "test": replay_checkpoint_cutoffs(data, cutoffs, "test")}
    result["source_archive_sha256"] = sha256(args.archive.read_bytes()).hexdigest()
    args.summary.write_text(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
    args.certificate.write_text(certificate(result["test"]))
    if args.timing_output:
        args.timing_output.write_text(json.dumps(timing(data), sort_keys=True, separators=(",", ":")) + "\n")
