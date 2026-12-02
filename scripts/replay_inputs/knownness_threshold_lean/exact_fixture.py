"""Generated rational cases for strict thresholds and finite endpoint coverage."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement, product
import json


@dataclass(frozen=True)
class Pair:
    known_unique: bool
    known_correct: bool
    known: Fraction
    absent_unique: bool
    absent: Fraction

    def lower(self):
        return max(0, self.absent if self.absent_unique else 0)


def direct(p, t):
    known = p.known_unique and p.known_correct and p.known > t
    absent = p.absent_unique and p.absent > t
    return t >= 0 and known and not absent


def interval(p, t):
    return p.known_unique and p.known_correct and p.lower() <= t < p.known


def boundary_grid(scores):
    breaks = sorted({Fraction(0), *(s for s in scores if s >= 0)})
    return [Fraction(-1), *breaks, *((x + y) / 2 for x, y in zip(breaks, breaks[1:])), breaks[-1] + 1]


def need(ok, label):
    if not ok:
        raise AssertionError(label)


def main():
    nums = list(map(Fraction, ("-2", "-1", "0", "1/2", "1", "2", "7")))
    pairs = [Pair(ku, kc, b, au, a) for ku, kc, au, b, a in product((False, True), (False, True), (False, True), nums, nums)]
    probes = boundary_grid(nums)
    classes = {"wrong_rank": 0, "nonpositive": 0, "confidence_conflict": 0, "feasible": 0}
    for p in pairs:
        rank = p.known_unique and p.known_correct
        reasons = dict(wrong_rank=not rank, nonpositive=rank and p.known <= 0,
                       confidence_conflict=rank and 0 < p.known <= p.lower(),
                       feasible=rank and p.lower() < p.known)
        need(sum(reasons.values()) == 1, "exclusive classifier")
        selected = next(k for k, v in reasons.items() if v)
        classes[selected] += 1
        need(all(direct(p, t) == interval(p, t) for t in probes), "half-open scope or tie failure")
        need(direct(p, p.lower()) == reasons["feasible"]
             and not direct(p, p.known) and any(direct(p, t) for t in probes) == reasons["feasible"],
             "endpoint feasibility occurrence")

    closed = [Pair(True, True, b, True, a) for a, b in product(map(Fraction, (0, 1, 2, 3)), repeat=2) if a < b]
    profiles = [*closed, Pair(False, True, Fraction(3), True, Fraction(1)),
                Pair(True, False, Fraction(3), True, Fraction(0)),
                Pair(True, True, Fraction(0), False, Fraction(7)),
                Pair(True, True, Fraction(2), True, Fraction(2)),
                Pair(True, True, Fraction(1), False, Fraction(7)),
                Pair(True, True, Fraction(2), True, Fraction(-1))]
    checked_panels = checked_dominance = 0
    for width in range(5):
        for panel in combinations_with_replacement(profiles, width):
            tgrid = boundary_grid([v for p in panel for v in (p.known, p.absent, p.lower())])
            candidates = sorted({0, *(p.lower() for p in panel if direct(p, p.lower()))})
            c_best = max(sum(direct(p, e) for p in panel) for e in candidates)
            reference = max(sum(direct(p, t) for p in panel) for t in tgrid if t >= 0)
            need(c_best == reference, "a right or interior probe improved maximum coverage")
            for t in (x for x in tgrid if x >= 0):
                active = [p for p in panel if direct(p, t)]
                move = max((p.lower() for p in active), default=0)
                need(move in candidates and move <= t and all(direct(p, move) for p in active),
                     "leftward covering implication")
                checked_dominance += 1
            checked_panels += 1
    pair0 = Pair(True, True, Fraction(1), False, Fraction(7))
    pair1 = Pair(True, True, Fraction(2), True, Fraction(1))
    e = [Fraction(0), Fraction(1)]
    need([sum(direct(p, t) for p in (pair0, pair1)) for t in e] == [1, 1], "attained pair gap fixture")
    return {"generated_only": True, "arithmetic": "exact rational", "pair_types": len(pairs), "per_pair_probes": len(probes),
            "failure_class_counts": classes, "generated_panels": checked_panels,
            "leftward_pointwise_coverage_checks": checked_dominance,
            "fixture_pair_specific_attainable": 2, "fixture_best_shared_attainable": 1, "native_outcomes_read": 0}


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, indent=2))
