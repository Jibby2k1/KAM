#!/usr/bin/env python3
"""Evaluate native add-only recovery gates under two checkpoint-dependence models."""

import argparse
from fractions import Fraction
from math import ceil, comb
from pathlib import Path

from kam_math_kl_protocol import write_json


SEEDS = 3
LEVEL = 40
POINT_TARGET = Fraction(1, 20)
ALTERNATIVES = (Fraction(3, 40), Fraction(1, 10))
SIZES = (16, 32, 64, 96, 128, 192, 256, 384)


def native_power(papers, true_recovery, gains_per_improved_paper):
    expected_improved = true_recovery * SEEDS / gains_per_improved_paper
    min_papers_confidence = next(m for m in range(1, papers+1) if LEVEL*(papers-m)**papers < papers**papers)
    min_papers_magnitude = ceil(POINT_TARGET * SEEDS * papers / gains_per_improved_paper)
    minimum = max(min_papers_confidence, min_papers_magnitude)
    numerator, denominator = expected_improved.numerator, expected_improved.denominator
    mass = 0
    for improved in range(minimum, papers+1):
        count = comb(papers, improved)*numerator**improved*(denominator-numerator)**(papers-improved)
        if gains_per_improved_paper == 1:
            # Independent uniform assignment of gains to the frozen seeds.
            count *= Fraction(SEEDS**(improved-1)-1, SEEDS**(improved-1))
        mass += count
    return {"native_gate_probability": float(Fraction(mass, denominator**papers)),
            "minimum_independently_improved_papers": minimum,
            "minimum_for_point_target": min_papers_magnitude,
            "minimum_for_bootstrap": min_papers_confidence}


def report():
    return {"seeds": SEEDS, "point_target": float(POINT_TARGET),
            "scenarios": {str(target): {str(n): {f"gains_per_improved_paper_{g}": native_power(n,target,g)
                                                     for g in (1, SEEDS)} for n in SIZES}
                          for target in ALTERNATIVES}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, report())
