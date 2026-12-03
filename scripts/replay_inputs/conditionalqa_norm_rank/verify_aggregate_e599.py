"""Independently verify reported arithmetic from an E599 aggregate alone."""

import argparse
from fractions import Fraction
from hashlib import sha256
from math import isfinite
from pathlib import Path
import json


FLOORS = ("0", "1/10", "1/4")
RANKS = ("1", "2", "4", "8", "16", "32", "64", "full")
TRIAL_ORDER = ("uniform",) + tuple(f"{name}:{floor}" for floor in FLOORS for name in ("deficit", "frank_wolfe"))
SCALE = 10**12
SCORE_METHODS = {"direct-frobenius", "verified-gram-clipping"}


def require(ok):
    if not ok:
        raise ValueError("e599-inconsistent-aggregate-arithmetic")


def verify(result):
    if result.get("status") == "unresolved_comparison_cap":
        require(result["registered_signed_comparisons"] > 605_000)
        return 0
    require(0 < result["registered_signed_comparisons"] <= 605_000)
    trials = result["verified_witnesses"]
    require(set(trials).issubset(TRIAL_ORDER))
    table = result["strict_necessary_frobenius_norm_by_floor_and_rank"]
    require(set(table) == set(FLOORS))
    ordered_trials = [(name, trials[name]) for name in TRIAL_ORDER if name in trials]
    for name, trial in ordered_trials:
        require(set(trial["energy_upper_binary64_hex_by_rank"]) == set(RANKS) ==
                set(trial["energy_cap_method_by_rank"]))
        require(set(trial["energy_cap_method_by_rank"].values()).issubset(SCORE_METHODS) and
                trial["energy_cap_method_by_rank"]["full"] == "direct-frobenius")
    checked = 0
    for gamma, reported in table.items():
        require(set(reported) == set(RANKS))
        for rank, chosen in reported.items():
            ticks, witness = (0, None) if chosen is None else (chosen["bound_ticks_1e_12"], chosen["witness"])
            require(type(ticks) is int and ticks >= 0 and (chosen is None or ticks > 0))
            boundary, next_tick = Fraction(ticks, SCALE)**2, Fraction(ticks + 1, SCALE)**2
            first_tie = None
            for name, trial in ordered_trials:
                trace = float.fromhex(trial["normalized_backbone_upper_binary64_hex"])
                hi_hex = trial["energy_upper_binary64_hex_by_rank"][rank]
                hi = float.fromhex(hi_hex)
                require(isfinite(trace) and isfinite(hi) and hi >= 0)
                deficit = Fraction(gamma) - Fraction(trace)
                if deficit <= 0 or hi == 0:
                    continue
                upper_sq = deficit**2 / Fraction(hi)
                require(next_tick >= upper_sq)
                if ticks > 0 and boundary < upper_sq and first_tie is None:
                    first_tie = name
                    require(witness == name and (witness is not None and chosen is not None) and
                            chosen["weighted_deficit_lower_exact"] == str(deficit) and
                            chosen["energy_upper_binary64_hex"] == hi_hex and
                            chosen["method"] == trial["energy_cap_method_by_rank"][rank] and
                            chosen["strict_frobenius_norm_lower"] == f"{ticks//SCALE}.{ticks%SCALE:012d}")
            require(first_tie == witness)
            checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    try:
        args = parser.parse_args()
        with args.aggregate.open("rb") as stream:
            raw = stream.read((1 << 20) + 1)
        require(0 < len(raw) <= 1 << 20 and sha256(raw).hexdigest() == args.expected_sha256)
        aggregate = json.loads(raw)
        require(aggregate["study"] == "kam-conditionalqa-norm-rank-certificate-e599-v1" and
                aggregate["pairs"] == 401 and aggregate["endpoints"] == 802 and
                aggregate["norm_conditional_capacity_only"] is True and
                aggregate["completed_dual_parent_custody_before_supports"] is True)
        print(json.dumps({"verified_reported_floor_rank_cells": verify(aggregate["result"]),
                          "verified_rounding_and_fixed_trial_selection": True,
                          "source_numeric_enclosures_replayed": False}, sort_keys=True))
    except (ValueError, TypeError, KeyError, OverflowError, OSError):
        raise SystemExit("e599-aggregate-arithmetic-replay-stop") from None


if __name__ == "__main__":
    main()
