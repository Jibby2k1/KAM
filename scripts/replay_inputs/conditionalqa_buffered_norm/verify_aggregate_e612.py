"""Verify the reported arithmetic using only the public E608 and E612 aggregates."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

NATIVE = "d6f316ed48ab797d485b5a49efcb5c54f22a1f91b5d4715722318f4f26432cba"
BASELINE = "f51049d56c2be4ec6dfaaca87fbdddd9404d3b26ee526b0b41c068ffad9bddc9"
FLOORS = ("0", "1/10")
TICK = Fraction(1, 10**12)


def require(ok):
    if not ok:
        raise ValueError("E612 public arithmetic or commitment mismatch")


def read(path, digest):
    with path.open("rb") as handle:
        raw = handle.read(262_145)
    require(0 < len(raw) <= 262_144 and sha256(raw).hexdigest() == digest)
    return json.loads(raw)


def trial(floor, witness):
    energy = Fraction(float.fromhex(witness["frob_energy_upper_hex"]))
    baseline = Fraction(float.fromhex(witness["base_trace_upper_hex"]))
    require(energy >= 0)
    gap = Fraction(floor) - baseline
    return gap**2 / energy if gap > 0 and energy > 0 else Fraction(0)


def verify(report, prior):
    require(report["e608_aggregate_sha256"] == BASELINE)
    require((report["pairs"], report["endpoints"], report["original_signed_key_row_occurrences"],
             report["comparison_occurrences"]) == (401, 802, 6436, 13140))
    require(set(report["floors"]) == set(prior["floors"]) == set(FLOORS))
    require(report["distinct_dyadic_proposals_scored"] == 9)
    witnesses = [
        row for row in report["new_dual_witnesses"].values()
        if row["status"] == "original_outward_integer_direction"
    ]
    require(len(witnesses) > 0)
    for floor in FLOORS:
        row = report["floors"][floor]
        before = prior["floors"][floor]
        inherited = {key: Fraction(before["best_squared_norm_" + key + "_exact"])
                     for key in ("lower", "upper")}
        for key, bound in inherited.items():
            require(bound == Fraction(row["inherited_squared_norm_" + key + "_exact"]))
        for witness in witnesses:
            require(trial(floor, witness) == Fraction(witness["squared_norm_lower_exact"][floor]))
        best_new_lower = max(trial(floor, witness) for witness in witnesses)
        lower = max(inherited["lower"], best_new_lower)
        require(Fraction(row["new_squared_norm_lower_exact"]) == best_new_lower)
        require(Fraction(row["best_squared_norm_lower_exact"]) == lower)
        upper_proposal = row["new_upper"]
        require(upper_proposal == row["best_new_direct_upper"] and row["best_upper_is_new"])
        require(upper_proposal["method"] == "direct_dyadic_verified")
        require(upper_proposal["original_endpoints_verified"] == 802)
        require(Fraction(upper_proposal["minimum_raw_margin_exact"]) > Fraction(floor))
        upper = Fraction(upper_proposal["squared_norm_upper_exact"])
        require(lower <= upper < inherited["upper"])
        require(upper == Fraction(row["best_squared_norm_upper_exact"]))
        if row["best_new_scaled_upper"] is not None:
            require(upper <= Fraction(row["best_new_scaled_upper"]["squared_norm_upper_exact"]))
        lo = Fraction(row["best_norm_lower_strict_decimal"])
        hi = Fraction(row["best_norm_upper_outward_decimal"])
        require(lo**2 < lower <= (lo + TICK)**2 and (hi - TICK)**2 < upper <= hi**2)
        require(row["certified_upper_at_most_1p05_lower"] is True and hi <= Fraction(21, 20)*lo)
    return len(witnesses)


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("result", type=Path)
    args.add_argument("prior", type=Path)
    inputs = args.parse_args()
    count = verify(read(inputs.result, NATIVE), read(inputs.prior, BASELINE))
    print(f"Checked the two direct feasible bounds and {count} original dual directions.")


if __name__ == "__main__":
    main()
