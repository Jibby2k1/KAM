"""Check public exact arithmetic behind the E604 bounds."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def require(condition):
    if not condition:
        raise ValueError("E604 aggregate arithmetic check failed")


def positive_ray(floor, energy, baseline):
    deficit = floor - baseline
    if deficit <= 0 or energy == 0:
        return Fraction(0), Fraction(0)
    return deficit**2 / energy, deficit / energy


def verify(report):
    floors = ("0", "1/100", "1/40", "1/20", "1/10")
    lower = report["lower"]
    require(report["study"] == "kam-e604-conditionalqa-unrestricted-minimum-norm-v1")
    require((report["pairs"], report["endpoints"], lower["comparison_occurrences"]) == (401, 802, 13140))
    require(set(lower["floors"]) == set(floors))
    enclosures = {
        name: (Fraction(float.fromhex(cell["frobenius_energy_upper_binary64_hex"])),
               Fraction(float.fromhex(cell["normalized_backbone_upper_binary64_hex"])))
        for name, cell in lower["witness_enclosures"].items()
    }
    require(len(enclosures) == 11 and all(energy >= 0 for energy, _ in enclosures.values()))
    tick = Fraction(1, 10**12)
    for floor in floors:
        row = lower["floors"][floor]
        maximum = max(positive_ray(Fraction(floor), *cell)[0] for cell in enclosures.values())
        check, scale = positive_ray(Fraction(floor), *enclosures[row["winning_fixed_trial"]])
        require(check == maximum == Fraction(row["squared_norm_lower_exact"]))
        require(scale == Fraction(row["ray_scale_exact"]) and scale > 0)
        printed = Fraction(row["strict_norm_lower"])
        require(0 <= printed**2 < check <= (printed + tick)**2)

    upper = report["scaled_upper"]
    require(upper["status"] == "exact_verified_full_width_scaled_witnesses")
    require(set(upper["floors"]) == set(floors))
    original = Fraction(upper["exact_raw_minimum_gap"])
    require(original > 0)
    for floor in floors:
        row = upper["floors"][floor]
        scale = Fraction(row["scale_exact"])
        require(scale == max(Fraction(1), Fraction(floor) / original))
        require(Fraction(row["minimum_scaled_raw_margin_exact"]) == original * scale >= Fraction(floor))
        printed = Fraction(row["norm_upper_upward_decimal"])
        squared = Fraction(row["squared_norm_upper_exact"])
        require(printed > tick and (printed - tick)**2 < squared <= printed**2)
    return len(floors)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    args = parser.parse_args()
    with args.aggregate.open("rb") as stream:
        payload = stream.read((1 << 20) + 1)
    require(0 < len(payload) <= 1 << 20 and sha256(payload).hexdigest() == args.expected_sha256)
    count = verify(json.loads(payload))
    print(f"Checked {count} floors, 11 dual directions and 5 feasible upper roundings against the public receipt.")


if __name__ == "__main__":
    main()
