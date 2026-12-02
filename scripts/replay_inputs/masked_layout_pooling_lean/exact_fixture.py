"""Independent reachability enumeration for the padded B8 pooling law."""
from itertools import product
import json


def minimum_map(cap):
    batch = [(f, s) for f in range(8) for s in range(9 - f)]
    known = {(0, 0): 0}
    layer = {(0, 0)}
    for rounds in range(1, cap + 1):
        adjacent = {(f + df, s + ds) for f, s in layer for df, ds in batch
                    if f + df <= cap and s + ds <= cap}
        layer = adjacent - known.keys()
        for point in layer:
            known[point] = rounds
        if not layer:
            break
    assert len(known) == (cap + 1) ** 2
    return known


def main():
    independent = minimum_map(30)
    shared_full_checks = shared_occupancy_checks = positive_cases = max_saving = 0
    for f1, s1, f2, s2 in product(range(16), repeat=4):
        saved = independent[f1,s1] + independent[f2,s2] - independent[f1+f2,s1+s2]
        assert saved >= 0
        positive_cases += saved > 0
        max_saving = max(max_saving, saved)
        if f1 <= 7*s1 and f2 <= 7*s2:
            assert saved <= 1
            shared_occupancy_checks += 1
        if 7*s1 <= f1 and 7*s2 <= f2:
            assert saved <= 1
            shared_full_checks += 1
    print(json.dumps({"independently_enumerated_minima": len(independent),
                      "combined_layout_count_cases": 16**4,
                      "shared_occupancy_bottleneck_cases": shared_occupancy_checks,
                      "shared_full_bottleneck_cases": shared_full_checks,
                      "strictly_improved_cases": positive_cases,
                      "maximum_saving_on_fixture": max_saving},sort_keys=True))


if __name__ == "__main__":
    main()
