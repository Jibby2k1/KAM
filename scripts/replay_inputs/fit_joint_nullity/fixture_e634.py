"""Independent finite enumeration of the endpoint-only counting certificate."""
from itertools import combinations
import json

from capacity_e634 import certificate


def fixture():
    runs = 0
    for p in range(2, 7):
        for d in range(1, 6):
            for sizes in ((2, 2, 3, 3, 4, 4), (16, 2), (3, 3, 2, 5, 4), (2, 3, 6)):
                counts = [min(size - 1, d) for size in sizes for j in range(2)]
                result = certificate(sizes, p, d)
                assert result["within_bank_observation_dimension_upper"] == sum(counts)
                for row in result["width_certificates"]:
                    rank = row["rank_at_most"]
                    n = min(len(counts), p - rank)
                    exact = min(sum(v for i, v in enumerate(counts) if i not in deleted)
                                for deleted in map(set, combinations(range(len(counts)), n)))
                    assert exact == row["remaining_joint_equations_upper"]
                    assert max(0, rank*d-exact) == row["kernel_dimension_lower"]
                    runs += 1
    return {"exhaustive_rank_budget_cases": runs, "phase": "non-native-exact",
            "worked_example": certificate((2, 3, 4), 4, 4)}


if __name__ == "__main__":
    print(json.dumps(fixture(), sort_keys=True, separators=(",", ":")))
