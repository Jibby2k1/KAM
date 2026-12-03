from fractions import Fraction as F
import json

def write(t):
    return t / (1 + t + 2*t*t)

zero = F(0)
target = F(261, 1000)
floor = F(3, 4)
assert write(floor) == F(6, 23) < target
assert write(F(37, 50)) > target
assert write(F(3, 4)) < target
lattice = [F(a, 80) for a in range(1, 801)]
bounded = [t for t in lattice if max(t*t, 1/(t*t)) <= F(16,9)]
assert max(map(write, bounded)) == F(6, 23)
for t in lattice:
    q = 1 + t + 2*t*t
    test = t - target*q
    assert (test >= zero) == (write(t) >= target)
    assert 6*q - 23*t == (4*t-3)*(3*t-2)
print(json.dumps({"rational_points": len(lattice), "exact_budget_points": len(bounded),
                  "target": str(target), "sharp_budget_maximum": str(max(map(write, bounded))),
                  "threshold_identity_and_unbounded_rational_witness": True}, sort_keys=True, separators=(",",":")))
