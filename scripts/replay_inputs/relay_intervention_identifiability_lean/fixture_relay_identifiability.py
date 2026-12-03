"""Independent rational two-layer replay with live neutral keys and fixed masks."""

from fractions import Fraction as Q
from itertools import product
import json


ARMS = ("no-cut", "full-active", "full-near", "full-far", "direct-active", "direct-near", "direct-far")
KEYS = {"active": 2, "near": 1, "far": 0}
ZERO = (Q(0),) * 3


def key_list(arm, row):
    indices = list(range(row + 1))
    if arm != "no-cut":
        scope, offset = arm.split("-")
        if (scope == "full" and row > 2) or (scope == "direct" and row == 4):
            indices.remove(KEYS[offset])
    return indices


def attention(values, indices):
    return tuple(sum(values[i][axis] for i in indices) / len(indices) for axis in range(3))


def run(arm, source, theta, replacement=None):
    x = [ZERO, ZERO, (source, Q(0), Q(1)), ZERO, ZERO]
    relay_read = attention(x, key_list(arm, 3))
    y = x.copy()
    if replacement is None:
        relay_amount = relay_read[0] / relay_read[2] if relay_read[2] else Q(0)
    else:
        relay_amount = replacement
    y[3] = (Q(0), relay_amount, Q(0))
    u, v, marker = attention(y, key_list(arm, 4))
    score = 3 * v + 15 * theta * marker * (u - v)
    return score, -score, Q(1, 7)


def reach(arm, depth):
    live = {2}
    for _ in range(depth):
        live = {q for q in range(5) if any(v in live for v in key_list(arm, q))}
    return live


def verify():
    inputs = [Q(-7, 3), Q(-1), Q(-1, 9), Q(0), Q(1, 11), Q(1), Q(5, 2)]
    parameters = [Q(-2), Q(0), Q(1, 4), Q(1), Q(2), Q(13, 4)]
    replacements = [Q(-5, 2), Q(0), Q(1, 2), Q(3)]
    for row in range(5):
        assert all(row in key_list(arm, row) for arm in ARMS)
        for scope in ("full", "direct"):
            assert len({len(key_list(f"{scope}-{offset}", row)) for offset in KEYS}) == 1
    assert 4 not in reach("full-active", 2)
    assert 4 not in reach("direct-active", 1)
    assert 4 in reach("direct-active", 2)
    for source, theta, arm in product(inputs, parameters, ARMS):
        a = run(arm, source, theta)
        assert a == run(arm, source, Q(0))
        numerator = Q(0) if arm == "full-active" else 3 * source / (5 if arm == "no-cut" else 4)
        assert a == (numerator, -numerator, Q(1, 7))
    for source, theta, replacement in product(inputs, parameters, replacements):
        first = run("no-cut", source, theta)[0]
        changed = run("no-cut", source, theta, replacement)[0]
        assert first - changed == Q(3, 5) * (1 - theta) * (source - replacement)
        assert run("no-cut", source, Q(1), replacement) == run("no-cut", source, Q(1))
    for source, replacement, target in product(inputs, replacements, parameters):
        if source != replacement:
            theta = 1 - 5 * target / (3 * (source - replacement))
            assert all(run(arm, source, theta) == run(arm, source, Q(0)) for arm in ARMS)
            assert run("no-cut", source, theta)[0] - run("no-cut", source, theta, replacement)[0] == target
    scalar = {arm: str(run(arm, Q(1), Q(0))[0]) for arm in ARMS}
    effect = {str(t): str(run("no-cut", Q(1), t)[0] - run("no-cut", Q(1), t, Q(0))[0])
              for t in (Q(0), Q(1), Q(2))}
    return {"arithmetic": "exact rational", "matched_mask_recipient_counts": True,
            "world_model_arm_vector_checks": len(inputs) * len(parameters) * len(ARMS),
            "fixed_mask_replacement_checks": len(inputs) * len(parameters) * len(replacements),
            "direct_relay_reachable_at_depth_two_only": True,
            "observed_score_at_unit_source": scalar, "undetermined_same_mask_relay_effect": effect}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
