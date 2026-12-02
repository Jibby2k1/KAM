"""Count the prospective readout roles from public rounds 0–8. No wires are materialized."""
from collections import Counter
from hashlib import sha256
import json
from math import sqrt


SOURCE_SALT = "kam-e322-alias-v1/"
PUBLIC_ROUNDS = {"probe_fit": tuple(range(0, 5)), "calibration": (5, 6), "final_literal": (7, 8)}
BATCH = 64
CONTEXTS = {"probe_fit": 12, "calibration": 12, "final_literal": 24}
SEEDS = {"probe_fit": 377031, "calibration": 377047, "final_literal": 377059, "gloss_surface": 377071}
BITS = (5, 11, 17, 23, 29, 35)
STRESS_GLOSS_FUTURE = (36, 37, 38, 39, 40, 41, 42, 43)


def domain_roles():
    permutation = sorted(range(12), key=lambda i: sha256(f"{SOURCE_SALT}{i}".encode()).digest())

    def one_round(r):
        assert 0 <= r <= 8
        slots = [(11, r), *[((r + offset) % 11, (r - offset) % 11) for offset in range(1, 6)]]
        edges = tuple(tuple(sorted((permutation[u], permutation[v]))) for u, v in slots)
        assert len(edges) == 6 and len({i for pair in edges for i in pair}) == 12
        return edges

    roles = {role: tuple(edge for r in rounds for edge in one_round(r)) for role, rounds in PUBLIC_ROUNDS.items()}
    assert len({edge for group in roles.values() for edge in group}) == 54
    assert set().union(*map(set, PUBLIC_ROUNDS.values())) == set(range(9))
    return roles


def placements(count):
    assert count in {12, 24}
    pairs = [(first, (first + offset) % 6) for offset in (1, 3) * (count // 12)
             for first in range(6)]
    assert len(pairs) == count
    for axis in (0, 1):
        assert Counter(pair[axis] for pair in pairs) == dict.fromkeys(range(6), count // 6)
    return pairs


def sha(value):
    return sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def main():
    roles = domain_roles()
    out = {}
    geometry = {}
    for role, edges in roles.items():
        n = CONTEXTS[role]
        counts = Counter(x for edge in edges for x in edge)
        assert counts == dict.fromkeys(range(12), len(PUBLIC_ROUNDS[role]))
        layout_counts = Counter(placements(n))
        geometry[role] = {pair: value / n for pair, value in layout_counts.items()}
        rows = 16 * len(edges) * n
        assert rows % BATCH == 0
        out[role] = {"public_rounds": PUBLIC_ROUNDS[role], "pair_commitment": sha(edges),
                     "unordered_pair_count": len(edges), "per_alias_degree": len(PUBLIC_ROUNDS[role]),
                     "base_context_count": len(edges)*n, "would_be_wire_rows": rows, "B64": rows//BATCH}
    assert geometry["probe_fit"] == geometry["calibration"] == geometry["final_literal"]
    assert (max(BITS), min(STRESS_GLOSS_FUTURE), max(STRESS_GLOSS_FUTURE)) == (35, 36, 43)

    score_rows = [out[name]["B64"] for name in ("probe_fit", "calibration", "final_literal")]
    gloss_b64_two_forms = 12 * 12 * 16 * 2 // BATCH
    assert score_rows == [90, 36, 72] and gloss_b64_two_forms == 72
    maximum = score_rows[0] + 3 * score_rows[1] + 5 * score_rows[2] + gloss_b64_two_forms
    assert maximum == 630
    # Two exact feature classes, one collision and one readable witness.
    groups = ((0, 3, 1, 0, 0, 0), (0, 1, 5, 0, 0, 0))
    cap = sum(max(group) for group in groups) / sum(map(sum, groups))
    assert cap == 0.8
    result = {"study": "kam-e377-prospective-only-abstract-source-census", "roles": out,
              "planned_seeds": SEEDS, "public_rounds_evaluated": list(range(9)),
              "old_held_rounds_evaluated": False, "any_wire_materialized": False,
              "native_rows_or_checkpoint_opened": False, "same_relative_slot_distribution": True,
              "both_gloss_forms_B64": gloss_b64_two_forms, "per_checkpoint_all_branch_B64_max": maximum,
              "typed_collision_finite_fixture_bound": cap}
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
