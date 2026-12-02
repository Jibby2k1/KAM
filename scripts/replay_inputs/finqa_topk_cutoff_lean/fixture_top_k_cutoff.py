"""Independent finite enumeration of stable retrieval and deletion sufficiency."""
from collections import Counter
from itertools import combinations, product
import json


def subsets(rows):
    return (frozenset(group) for size in range(len(rows) + 1) for group in combinations(rows, size))


def census():
    checked, tied, cases = Counter(), Counter(), Counter()
    for n in range(1, 7):
        rows = tuple(range(n))
        pool = frozenset(rows)
        budgets = range(n + 2) if n <= 5 else (3,)
        for score in product((-1, 0, 1), repeat=n):
            ranked = sorted(rows, key=score.__getitem__, reverse=True)  # Python stable on supplied ordinal order.
            at = {row: position for position, row in enumerate(ranked)}
            for support in subsets(rows):
                if not support:
                    for k in budgets:
                        assert support <= set(ranked[:k])
                        checked["empty_support_budget_cases"] += 1
                    continue
                worst = max(support, key=at.__getitem__)
                nonrequired = pool - support
                before = frozenset(ranked[:at[worst]]) - support
                assert at[worst] + 1 == len(support) + len(before)
                other_rank = [row for row in ranked if row in nonrequired]
                for rival in subsets(sorted(nonrequired)):
                    # Direct list deletions independently realize the two control pools.
                    by_rival = [row for row in ranked if row in support or row in rival]
                    by_bg = [row for row in ranked if row not in rival]
                    counts = (len(before & rival), len(before - rival))
                    assert sum(counts) == len(before)
                    for k in budgets:
                        checked["nonempty_support_role_budget_cases"] += 1
                        full = support <= set(ranked[:k])
                        fits = len(support) <= k
                        assert full == (fits and len(before) <= k - len(support))
                        if not fits:
                            cases["support_over_budget"] += 1
                            continue
                        slack = k - len(support)
                        if slack < len(other_rank):
                            bar = other_rank[slack]
                            assert full == (at[worst] < at[bar])
                            if score[worst] == score[bar]:
                                tied["complete_by_ordinal" if full else "blocked_by_ordinal"] += 1
                        fail_r = not support <= set(by_rival[:k])
                        fail_bg = not support <= set(by_bg[:k])
                        assert (fail_r, fail_bg) == (slack < counts[0], slack < counts[1])
                        if full:
                            assert not fail_r and not fail_bg
                            cases["complete"] += 1
                        else:
                            code = {
                                (False, False): "both_required_to_obstruct",
                                (True, False): "rival_alone_obstructs",
                                (False, True): "background_alone_obstructs",
                                (True, True): "each_role_alone_obstructs",
                            }
                            cases[code[fail_r, fail_bg]] += 1
    assert set(cases) == {"support_over_budget", "complete", "rival_alone_obstructs",
                          "background_alone_obstructs", "each_role_alone_obstructs",
                          "both_required_to_obstruct"}
    assert sum(cases.values()) == checked["nonempty_support_role_budget_cases"]
    return {"cases": dict(checked), "six_outcomes": dict(cases), "raw_cutoff_score_ties": dict(tied)}


def witness():
    expected = set(range(6))
    originals = ((3, 4, 0, 1, 2, 5), (4, 3, 0, 1, 2, 5))
    updates = ((1, 0, 2, 3, 4, 5), (0, 1, 2, 3, 4, 5))

    def outcome(assignments):
        per_query = []
        for query, position in enumerate(assignments):
            assert set(position) == expected
            ranked = sorted(expected, key=position.__getitem__)
            per_query.append((query in ranked[:3], position[query] < position[1 - query]))
        return dict(both_complete=all(x for x, _ in per_query),
                    both_exclusive_strict=all(y for _, y in per_query))

    before, after = outcome(originals), outcome(updates)
    assert before == {"both_complete": False, "both_exclusive_strict": True}
    assert after == {"both_complete": True, "both_exclusive_strict": False}
    return {"before": before, "after": after, "same_six_unmodified_candidate_ids": True,
            "strict_order_all_four_inputs": True}


if __name__ == "__main__":
    print(json.dumps({"study": "kam-finqa-e427-top-k-cutoff-lean-v1", "generated_only": True,
                      "enumeration": census(), "tradeoff_witness": witness()},
                     sort_keys=True, indent=2))
