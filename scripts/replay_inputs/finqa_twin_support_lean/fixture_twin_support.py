"""Brute finite checks for shared evidence support and a tie-free ranking."""
from itertools import combinations, permutations, product
import json


def all_subsets(values):
    return [frozenset(c) for k in range(len(values)+1) for c in combinations(values, k)]


def exclusive_win(order, A, B):
    scores = {score: item for item, score in enumerate(order)}
    return all(scores[a] > scores[b] for a, b in product(A-B, B-A))


def main():
    twins = capacities = fitting_caps = crossing = 0
    for n in range(6):
        inventory = tuple(range(n))
        subsets = all_subsets(inventory)
        distinct_orders = tuple(permutations(inventory))
        for A, B in product(subsets, repeat=2):
            both = any(exclusive_win(order, A, B) and exclusive_win(order, B, A)
                       for order in distinct_orders)
            assert both == (A <= B or B <= A)
            crossing += bool(A-B and B-A)
            twins += 1
            assert len(A | B) == len(A) + len(B - A)
            for k in range(n+2):
                brute = [T for T in subsets if len(T)==k and A <= T and B <= T]
                assert bool(brute) == (len(A | B) <= k <= n)
                if brute:
                    # Exercise a supplied fixed ordinal, using reverse inventory order.
                    T = brute[0]
                    ordinal = {atom: (n-i-1) for i, atom in enumerate(inventory)}
                    scores = {atom: ordinal[atom] + (n if atom in T else 0) for atom in inventory}
                    assert len(set(scores.values())) == n
                    assert frozenset(sorted(inventory, key=scores.get, reverse=True)[:k]) == T
                    fitting_caps += 1
                capacities += 1
    print(json.dumps({
        "fixed_inventory_sizes": list(range(6)),
        "ordered_support_set_pairs": twins,
        "pairs_with_both_exclusive_sides": crossing,
        "exhaustive_shared_top_k_capacities": capacities,
        "realized_tie_free_shared_lists": fitting_caps,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
