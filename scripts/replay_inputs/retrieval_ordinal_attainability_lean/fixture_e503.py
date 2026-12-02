"""Exact arithmetic and independent strict-order interleaving replay for E503."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def strictly_wins(first, second, left, right):
    return all(first[a]-second[a] > first[b]-second[b] for a, b in product(left, right))


def has_forbidden(r1, r2, left, right):
    return any(r1[a] <= r1[b] and r2[b] <= r2[a] for a, b in product(left,right))


def prefix_construction(r1,r2,right,highest):
    first = tuple(F(rank+1) for rank in r1)
    levels = []
    for j in range(highest+1):
        envelope = max([0]+[r1[b]+1 for b in right if r2[b] <= j])
        levels.append(F(envelope)+F(j+1,highest+2))
    assert all(a < b for a,b in zip(levels,levels[1:]))
    return first, tuple(levels[j] for j in r2)


def level_interleavings(rank1_count,rank2_count):
    choices = tuple(range(rank1_count+rank2_count))
    orders = []
    for by_first in combinations(choices,rank1_count):
        used = set(by_first)
        by_second = tuple(x for x in choices if x not in used)
        orders.append((by_first,by_second))
    return orders


def brute_zero_separator(r1,r2,left,right,orders):
    # Enumerate every interleaving of the two strictly ordered rank chains.
    # A strict zero separator can perturb any cross-row equality outside the registered sides.
    return any(all(f[r1[a]] > g[r2[a]] for a in left) and all(f[r1[b]] < g[r2[b]] for b in right)
               for f,g in orders)


def check(r1,r2,left,right,rank2_max,orders):
    bad = has_forbidden(r1,r2,left,right)
    first,second = prefix_construction(r1,r2,right,rank2_max)
    for ranks, scores in ((r1,first),(r2,second)):
        for a,b in product(range(len(ranks)),repeat=2):
            assert (scores[a] < scores[b]) == (ranks[a] < ranks[b])
            assert (scores[a] == scores[b]) == (ranks[a] == ranks[b])
            assert (scores[a] > scores[b] or scores[a] == scores[b] and a < b) == (
                ranks[a] > ranks[b] or ranks[a] == ranks[b] and a < b)
    assert brute_zero_separator(r1,r2,left,right,orders) == (not bad)
    assert strictly_wins(first,second,left,right) == (not bad)
    if not bad:
        assert all(first[a] > second[a] for a in left) and all(first[b] < second[b] for b in right)
    return not bad


def enumerate_cases():
    full_count, full_possible = 0,0
    ranks = tuple(product(range(3),repeat=4))
    orders = level_interleavings(3,3)
    for r1,r2 in product(ranks,repeat=2):
        full_possible += check(r1,r2,(0,1),(2,3),2,orders)
        full_count += 1

    broad_count, broad_possible = 0,0
    ranks = tuple(product(range(2),repeat=3))
    all_sides = [keys for n in range(4) for keys in combinations(range(3),n)]
    orders = level_interleavings(2,2)
    for r1,r2,left,right in product(ranks,ranks,all_sides,all_sides):
        broad_possible += check(r1,r2,left,right,1,orders)
        broad_count += 1

    # Unused levels, a first-row tie, and a neutral key hold their original comparison structure.
    sparse1, sparse2 = (4,4,2,0,2),(4,2,2,0,4)
    assert check(sparse1,sparse2,(0,1),(2,3),4,level_interleavings(5,5))
    assert not check((0,),(0,),(0,),(0,),0,level_interleavings(1,1))
    return full_count,full_possible,broad_count,broad_possible


def rival():
    old1,old2 = (F(1),F(-2),F(0)),(F(2),F(-1),F(0))
    new1 = (F(3),F(-1,2),F(0))
    assert not strictly_wins(old1,old2,(0,1),(2,))
    assert strictly_wins(new1,old2,(0,1),(2,))

    def ranks(values):
        ordered = sorted(set(values))
        return tuple(ordered.index(val) for val in values)

    assert ranks(old1) == ranks(new1) == ranks(old2) == (2,0,1)
    first_bound = (old2[0]-old2[2])/(old1[0]-old1[2])
    second_bound = (old2[1]-old2[2])/(old1[1]-old1[2])
    assert first_bound == 2 and second_bound == F(1,2) and first_bound > second_bound
    s1,s2 = prefix_construction(ranks(old1),ranks(old2),(2,),2)
    gaps = [s1[i]-s2[i] for i in range(3)]
    assert gaps == [F(1,4),F(3,4),F(-1,2)]
    return {"linear_lower_cutoff_strict":str(first_bound), "linear_upper_cutoff_strict":str(second_bound),
        "explicit_constructed_signed_differences":list(map(str,gaps)),
        "same_row_order_explicit_rescue":True}


if __name__ == "__main__":
    full, possible, broad, broad_possible = enumerate_cases()
    receipt = {"study":"e503-independent-ordinal-interleaving-fixture-v1","complete_two_by_two_rank_patterns":full,
               "complete_two_by_two_feasible":possible,"empty_overlap_or_disjoint_role_patterns":broad,
               "empty_overlap_or_disjoint_feasible":broad_possible,"special_unused_and_single_rank_replays":2,
               "shared_rival":rival()}
    print(json.dumps(receipt,sort_keys=True,separators=(",",":")))
