"""Independent exhaustive checks of finite host/query decoding contracts."""
from collections import defaultdict
from itertools import combinations, permutations, product
from math import comb, factorial, perm
import json


def inputs(states, traces):
    observations = defaultdict(dict)
    expected = {}
    for state in states:
        for host, query, out in traces(state):
            assert (state, host, query) not in expected
            expected[state, host, query] = out
            observations[host, query][state] = out
    return expected, observations


def edges(observations):
    return {frozenset((a, b)) for members in observations.values()
            for a, b in combinations(members, 2) if members[a] != members[b]}


def decoder(expected, color):
    table = {}
    for (state, host, query), out in expected.items():
        key = color[state], host, query
        if key in table and table[key] != out:
            return None
        table[key] = out
    return table


def checking_colors(states, test, conflicts, colors):
    passed = 0
    for digits in product(range(colors), repeat=len(states)):
        color = dict(zip(states, digits))
        valid = all(len({color[v] for v in e}) == 2 for e in conflicts)
        decoded = decoder(test, color)
        assert valid == (decoded is not None)
        if decoded is not None:
            assert all(decoded[color[x], h, q] == y for (x, h, q), y in test.items())
        passed += valid
    return passed


def roster_case(n, k):
    states = tuple(permutations(range(n), k))
    capacity = factorial(k)
    visible, host = inputs(states, lambda s: ((tuple(sorted(s)), q, value) for q, value in enumerate(s)))
    hidden, none = inputs(states, lambda s: ((None, q, value) for q, value in enumerate(s)))
    vp, hp = edges(host), edges(none)
    assert len(states) == perm(n, k)
    assert len(vp) == comb(n, k) * comb(capacity, 2)
    assert len(hp) == comb(len(states), 2)
    relative = {s: tuple(sorted(s).index(value) for value in s) for s in states}
    identity = {s: s for s in states}
    assert len(set(relative.values())) == capacity
    if k:
        assert all(h[relative[s][q]] == y for (s, h, q), y in visible.items())
    assert decoder(visible, relative) is not None and decoder(hidden, identity) is not None
    a_roster = states[0]
    clique = [s for s in states if set(s) == set(a_roster)]
    assert len(clique) == capacity and all(frozenset(pair) in vp for pair in combinations(clique, 2))
    assert all(frozenset(p) in hp for p in combinations(states, 2))
    if k == 2:
        bit = {s: s[0] > s[1] for s in states}
        for (s, h, q), y in visible.items():
            assert h[q ^ bit[s]] == y
    return {'code_count': n, 'slots': k, 'ordered_states': len(states),
            'visible_message_minimum': capacity, 'hidden_message_minimum': len(states),
            'visible_edges':len(vp), 'hidden_edges':len(hp)}


def main():
    states = tuple(permutations(range(3), 2))
    obs, host = inputs(states, lambda s: ((tuple(sorted(s)), q, value) for q, value in enumerate(s)))
    vp = edges(host)
    assert checking_colors(states, obs, vp, 1) == 0
    assert checking_colors(states, obs, vp, 2) == 8
    assert checking_colors(states, obs, vp, 3) == 216

    states = tuple(range(5))
    test, observation = inputs(states, lambda s: ((h, 0, s) for h in (s, (s - 1) % 5)))
    assert max(map(len, observation.values())) == 2
    cp = edges(observation)
    assert len(cp) == 5 and checking_colors(states, test, cp, 2) == 0
    assert checking_colors(states, test, cp, 3) == 30
    print(json.dumps({'generated_only':True, 'pair_colorings_checked': 1 + 2**6 + 3**6,
                      'overlapping_host_colorings_checked':2**5+3**5,
                      'overlapping_host_max_local_fiber':2, 'overlapping_host_minimum':3,
                      'rosters':[roster_case(n,k) for n,k in ((2,0),(3,1),(2,2),(3,2),(4,2),(4,3),(5,3))]},
                     sort_keys=True, separators=(',',':')))


if __name__ == '__main__':
    main()
