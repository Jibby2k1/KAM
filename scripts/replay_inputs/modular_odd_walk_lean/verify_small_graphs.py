"""Exhaustive generated graph fixtures, independent of the Lean walk induction."""
from collections import deque
from fractions import Fraction
from itertools import combinations, product
import json


def subsets(options):
    for mask in range(1 << len(options)):
        yield tuple(edge for slot, edge in enumerate(options) if mask & (1 << slot))


def adjacency(n, arcs):
    rows = [[] for _ in range(n)]
    for a, b in arcs:
        rows[a].append(b)
    return rows


def distances(adj, root):
    found = {root: 0}
    pending = deque([root])
    while pending:
        a = pending.popleft()
        for b in adj[a]:
            if b not in found:
                found[b] = found[a] + 1
                pending.append(b)
    return found


def odd_closed_walk(adj, root):
    """Breadth-first search in the vertex/parity product, with a checked witness."""
    source, goal = (root, 0), (root, 1)
    pending = deque([source])
    parent = {source: None}
    while pending and goal not in parent:
        a, p = current = pending.popleft()
        for b in adj[a]:
            reached = (b, 1 - p)
            if reached not in parent:
                parent[reached] = current
                pending.append(reached)
    if goal not in parent:
        return None
    walk, state = [], goal
    while state is not None:
        walk.append(state[0])
        state = parent[state]
    walk.reverse()
    assert walk[0] == walk[-1] == root and (len(walk) - 1) % 2 == 1
    assert all(b in adj[a] for a, b in zip(walk, walk[1:]))
    return walk


def components(adj):
    available = set(range(len(adj)))
    blocks = []
    while available:
        vertices = set(distances(adj, min(available)))
        assert vertices <= available
        available -= vertices
        blocks.append(vertices)
    return blocks


def colorings(vertices, edges):
    """Try every possible two-coloring, independently of parity reachability."""
    order = sorted(vertices)
    for colors in product((0, 1), repeat=len(order)):
        mapping = dict(zip(order, colors, strict=True))
        if all(mapping[a] != mapping[b] for a, b in edges if a in vertices and b in vertices):
            yield mapping


def add_matrix(n, edges):
    rows = []
    for a, b in edges:
        row = [0] * n
        row[a] += 1
        row[b] += 1
        rows.append(row)
    return rows


def rank(n, rows, prime=None):
    """Gauss elimination over Q or a prime field, on signless incidence rows."""
    work = [[Fraction(v) if prime is None else v % prime for v in row] for row in rows]
    k = 0
    for col in range(n):
        pivot_row = next((i for i in range(k, len(work)) if work[i][col]), None)
        if pivot_row is None:
            continue
        work[pivot_row], work[k] = work[k], work[pivot_row]
        pivot = work[k][col]
        for i in range(k + 1, len(work)):
            value = work[i][col]
            if not value:
                continue
            ratio = value / pivot if prime is None else value * pow(pivot, -1, prime) % prime
            for j in range(col, n):
                reduced = work[i][j] - ratio * work[k][j]
                work[i][j] = reduced if prime is None else reduced % prime
        k += 1
    return k


def add_stats(counter, name, count):
    counter[name] = counter.get(name, 0) + count


def error_fixture(arcs, adj, certs, stats):
    n = len(adj)
    pairs = [(a, b, d, -1 if d % 2 else 1) for a in range(n) for b, d in distances(adj, a).items()]
    anchored = [(a, L, list(distances(adj, a).items())) for a, L in certs.items()]
    for deviation in product((-1, 0, 1), repeat=n):
        eps = max((abs(deviation[a] + deviation[b]) for a, b in arcs), default=0)
        for a, b, d, sign in pairs:
            assert abs(deviation[a] - sign * deviation[b]) <= d * eps
        for a, length, reachable in anchored:
            assert 2 * abs(deviation[a]) <= length * eps
            for b, d in reachable:
                if eps == 0:
                    assert deviation[b] == 0
                assert 2 * abs(deviation[b]) <= (length + 2 * d) * eps
    n_cases = 3**n
    add_stats(stats, "exact_integer_deviation_vectors", n_cases)
    add_stats(stats, "alternating_path_bounds", n_cases * len(pairs))
    add_stats(stats, "odd_anchor_bounds", n_cases * len(anchored))
    add_stats(stats, "odd_anchor_plus_path_bounds", n_cases * sum(len(reachable) for _, _, reachable in anchored))


def undirected():
    stats = {"counts_by_vertices": {}}
    for n in range(1, 6):
        count = 0
        for edges in subsets(tuple(combinations(range(n), 2))):
            count += 1
            arcs = edges + tuple((b, a) for a, b in edges)
            adj = adjacency(n, arcs)
            blocks = components(adj)
            certs = {}
            bipartite_components = 0
            for v in range(n):
                witness = odd_closed_walk(adj, v)
                if witness is not None:
                    certs[v] = len(witness) - 1
            for block in blocks:
                color = next(colorings(block, edges), None)
                assert all((u in certs) == (color is None) for u in block)
                if color is not None:
                    bipartite_components += 1
                    signs = [0 if i not in block else (1 if color[i] else -1) for i in range(n)]
                    assert any(signs) and all(signs[a] + signs[b] == 0 for a, b in edges)
                    add_stats(stats, "nontrivial_component_gauge_witnesses", 1)
            rows = add_matrix(n, edges)
            predicted = n - bipartite_components
            assert rank(n, rows) == rank(n, rows, 3) == rank(n, rows, 5) == predicted
            assert rank(n, rows, 2) == n - len(blocks)
            if len(blocks) == 1:
                add_stats(stats, "connected", 1)
                add_stats(stats, "connected_odd_anchored_full_rank", int(predicted == n))
            add_stats(stats, "certified_odd_closed_walk_roots", len(certs))
            error_fixture(arcs, adj, certs, stats)
        stats["counts_by_vertices"][str(n)] = count
    assert sum(stats["counts_by_vertices"].values()) == 1099
    return stats


def directed():
    stats = {}
    n = 3
    arcs = tuple((i, j) for i, j in product(range(n), repeat=2) if i != j)
    for edges in subsets(arcs):
        adj = adjacency(n, edges)
        roots = {a: len(walk) - 1 for a in range(n)
                 if (walk := odd_closed_walk(adj, a)) is not None}
        if roots:
            assert next(colorings(set(range(n)), edges), None) is None
            add_stats(stats, "graphs_with_directed_odd_closed_walk", 1)
        elif next(colorings(set(range(n)), edges), None) is None:
            # A DAG can have a full-rank signless incidence matrix after
            # forgetting orientation, yet lack a directed-odd certificate.
            assert rank(n, add_matrix(n, edges)) == n
            add_stats(stats, "nonbipartite_without_directed_odd_certificate", 1)
        error_fixture(edges, adj, roots, stats)
        add_stats(stats, "graphs", 1)
    assert stats["graphs"] == 64 and stats["nonbipartite_without_directed_odd_certificate"] > 0
    return stats


def sharp_cases():
    count = 0
    for length, d, eps in product((3, 5, 7, 9), range(8), (Fraction(1), Fraction(1, 7), Fraction(13, 4))):
        start = eps * length / 2
        delta = [start]
        for i in range(length):
            delta.append((eps if i % 2 == 0 else -eps) - delta[-1])
        assert delta.pop() == start
        edges = [(i, (i + 1) % length) for i in range(length)]
        endpoint = 0
        for _ in range(d):
            last = delta[endpoint]
            fresh = -last - (eps if last > 0 else -eps)
            delta.append(fresh)
            edges.append((endpoint, len(delta) - 1))
            endpoint = len(delta) - 1
        assert all(a != b and abs(delta[a] + delta[b]) == eps for a, b in edges)
        assert abs(delta[0]) == length * eps / 2
        assert abs(delta[endpoint]) == length * eps / 2 + d * eps
        count += 1
    triangle = [(0, 1), (1, 2), (2, 0)]
    for modulus, shift in ((2, 1), (6, 3)):
        assert shift % modulus != 0
        assert all((shift + shift) % modulus == 0 for _ in triangle)
    return {"exact_rational_odd_cycle_plus_tail_saturations": count,
            "nontrivial_constant_shift_on_triangle_mod_2_and_mod_6": True}


if __name__ == "__main__":
    print(json.dumps({"study": "E062", "generated_only": True,
        "undirected_loopless_all_graphs_through_five_vertices": undirected(),
        "directed_loopless_all_graphs_on_three_vertices": directed(),
        "sharp_controls_and_characteristic_limits": sharp_cases()}, indent=2, sort_keys=True))
