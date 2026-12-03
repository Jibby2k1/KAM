"""Enumerate genuine binary edge tapes independently of the Lean proof."""

from itertools import combinations
import json


def bit(word, index):
    return (word >> index) & 1


def edge_tape(graph, state):
    return sum((bit(state, a) ^ bit(state, b)) << i for i, (a, b) in enumerate(graph))


def separating_cut(n, graph, u, v):
    # Distinct implementation from the edge-tape decoder below.
    vertices = range(n)
    optional = [i for i in vertices if i != u and i != v]
    rosters = ({u, *rest} for k in range(len(optional) + 1) for rest in combinations(optional, k))
    return min(sum((a in side) != (b in side) for a, b in graph) for side in rosters)


def projections(bits):
    if bits == 0:
        yield 0
        return
    last = bits & -bits
    for word in projections(bits ^ last):
        yield word
        yield word | last


def first_ambiguous(graph, n, u, v, removed_count):
    all_edges = (1 << len(graph)) - 1
    target_words = {0: set(), 1: set()}
    for state in range(1 << n):
        target_words[bit(state, u) ^ bit(state, v)].add(edge_tape(graph, state))
    least, checked = len(graph) + 1, 0
    for erased in projections(all_edges):
        if erased.bit_count() > removed_count:
            continue
        live = all_edges ^ erased
        for received in projections(live):
            minimum = [min(((received ^ word) & live).bit_count() for word in target_words[side]) for side in (0, 1)]
            least = min(least, max(minimum))
            checked += 1
    return least, checked


def balanced_graphs():
    # Two K4,4 blocks joined by one degree-preserving edge swap.
    weak = {(q, 8 + k) for q in range(8) for k in range(8) if (q < 4) == (k < 4)}
    weak.difference_update(((0, 8), (4, 12)))
    weak.update(((0, 12), (4, 8)))
    strong = {(q, 8 + ((q + offset) % 8)) for q in range(8) for offset in range(4)}
    cross = [(q, 8 + k) for q in range(8) for k in range(8) if (q < 4) != (k < 4)]
    held = [pair for pair in cross if pair not in weak and pair not in strong]
    assert len(weak) == len(strong) == 32 and len(held) > 0
    assert all(sum(node in edge for edge in graph) == 4 for graph in (weak, strong) for node in range(16))
    outcomes = {name: sorted({separating_cut(16, graph, *pair) for pair in held})
                for name, graph in (('two_edge_bridge', weak), ('circulant', strong))}
    assert outcomes == {'two_edge_bridge': [2], 'circulant': [4]}
    return {'edges_per_arm': 32, 'degree_every_vertex': 4, 'common_held_cross_pairs': len(held),
            'exact_cut_values': outcomes, 'robust_to_one_flip': {'two_edge_bridge': False, 'circulant': True}}


def main():
    edges = list(combinations(range(4), 2))
    checks, words = 0, 0
    for mask in projections((1 << len(edges)) - 1):
        graph = [edge for i, edge in enumerate(edges) if bit(mask, i)]
        for u, v in edges:
            cut = separating_cut(4, graph, u, v)
            for s in range(3):
                ambiguous, checked = first_ambiguous(graph, 4, u, v, s)
                assert ambiguous == (max(0, cut - s) + 1) // 2
                checks += 1
                words += checked
    print(json.dumps({'exact_graph_pair_erasure_checks': checks, 'received_tapes_enumerated': words,
                      'same_degree_contrast': balanced_graphs(), 'generated_only': True}, sort_keys=True))


if __name__ == '__main__':
    main()
