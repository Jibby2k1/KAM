"""Rational finite graph and bilinear checks, independent of Lean's path proofs."""
from fractions import Fraction as F
from itertools import permutations, product
from json import dumps


def relaxed_potential(n, edges, margin):
    """Compute maximum weight of walks of at most each length, from any vertex."""
    last = [F(0)] * n
    for _ in range(n):
        next_values = list(last)
        for lo, hi, raw in edges:
            next_values[hi] = max(next_values[hi], last[lo] + margin - raw)
        if next_values == last:
            assert all(raw + last[hi] - last[lo] >= margin for lo, hi, raw in edges)
            return tuple(last)
        last = next_values
    return None


def simple_cycle_means(n, edges):
    """Independent exact enumeration over vertex cycles and every parallel edge combination."""
    route = {}
    for lo, hi, raw in edges:
        route.setdefault((lo, hi), []).append(raw)
    for width in range(1, n+1):
        for vertices in permutations(range(n),width):
            if vertices[0] != min(vertices):
                continue
            cycle = tuple(zip(vertices, vertices[1:] + vertices[:1]))
            if all(arc in route for arc in cycle):
                for weights in product(*(route[arc] for arc in cycle)):
                    yield F(sum(weights),width)


def best_cycle_floor(n, edges):
    return min(simple_cycle_means(n,edges), default=None)


def exhaustive():
    n = 3
    arcs = [(i,j) for i in range(n) for j in range(n) if i != j]
    totals = {"positive_cycle_violations":0,"feasible":0,"exact_floor_boundaries":0,"acyclic":0}
    for states in product((None,-1,0,1), repeat=len(arcs)):
        edges = [(i,j,v) for (i,j),v in zip(arcs,states) if v is not None]
        floor = best_cycle_floor(n,edges)
        totals["acyclic"] += floor is None
        for m in (F(-1,2),F(0),F(1,2)):
            predicted = floor is None or m <= floor
            seen = relaxed_potential(n,edges,m)
            assert (seen is not None) == predicted
            totals["exact_floor_boundaries"] += floor == m
            totals["feasible" if predicted else "positive_cycle_violations"] += 1
        if floor is not None:
            assert relaxed_potential(n,edges,floor) is not None
            assert relaxed_potential(n,edges,floor + F(1,17)) is None
    return totals


def explicit():
    bad_a = [(1,0,F(-1)), (0,1,F(2))]
    bad_b = [(1,0,F(2)), (0,1,F(-1))]
    assert best_cycle_floor(2,bad_a) == best_cycle_floor(2,bad_b) == F(1,2)
    assert best_cycle_floor(2,bad_a+bad_b) == -1
    assert relaxed_potential(2,bad_a,F(1,2)) is not None
    assert relaxed_potential(2,bad_b,F(1,2)) is not None
    assert relaxed_potential(2,bad_a+bad_b,0) is None
    compatible = bad_a + [(1,0,F(-1,2)), (0,1,F(2))]
    assert relaxed_potential(2,compatible,F(1,2)) == (F(3,2), F(0))
    assert relaxed_potential(1,[(0,0,F(-1,3))],F(0)) is None  # An obstructing self loop.
    assert relaxed_potential(2,[(0,1,F(-2)),(0,1,F(3))],F(2)) == (F(0),F(4))
    # The contradictory twins themselves are one-dimensional dot fields.
    q = [(-1,-2),(2,1)]
    k = [1,0]
    assert [(x*k[0]-x*k[1],y*k[1]-y*k[0]) for x,y in q]==[(-1,2),(2,-1)]

    W = [[F(2,3),F(-5,7)],[F(2,5),F(7,17)]]
    q1,q2,ka,kb = (F(2,3),F(0)),(F(1,7),F(-9,17)),(F(-3,11),F(1)),(F(1,4),F(3))
    def score(q,k):
        return sum(W[i][j] * q[i] * k[j] for i,j in product(range(2),repeat=2))
    pooled = score(q1,ka)-score(q1,kb)-score(q2,ka)+score(q2,kb)
    lifted = sum(W[i][j]*(q1[i]-q2[i])*(ka[j]-kb[j]) for i,j in product(range(2),repeat=2))
    assert pooled == lifted
    return str(lifted)


def main():
    print(dumps({"study":"kam-e456-exact-generated-shared-bias-graphs-v1","directed_graphs":4096,
      "registered_margin_probes_per_graph":3,"exhaustive":exhaustive(),"separate_twin_margin":"1/2",
      "contradictory_global_best_margin":"-1","compatible_global_best_margin":"1/2",
      "exact_rational_tensor_lift":explicit()},sort_keys=True,separators=(',',':')))


if __name__=='__main__':
    main()
