"""Generated equal-degree paired retrieval and exact connectivity controls."""

from argparse import ArgumentParser
from collections import Counter, deque
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np


STUDY = "kam-generated-paired-connectivity-e524-v1"
SEEDS = (524013, 524031, 524043, 524057, 524069, 524083, 524097, 524107, 524119, 524133, 524149, 524161)
AGES = (0, 50, 200, 800, 2000)
N = 16
RIDGE = 2. ** -7
LEARNING_RATE = .04
BETA1, BETA2, EPS = .9, .999, 1e-8
CONDITIONS = ("disconnected", "connected")
HELD = ("within", "cross")
BOOTSTRAP_SEED = 524091
BOOTSTRAP_DRAWS = 8192


def need(condition, reason):
    if not condition:
        raise ValueError("e524-" + reason)


@dataclass(frozen=True)
class Geometry:
    n: int
    disconnected: tuple
    connected: tuple
    held: dict

    def graph(self, name):
        return getattr(self, name)


def make_geometry(n=N):
    need(n >= 4 and n % 2 == 0, "even-geometry-with-two-nontrivial-components")
    half = n // 2
    diagonal = {(i, i) for i in range(n)}
    successors = {(i, (i // half) * half + ((i + 1) % half)) for i in range(n)}
    join = {(half - 1, half), (n - 1, 0)}
    cut = {(half - 1, 0), (n - 1, half)}
    d = diagonal | successors
    c = (d - cut) | join
    remaining = {(i, j) for i in range(n) for j in range(n)} - (d | c)
    within = {edge for edge in remaining if edge[0] // half == edge[1] // half}
    cross = remaining - within
    for graph in (d, c):
        need(len(graph) == 2 * n, "identical-observed-row-count")
        for role in (0, 1):
            need(Counter(e[role] for e in graph) == {i: 2 for i in range(n)}, "matched-axis-degree")
    geometry = Geometry(n, tuple(sorted(d)), tuple(sorted(c)),
                        {"within": tuple(sorted(within)), "cross": tuple(sorted(cross))})
    nu = np.ones(2 * n, dtype=np.int8)
    need(propagate(n, geometry.disconnected, nu)[1] == 2 and
         propagate(n, geometry.connected, nu)[1] == 1, "verified-distinct-observed-connectivity")
    need(d - c == cut and c - d == join and not (within | cross) & (d | c), "exact-swap-and-common-held-complement")
    if n == N:
        need((len(within), len(cross)) == (96, 126), "frozen-held-counts")
    return geometry


def rows(edges):
    pair_array = np.asarray(edges, dtype=np.int64)
    need(pair_array.ndim == 2 and pair_array.shape[1] == 2, "edge-coordinate-shape")
    return pair_array[:, 0], pair_array[:, 1]


def labels(edges, query_sign, key_sign):
    left, right = rows(edges)
    return query_sign[left] * key_sign[right]


def propagate(n, edges, observed):
    """Exact graph oracle. Unknown relative gauges remain zero."""
    links = [[] for _ in range(2 * n)]
    for (a, key), label in zip(edges, observed, strict=True):
        b = n + key
        s = int(label)
        need(s in (-1, 1) and 0 <= a < n and n <= b < 2 * n, "signed-bipartite-edge")
        links[a].append((b, s))
        links[b].append((a, s))
    sign = np.zeros(2 * n, dtype=np.int8)
    component = np.full(2 * n, -1, dtype=np.int64)
    group = 0
    for root in range(2 * n):
        if component[root] != -1:
            continue
        sign[root], component[root] = 1, group
        queue = deque([root])
        while queue:
            current = queue.popleft()
            for other, label in links[current]:
                implied = int(sign[current]) * label
                if component[other] == -1:
                    sign[other], component[other] = implied, group
                    queue.append(other)
                else:
                    need(component[other] == group and sign[other] == implied, "observed-signed-cycle-consistency")
        group += 1
    identified = component[:n, None] == component[None, n:]
    result = np.where(identified, np.outer(sign[:n], sign[n:]), 0).astype(np.int8)
    left, right = rows(edges)
    need(np.array_equal(result[left, right], observed), "propagation-replays-every-observation")
    return result, group


def teacher(seed, n):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 52401])))
    raw = 2 * rng.integers(0, 2, size=(2, n), dtype=np.int8) - 1
    world = raw.copy()
    world[:, n // 2:] *= -1
    return raw, world


def init_weights(seed, n):
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 52402])))
    return rng.normal(0., .2, size=(2, n))


def observation_audit(n, edges, observed):
    doubled = [(a, b, sign) for (a, b), y in zip(edges, observed, strict=True) for sign in (int(y), -int(y))]
    for side in (0, 1):
        expected = {(i, s): 2 for i in range(n) for s in (-1, 1)}
        need(Counter((row[side], row[2]) for row in doubled) == expected, "per-axis-mirrored-label-and-feature-exposure")
    need(len(doubled) == 4 * n, "equal-mirrored-train-presentation-count")
    return doubled


def linear_ridge(n, edges, y):
    design = np.zeros((n, n), dtype=np.float64)
    left, right = rows(edges)
    need(len(set(edges)) == len(edges), "one-coordinate-one-ridge-case")
    design[left, right] = y / (1. + RIDGE)
    return design


def loss_gradient(state, i, j, y):
    u, v = state
    err = u[i] * v[j] - y
    n, m = len(u), len(err)
    penalty = RIDGE / n
    loss = float(err @ err) / (2. * m) + .5 * penalty * float(np.square(state).sum())
    grad_u = np.bincount(i, weights=err * v[j], minlength=n) / m + penalty * u
    grad_v = np.bincount(j, weights=err * u[i], minlength=n) / m + penalty * v
    return loss, np.stack((grad_u, grad_v))


def fit(initial, edges, y):
    state = initial.copy()
    first = np.zeros_like(state)
    second = np.zeros_like(state)
    i, j = rows(edges)
    saved = {}
    for age in range(AGES[-1] + 1):
        loss, gradient = loss_gradient(state, i, j, y)
        if age in AGES:
            if not np.isfinite(loss) or not np.isfinite(state).all() or not np.isfinite(gradient).all():
                raise ValueError("e524-finite-learned-numerical-state")
            saved[age] = (state.copy(), loss, float(np.linalg.norm(gradient)))
        if age == AGES[-1]:
            break
        first = BETA1 * first + (1. - BETA1) * gradient
        second = BETA2 * second + (1. - BETA2) * np.square(gradient)
        time = age + 1
        state -= LEARNING_RATE * (first / (1. - BETA1 ** time)) / (np.sqrt(second / (1. - BETA2 ** time)) + EPS)
    return saved


def measure(scores, edges, truth):
    i, j = rows(edges)
    sign = np.sign(scores[i, j])
    need(np.isfinite(sign).all() and np.isin(truth, (-1, 1)).all(), "valid-exact-or-numerical-ranking-input")
    wins = sign == truth
    ties = sign == 0
    both = [bool(wins[i == a].all()) for a in sorted(set(i))]
    return {
        "case_count": len(edges), "strict_edge_accuracy": float(wins.mean()),
        "fair_tie_edge_accuracy": float(wins.mean() + .5 * ties.mean()),
        "nonzero_coverage": float((~ties).mean()), "whole_query_accuracy": sum(both) / len(both),
    }


def fit_experiment(geometry):
    train, truth_factors, snapshots, source_digest, fit_digest = {}, {}, {}, sha256(), sha256()
    for seed in SEEDS:
        truth_factors[seed] = teacher(seed, geometry.n)
        start = init_weights(seed, geometry.n)
        source_digest.update(np.asarray([seed], dtype="<i8").tobytes())
        source_digest.update(np.asarray(start, dtype="<f8").tobytes())
        for graph in CONDITIONS:
            observations = geometry.graph(graph)
            for world, (truth_a, truth_b) in enumerate(truth_factors[seed]):
                key = seed, graph, world
                known = labels(observations, truth_a, truth_b)
                expanded = observation_audit(geometry.n, observations, known)
                train[key] = known
                source_digest.update(np.ascontiguousarray(expanded, dtype="<i8").tobytes())
                snapshots[key] = fit(start, observations, known)
                for age in AGES:
                    fit_digest.update(np.ascontiguousarray(snapshots[key][age][0], dtype="<f8").tobytes())
            left, right = (train[seed, graph, w] for w in range(2))
            need(int(np.count_nonzero(left != right)) == (0 if graph == "disconnected" else 2),
                 "paired-teacher-exact-observed-equivalence-or-bridge-flip")
            if graph == "disconnected":
                for age in AGES:
                    first, second = (snapshots[seed, graph, w][age] for w in range(2))
                    need(np.array_equal(first[0], second[0]) and first[1:] == second[1:],
                         "train-equivalent-world-identical-fit-bits")
    return train, truth_factors, snapshots, source_digest.hexdigest(), fit_digest.hexdigest()


def endpoint_report(scores, known, geometry, graph, truth):
    report = {"train": measure(scores, geometry.graph(graph), known)}
    for role in HELD:
        report[role] = measure(scores, geometry.held[role], truth[role])
    return report


def grade_experiment(geometry, trained):
    train, truth_factors, snapshots, _, _ = trained
    report = {}
    for seed in SEEDS:
        true = {w: {role: labels(geometry.held[role], *truth_factors[seed][w]) for role in HELD}
                for w in range(2)}
        need(np.array_equal(true[0]["within"], true[1]["within"]) and
             np.array_equal(true[0]["cross"], -true[1]["cross"]), "held-same-axes-paired-gauge-label-law")
        seed_report = {}
        for graph in CONDITIONS:
            observed = geometry.graph(graph)
            worlds = []
            for w in range(2):
                key = seed, graph, w
                known = train[key]
                oracle, component_count = propagate(geometry.n, observed, known)
                ridge = linear_ridge(geometry.n, observed, known)
                exact_oracle = endpoint_report(oracle, known, geometry, graph, true[w])
                full_ridge = endpoint_report(ridge, known, geometry, graph, true[w])
                need(component_count == (2 if graph == "disconnected" else 1), "known-same-signed-components")
                need(exact_oracle["within"]["strict_edge_accuracy"] == 1. and
                     exact_oracle["cross"]["strict_edge_accuracy"] == (0. if graph == "disconnected" else 1.),
                     "exact-oracle-held-scope")
                need(all(full_ridge[r]["nonzero_coverage"] == 0. for r in HELD), "unobserved-ridge-coordinate-zero")
                learned = {}
                for age in AGES:
                    factor, loss, norm = snapshots[key][age]
                    score = np.outer(*factor)
                    metrics = endpoint_report(score, known, geometry, graph, true[w])
                    if metrics["train"]["strict_edge_accuracy"] == 1.:
                        need(metrics["within"]["strict_edge_accuracy"] == 1. and
                             (graph == "disconnected" or metrics["cross"]["strict_edge_accuracy"] == 1.),
                             "correct_observed_factors_imply_identified_scores")
                    learned[age] = dict(metrics, train_objective=loss, train_gradient_norm=norm)
                worlds.append({"oracle": exact_oracle, "ridge": full_ridge, "learned": learned})
            if graph == "disconnected":
                for age in AGES:
                    a, b = (world["learned"][age]["cross"] for world in worlds)
                    need(abs(a["strict_edge_accuracy"] + b["strict_edge_accuracy"] - a["nonzero_coverage"]) < 1e-13 and
                         abs(a["fair_tie_edge_accuracy"] + b["fair_tie_edge_accuracy"] - 1.) < 1e-13,
                         "strict-coverage-and-fair-chance-exact-on-disconnected-worlds")
            seed_report[graph] = worlds
        report[seed] = seed_report
    return report


def means(std, method, age=None):
    value = lambda x: x[method] if age is None else x[method][age]
    result = {}
    for graph in CONDITIONS:
        outs = [value(w) for seed in SEEDS for w in std[seed][graph]]
        result[graph] = {}
        for role in ("train", *HELD):
            result[graph][role] = {
                "case_count_per_world": outs[0][role]["case_count"],
                **{key: float(np.mean([out[role][key] for out in outs])) for key in
                   ("strict_edge_accuracy", "fair_tie_edge_accuracy", "nonzero_coverage", "whole_query_accuracy")},
            }
        if age is not None:
            for field in ("train_objective", "train_gradient_norm"):
                result[graph][field] = float(np.mean([out[field] for out in outs]))
            result[graph]["seeds_with_perfect_train_signs_in_both_worlds"] = sum(
                all(value(w)["train"]["strict_edge_accuracy"] == 1. for w in std[seed][graph]) for seed in SEEDS)
    return result


def primary(std):
    paired = []
    for seed in SEEDS:
        scores = [float(np.mean([w["learned"][AGES[-1]]["cross"]["strict_edge_accuracy"]
                                for w in std[seed][g]])) for g in CONDITIONS]
        paired.append({"seed": seed, "disconnected": scores[0], "connected": scores[1], "connected_minus_disconnected": scores[1] - scores[0]})
    effect = np.asarray([s["connected_minus_disconnected"] for s in paired], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    sample = rng.integers(0, len(effect), size=(BOOTSTRAP_DRAWS, len(effect)))
    bounds = np.quantile(effect[sample].mean(axis=1), (.025, .975))
    est = float(effect.mean())
    favorable = int(np.count_nonzero(effect > 0))
    return {"metric": "strict_paired_world_pooled_cross_edge_accuracy_at_update_2000",
            "paired_seed_differences": paired, "connected_minus_disconnected": est,
            "paired_seed_equal_tail_95_percentile_interval": bounds.tolist(), "favorable_seeds": favorable,
            "practical_gate_passed": bool(est >= .20 and bounds[0] > 0 and favorable >= 9)}


def run():
    begin = perf_counter()
    geom = make_geometry()
    trained = fit_experiment(geom)
    snapshot_budget = perf_counter() - begin
    graded = grade_experiment(geom, trained)
    zero = all(means(graded, "oracle")["disconnected"]["cross"][k] == v
               for k, v in (("strict_edge_accuracy", 0.), ("nonzero_coverage", 0.), ("fair_tie_edge_accuracy", .5)))
    need(zero, "unknown_cross_oracle_abstains-with-fair-chance")
    return {
        "study": STUDY, "generated_only": True, "numpy": np.__version__,
        "source_commitment_sha256": trained[3], "preheld_snapshots_commitment_sha256": trained[4],
        "axes_per_role": geom.n, "original_axis_degree_each_role_each_graph": 2,
        "lifted_coordinate_row_rank_each_graph": 2 * geom.n, "mirrored_presentations_per_update": 4 * geom.n,
        "observed_components": {"disconnected": 2, "connected": 1},
        "held_disjoint_edges_per_world": {role: len(geom.held[role]) for role in HELD},
        "two_worlds_paired_within_seed": True, "teacher_and_initialization_seed_count": len(SEEDS),
        "all_held_labels_generated_after_fits_sealed": True, "matched_disconnected_fit_bitwise_world_replay": True,
        "ridge": means(graded, "ridge"), "exact_propagation": means(graded, "oracle"),
        "rank_one_age_trajectory": {age: means(graded, "learned", age) for age in AGES},
        "primary": primary(graded), "fit_and_source_seconds": snapshot_budget,
        "whole_generated_application_seconds": perf_counter() - begin,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    a = parser.parse_args()
    with a.output.open("x", encoding="utf-8") as out:
        out.write(json.dumps(run(), sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
