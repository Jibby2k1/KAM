"""Certify local minima near the sealed generated rank-one factor states."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np


PARENT_STAGE = 'b31620284c9fbebeb1e641967bd09c992d47eb9e35b9981f928837510d372957'
PARENT_AGGREGATE = '28f6e7401ee765c44e54592bf6e8c026b1879fceabf51d4e332406ddeca20bf4'
OPTIMUM = Q(255, 32768)
DISPLACEMENT = Q(1, 16)


def exact_state(state):
    return [Q.from_float(float(value)) for value in np.asarray(state).flat]


def objective_geometry(state, edges, labels, penalty):
    n = len(state) // 2
    count = len(edges)
    derivative = [penalty * x for x in state]
    hessian = [{at: penalty} for at in range(2 * n)]
    degree = [0 for _ in state]
    loss = penalty * sum(x * x for x in state) / 2
    for (left, right_zero), sign in zip(edges, labels, strict=True):
        right = n + right_zero
        u, v = state[left], state[right]
        error = u * v - int(sign)
        loss += error * error / (2 * count)
        derivative[left] += error * v / count
        derivative[right] += error * u / count
        hessian[left][left] += v * v / count
        hessian[right][right] += u * u / count
        hessian[left][right] = hessian[right][left] = (2 * u * v - int(sign)) / count
        degree[left] += 1
        degree[right] += 1
    return loss, derivative, hessian, max(degree)


def dense(rows):
    return np.asarray([[float(row.get(j, 0)) for j in range(len(rows))] for row in rows])


def outward_rows(rows):
    return [(row[i] - sum(abs(x) for j, x in enumerate(row) if i != j),
             row[i] + sum(abs(x) for j, x in enumerate(row) if i != j)) for i, row in enumerate(rows)]


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def certify_curvature(hessian):
    _, approximate = np.linalg.eigh(dense(hessian))
    columns = [exact_state(column) for column in approximate.T]
    products = [[sum(weight * col[j] for j, weight in row.items()) for row in hessian] for col in columns]
    gram = [[dot(a, b) for b in columns] for a in columns]
    rotated = [[dot(a, b) for b in products] for a in columns]
    assert all(gram[i][j] == gram[j][i] and rotated[i][j] == rotated[j][i]
               for i in range(len(gram)) for j in range(len(gram)))
    grams = outward_rows(gram)
    bounds = outward_rows(rotated)
    if min(lower for lower, _ in grams) <= 0:
        return 'unclassified', Q(0)
    minimum = min(lower for lower, _ in bounds)
    negative = min(row[i] for i, row in enumerate(rotated))
    if minimum > 0:
        return 'positive', minimum / max(upper for _, upper in grams)
    if negative < 0:
        return 'negative-direction', negative
    return 'unclassified', Q(0)


def wrong_edge_count(state, edges, labels):
    n = len(state) // 2
    return sum(u != 1 for u in (int(y) * int(np.sign(float(state[i]))) * int(np.sign(float(state[n + j])))
                              for (i, j), y in zip(edges, labels, strict=True)))


def assess(state, origin, edges, labels, penalty):
    objective, gradient, hessian, degree = objective_geometry(state, edges, labels, penalty)
    category, bound = certify_curvature(hessian)
    wrong_edges = wrong_edge_count(state, edges, labels)
    grad2 = dot(gradient, gradient)
    output = {'curvature': category, 'hessian_exact_certified_bound': float(bound),
              'objective': float(objective), 'gradient_squared': float(grad2),
              'wrong_or_tied_observed_edges': wrong_edges, 'strict_local_minimum_exists': False,
              'certified_suboptimal_local_minimum': False, 'radius': 0.0,
              'exact_distance_to_origin_squared': float(sum((a - b) ** 2 for a, b in zip(state, origin, strict=True)))}
    if category != 'positive':
        return output
    bound_on_lipschitz = 6 * (1 + max(abs(x) for x in state)) * degree / len(edges)
    radius = min(Q(1, 2), bound / (2 * bound_on_lipschitz), min(abs(x) for x in state) / 2)
    norm2 = sum((a - b) ** 2 for a, b in zip(state, origin, strict=True))
    remaining = DISPLACEMENT - radius
    strong = bound - bound_on_lipschitz * radius
    certified = radius > 0 and remaining >= 0 and norm2 <= remaining ** 2 and grad2 < (strong * radius / 2) ** 2
    lower = objective - grad2 / (2 * strong)
    output.update(strict_local_minimum_exists=certified, certified_suboptimal_local_minimum=certified and lower > OPTIMUM,
                  radius=float(radius), exact_lower_bound_local_objective=float(lower))
    return output


def refine(original, edges, labels, penalty):
    center = np.asarray(original).reshape(-1)
    state = center.copy()
    sign = np.sign(center)
    steps = 0
    stop = 'eight-step-cap'
    for _ in range(8):
        objective, gradient, hessian, _ = objective_geometry(exact_state(state), edges, labels, penalty)
        matrix = dense(hessian)
        try:
            np.linalg.cholesky(matrix)
            direction = np.linalg.solve(matrix, np.asarray([float(g) for g in gradient]))
        except np.linalg.LinAlgError:
            stop = 'nonpositive-numerical-hessian'
            break
        for exponent in range(8):
            proposed = state - 2.0 ** (-exponent) * direction
            if not np.isfinite(proposed).all() or not np.array_equal(np.sign(proposed), sign):
                continue
            if np.linalg.norm(proposed - center) > float(DISPLACEMENT):
                continue
            candidate_value = objective_geometry(exact_state(proposed), edges, labels, penalty)[0]
            if candidate_value < objective:
                state = proposed
                steps += 1
                break
        else:
            stop = 'no-improving-admissible-step'
            break
    return exact_state(state), steps, stop


def assert_safe_fixture():
    edges = tuple((i, j) for i in range(2) for j in range(2))
    labels = (1, 1, 1, 1)
    penalty = Q(7, 32)
    anchor = [Q(3, 4)] * 4
    _, gradient, hessian, _ = objective_geometry(anchor, edges, labels, penalty)
    assert not any(gradient) and certify_curvature(hessian)[0] == 'positive'
    origin = [Q(0)] * 4
    _, gradient, hessian, _ = objective_geometry(origin, edges, labels, penalty)
    assert not any(gradient) and certify_curvature(hessian)[0] == 'negative-direction'
    varied = [Q(2, 5), Q(13, 6), -Q(8, 7), Q(1, 2)]
    _, _, hessian, _ = objective_geometry(varied, edges, labels, penalty)
    for col in range(len(varied)):
        def derivative_difference(h):
            up, down = varied.copy(), varied.copy()
            up[col] += h
            down[col] -= h
            gp = objective_geometry(up, edges, labels, penalty)[1]
            gm = objective_geometry(down, edges, labels, penalty)[1]
            return [(a - b) / (2 * h) for a, b in zip(gp, gm, strict=True)]
        difference = derivative_difference(Q(1, 4))
        half_difference = derivative_difference(Q(1, 8))
        assert [(4 * small - large) / 3 for small, large in zip(half_difference, difference, strict=True)] == [
            row.get(col, 0) for row in hessian]
    return {'known_positive_stationary': True, 'known_negative_stationary': True,
            'exact_second_derivative_by_richardson': True}


def parent_bundle(root):
    manifest = root / 'E524_STAGE.sha256'
    assert sha256(manifest.read_bytes()).hexdigest() == PARENT_STAGE
    for row in manifest.read_text().splitlines():
        expected, leaf = row.split('  ', 1)
        artifact = root / leaf
        assert artifact.parent == root and not artifact.is_symlink()
        assert sha256(artifact.read_bytes()).hexdigest() == expected
    aggregate_bytes = (root / 'generated-run-v1.safe.json').read_bytes()
    assert sha256(aggregate_bytes).hexdigest() == PARENT_AGGREGATE
    spec = importlib.util.spec_from_file_location('paired_e524_frozen', root / 'paired_e524.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, json.loads(aggregate_bytes)


def summaries(data, name):
    counts = Counter(row[name]['curvature'] for row in data)
    certified = [row for row in data if row[name]['certified_suboptimal_local_minimum']]
    exists = [row for row in data if row[name]['strict_local_minimum_exists']]
    seeds = Counter(row['seed'] for row in certified)
    return {'curvature_counts': dict(sorted(counts.items())), 'strict_local_minimum_balls': len(exists),
            'suboptimal_local_minimum_balls': len(certified),
            'both_worlds_certified_original_seeds': sum(n == 2 for n in seeds.values()),
            'suboptimal_wrong_or_tied_edge_counts': dict(sorted(Counter(row[name]['wrong_or_tied_observed_edges']
                                                                        for row in certified).items())),
            'largest_ball_radius': max((row[name]['radius'] for row in exists), default=0),
            'minimum_ball_radius': min((row[name]['radius'] for row in exists), default=0)}


def run(root):
    checks = assert_safe_fixture()
    started = monotonic()
    parent, receipt = parent_bundle(root)
    geometry = parent.make_geometry()
    observed, _, snapshots, source_commit, fit_commit = parent.fit_experiment(geometry)
    assert source_commit == receipt['source_commitment_sha256'] and fit_commit == receipt['preheld_snapshots_commitment_sha256']
    fit_seconds = monotonic() - started
    penalty = Q.from_float(parent.RIDGE) / geometry.n
    outcomes = {graph: [] for graph in parent.CONDITIONS}
    for (seed, graph, world), ages in snapshots.items():
        edges = geometry.graph(graph)
        labels = observed[seed, graph, world]
        original = ages[2000][0]
        exact = exact_state(original)
        refined, steps, stop = refine(original, edges, labels, penalty)
        outcomes[graph].append({'seed': seed, 'world': world, 'original': assess(exact, exact, edges, labels, penalty),
                                'local_refined': assess(refined, exact, edges, labels, penalty),
                                'diagnostic_newton_steps': steps, 'diagnostic_newton_stop': stop})
    aggregate = {graph: {name: summaries(data, name) for name in ('original', 'local_refined')}
                 for graph, data in outcomes.items()}
    return {'study': 'kam-generated-e527-exact-rank-one-local-curvature-v1', 'all_carriers_generated': True,
            'parent_held_labels_or_grader_used': False, 'parent_stage_sha256': PARENT_STAGE,
            'parent_aggregate_sha256': PARENT_AGGREGATE, 'source_commitment_sha256': source_commit,
            'preheld_snapshots_commitment_sha256': fit_commit, 'fixture': checks, 'exact_global_optimum': str(OPTIMUM),
            'go': aggregate['connected']['local_refined']['both_worlds_certified_original_seeds'] >= 9,
            'aggregate': aggregate, 'outcomes': outcomes, 'fit_replay_seconds': fit_seconds,
            'total_seconds': monotonic() - started}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--fixture', action='store_true')
    args = parser.parse_args()
    if args.fixture:
        print(json.dumps(assert_safe_fixture(), sort_keys=True))
        return
    if args.parent is None or args.output is None:
        parser.error('parent and output are required')
    result = run(args.parent.resolve())
    with args.output.open('x', encoding='utf-8') as output:
        output.write(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print(sha256(args.output.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
