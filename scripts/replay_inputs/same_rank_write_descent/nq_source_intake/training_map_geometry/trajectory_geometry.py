"""Gauge-invariant descriptive geometry of frozen rank-matched write trajectories."""

from itertools import combinations
import math

import torch


AGES = (0, 4, 8, 16, 32)
SEEDS = (731201, 731211, 731221)
ROUTES = ("top4-odd", "top4-silu")
BASES = ("parent", "paired", "marginal", "shuffled")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def maps(basis, coefficients, *, width, rank):
    require(isinstance(basis, torch.Tensor) and basis.shape == (width, rank)
            and basis.dtype == torch.float64 and torch.isfinite(basis).all().item(),
            "the frozen ambient write basis must be finite FP64")
    gram = basis.T @ basis
    require((gram - torch.eye(rank, dtype=basis.dtype)).abs().max().item() <= 1e-9,
            "the stored basis is not orthonormal")
    require(type(coefficients) is dict and set(coefficients) == set(AGES)
            and all(isinstance(value, torch.Tensor) and value.shape == (rank, rank)
                    and value.dtype == torch.float32 and torch.isfinite(value).all().item()
                    for value in coefficients.values()), "the coefficient tape violates shape, ages, or precision")
    require(torch.count_nonzero(coefficients[0]).item() == 0, "age zero must be the common map")
    return {age: basis @ coefficients[age].double() for age in AGES}


def norm(value):
    return torch.linalg.vector_norm(value).item()


def angle(left, right):
    left_norm, right_norm = norm(left), norm(right)
    if left_norm == 0 or right_norm == 0:
        return None
    cosine = torch.dot(left.flatten(), right.flatten()).item() / (left_norm * right_norm)
    return math.degrees(math.acos(min(1.0, max(-1.0, cosine))))


def participation(value):
    gram = value.T @ value
    total = gram.trace().item()
    return total ** 2 / norm(gram) ** 2 if total > 0 else None


def distances(trajectory):
    snapshots = {str(age): {"frobenius_norm": norm(trajectory[age]),
                            "singular_energy_participation": participation(trajectory[age])}
                 for age in AGES}
    steps = {(left, right): trajectory[right] - trajectory[left]
             for left, right in zip(AGES[:-1], AGES[1:], strict=True)}
    intervals = {f"{left}-{right}": {"frobenius_length": norm(value),
                                     "length_per_exposure": norm(value) / (right - left),
                                     "angle_to_first_segment_degrees": angle(trajectory[AGES[1]], value)}
                 for (left, right), value in steps.items()}
    path_length = math.fsum(value["frobenius_length"] for value in intervals.values())
    endpoint = snapshots[str(AGES[-1])]["frobenius_norm"]
    return {"snapshots": snapshots, "segments": intervals, "sampled_path_length": path_length,
            "endpoint_over_sampled_path": endpoint / path_length if path_length > 0 else None}


def pairwise_distances(points):
    table = [[0.0] * len(points) for _ in points]
    for left, right in combinations(range(len(points)), 2):
        distance = norm(points[left] - points[right])
        table[left][right] = table[right][left] = distance
    return table


def radius_to_connect(table):
    """Largest edge selected by Prim, equal to the first connected graph radius."""
    distances = [math.inf] * len(table)
    distances[0] = 0.0
    remaining = set(range(len(table)))
    radius = 0.0
    for _ in table:
        current = min(remaining, key=lambda i: (distances[i], i))
        remaining.remove(current)
        radius = max(radius, distances[current])
        for other in remaining:
            distances[other] = min(distances[other], table[current][other])
    return radius


def route_geometry(odd, silu):
    paired = {str(age): {"frobenius_distance": norm(odd[age] - silu[age]),
                         "direction_angle_degrees": angle(odd[age], silu[age])}
              for age in AGES}
    points = [[path[age] for age in AGES[1:]] for path in (odd, silu)]
    if any(norm(point) == 0 for group in points for point in group):
        connectivity = None
    else:
        unit_odd, unit_silu = [[point / norm(point) for point in group] for group in points]
        distances = pairwise_distances([*unit_odd, *unit_silu])
        count = len(unit_odd)
        within_odd = radius_to_connect([row[:count] for row in distances[:count]])
        within_silu = radius_to_connect([row[count:] for row in distances[count:]])
        first_cross = min(min(row[count:]) for row in distances[:count])
        group_radius = max(within_odd, within_silu)
        connectivity = {"within_odd": within_odd, "within_silu": within_silu, "first_cross": first_cross,
                        "separation_window_width": max(0.0, first_cross - group_radius),
                        "vertex_order": [f"{route}-{age}" for route in ROUTES for age in AGES[1:]],
                        "normalized_frobenius_distance": distances}
    return {"same_age": paired, "normalized_closed_distance_graph": connectivity}


def from_tensors(bases, tapes, *, width, rank):
    result = {}
    for seed in SEEDS:
        both = {}
        for route in ROUTES:
            group = bases[seed, route]
            require(type(group) is dict and set(group) == set(BASES), "basis roster was changed")
            both[route] = {candidate: maps(group[candidate], tapes[seed, route, candidate], width=width, rank=rank)
                           for candidate in BASES}
        result[str(seed)] = {
            "paths": {route: {candidate: distances(path) for candidate, path in entries.items()}
                      for route, entries in both.items()},
            "between_routes": {candidate: route_geometry(both[ROUTES[0]][candidate], both[ROUTES[1]][candidate])
                               for candidate in BASES},
            "between_candidate_angles_degrees_at_same_age": {
                route: {f"{a}-{b}": {str(age): angle(entries[a][age], entries[b][age]) for age in AGES[1:]}
                        for a, b in combinations(BASES, 2)} for route, entries in both.items()
            },
        }
    return result
