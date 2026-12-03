"""Exact balanced schedule selection for two declared retrieval roles."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import sys

PARENT_PIN = "a782f11907f7aba1ac16e49f52dbc20834934705ad1593ab7358cbbabf565e67"
STUDY = "kam-e683-balanced-two-role-v1"
AXES = {
    "orthogonal": ((0, 1), (1, 0)),
    "opposite-transverse": ((0, 1), (-1, 0)),
    "antagonistic": ((0, 1), (0, -1)),
}
METHODS = ("raw-first", "inverse-first", "inverse-average", "pure-minimum", "fractional-minimum")


def digest(raw):
    return sha256(raw).hexdigest()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_parent(directory):
    manifest = (directory / "E677_STAGE.sha256").read_bytes()
    require(digest(manifest) == PARENT_PIN, "exact parent stage pin")
    for line in manifest.decode("ascii").splitlines():
        pin, name = line.split("  ", 1)
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and digest((directory / relative).read_bytes()) == pin, "exact frozen parent member")
    sys.path.insert(0, str(directory))
    import fit_e677 as old
    return old


def affine(lam, left, right):
    return tuple((1-lam)*x + lam*y for x, y in zip(left, right, strict=True))


def dot(left, right):
    return sum(x*y for x, y in zip(left, right, strict=True))


def slopes_at(value):
    return value[0] - value[1]


def intersection(left, right):
    denominator = slopes_at(left) - slopes_at(right)
    if denominator != 0:
        weight = slopes_at(left) / denominator
        if 0 < weight < 1:
            return weight
    return None


def vertex_weights(roster, population):
    return tuple(F(index in roster) for index in range(population))


def probability_support(points, schedule_rosters):
    """Return the exact convex optimum, an adjacent support and independent dual witness."""
    population = len(points)
    choose = len(schedule_rosters[0])
    total = tuple(sum(point[coordinate] for point in points) for coordinate in (0, 1))
    vertices = {
        roster: tuple(2*sum(points[index][coordinate] for index in roster) - total[coordinate]
                      for coordinate in (0, 1))
        for roster in schedule_rosters
    }
    high_pure = max(vertices.values(), key=min)
    pure = next(roster for roster, point in vertices.items() if min(point) == min(high_pure))
    best = (min(high_pure), pure, pure, F(0), high_pure)
    all_pairs_bound = best[0]
    swaps = 0
    for left, right in combinations(schedule_rosters, 2):
        adjacent = len(set(left) ^ set(right)) == 2
        swaps += adjacent
        first, second = vertices[left], vertices[right]
        where = intersection(first, second)
        if where is None:
            continue
        value = affine(where, first, second)
        floor = min(value)
        all_pairs_bound = max(all_pairs_bound, floor)
        if adjacent and floor > best[0]:
            best = (floor, left, right, where, value)
    require(best[0] == all_pairs_bound, "adjacent swaps did not reach exact whole-hull optimum")
    grid = {F(0), F(1)}
    for x, y in combinations(points, 2):
        crossing = intersection((x[1], y[1]), (x[0], y[0]))
        if crossing is not None:
            grid.add(crossing)
    dual_points = []
    for probability in sorted(grid):
        pi = (probability, 1-probability)
        scores = [dot(pi, point) for point in points]
        indices = tuple(sorted(range(population), key=lambda index: (-scores[index], index))[:choose])
        support = 2*sum(scores[index] for index in indices) - sum(scores)
        require(max(dot(pi, point) for point in vertices.values()) == support,
                "sorted dual support mismatch")
        dual_points.append((support, probability))
    dual, dual_axis_weight = min(dual_points)
    require(dual == best[0], "fractional primal and exact sorted dual disagree")
    _, left, right, weight, value = best
    p = affine(weight, vertex_weights(left, population), vertex_weights(right, population))
    require(sum(p) == choose and sum(0 < score < 1 for score in p) in (0, 2),
            "fractional solution does not use a balanced paired swap")
    require(tuple(sum((2*w-1)*point[coordinate] for w, point in zip(p, points, strict=True))
                  for coordinate in (0, 1)) == value, "exact fitted role value")
    return vertices, pure, p, best, dual_axis_weight, swaps, len(grid)


def panel_fit(old, panel, hess, first, second):
    h = old.gadgets(panel)
    for common in old.COMMON.values():
        old.reconstruct_objective(h, common, hess)
        for roster in old.SPLITS:
            direction = old.sum_vec(old.scale(1 if index in roster else -1, v) for index, v in enumerate(h))
            optimum = old.solve_mat(hess, old.add(common, direction))
            require(old.norm_sq(optimum) < 1, "cap was active on an original fit")
    transformed = tuple(old.solve_mat(hess, axis) for axis in (first, second))
    unit = tuple(tuple(2*old.dot(action, v) for action in transformed) for v in h)
    vertices, pure, p, best, dual, swaps, grid = probability_support(unit, old.SPLITS)
    raw = old.sort_projection(h, first)
    inverse = old.sort_projection(h, transformed[0])
    average = old.sort_projection(h, old.add(*transformed))
    pure_methods = (raw, inverse, average, pure)
    probabilities = dict(zip(METHODS[:-1], (vertex_weights(roster, len(h)) for roster in pure_methods),
                             strict=True))
    probabilities["fractional-minimum"] = p
    measures = {}
    for method, weights in probabilities.items():
        direction = old.sum_vec(old.scale(2*w-1, v) for w, v in zip(weights, h, strict=True))
        plus_minus = old.scale(2, old.solve_mat(hess, direction))
        gains = tuple(old.dot(axis, plus_minus) for axis in (first, second))
        require(gains == tuple(sum((2*w-1)*u[k] for w, u in zip(weights, unit, strict=True))
                               for k in (0, 1)), "quadratic fitted contrast mismatch")
        solved = []
        for common in old.COMMON.values():
            plus = old.solve_mat(hess, old.add(common, direction))
            minus = old.solve_mat(hess, old.sub(common, direction))
            require(old.norm_sq(plus) < 1 and old.norm_sq(minus) < 1
                    and old.sub(plus, minus) == plus_minus, "fractional interior and common cancellation")
            solved.append((plus, minus))
        measures[method] = {"weights": tuple(map(str, weights)), "gains": tuple(map(str, gains)),
                            "floor": str(min(gains)), "fit": [[[str(coord) for coord in vec] for vec in lane]
                                                           for lane in solved]}
    require(tuple(map(F, measures["fractional-minimum"]["gains"])) == best[-1]
            and tuple(map(F, measures["pure-minimum"]["gains"])) == vertices[pure],
            "final certificate and measured gains disagree")
    info = {"dual_weight_for_first": str(dual), "dual_floor": str(best[0]),
            "vertices": len(vertices), "swap_edges": swaps, "dual_breakpoints": grid,
            "mixture_between_rosters": (best[1], best[2]), "right_weight": str(best[3])}
    return measures, info


def build_fit(parent, prospective_sha):
    old = load_parent(parent)
    rows = []
    for panel, name, role in product(range(old.PANEL_COUNT), old.CURVATURE, AXES):
        weights, geometry = panel_fit(old, panel, old.CURVATURE[name], *AXES[role])
        if role == "antagonistic":
            require(F(geometry["dual_floor"]) == 0, "antagonistic fit cannot strictly improve both roles")
        rows.append({"panel": panel, "curvature": name, "roles": role,
                     "selection": weights, "geometry": geometry})
    summaries = {}
    for name, role in product(old.CURVATURE, AXES):
        lane = [row for row in rows if row["curvature"] == name and row["roles"] == role]
        floors = {way: [F(r["selection"][way]["floor"]) for r in lane] for way in METHODS}
        p, f = floors["pure-minimum"], floors["fractional-minimum"]
        summaries[f"{name}/{role}"] = {
            "positive_lanes": {way: sum(x > 0 for x in values) for way, values in floors.items()},
            "mean_floor": {way: str(sum(values)/len(values)) for way, values in floors.items()},
            "strict_fractional_improvement": sum(a < b for a,b in zip(p, f, strict=True)),
            "fractional_splits": sum(0 < F(r["geometry"]["right_weight"]) < 1 for r in lane),
            "max_fractional_gain_over_pure": str(max(b-a for a,b in zip(p,f,strict=True))),
        }
    return {"study": STUDY, "parent_stage_sha256": PARENT_PIN, "prospective_sha256": prospective_sha,
            "fit_roles_only": True, "all_held_families_closed": True,
            "methods": METHODS, "source_fits": rows, "summaries": summaries}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--stage-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = (root / "E683_STAGE.sha256").read_bytes()
    require(digest(manifest) == args.stage_sha256, "current exact stage")
    for row in manifest.decode("ascii").splitlines():
        expected, name = row.split("  ", 1)
        require(digest((root / name).read_bytes()) == expected, "current source member drift")
    lock = digest((root / "PROSPECTIVE_E683.md").read_bytes())
    body = canonical(build_fit(args.parent, lock))
    with args.output.open("xb") as stream:
        stream.write(body)
    print(digest(body))


if __name__ == "__main__":
    main()
