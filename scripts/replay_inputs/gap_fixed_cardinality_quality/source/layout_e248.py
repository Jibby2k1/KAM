"""Fixed physical shapes and paired logical request clocks for E248."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from struct import pack

import numpy as np

from common import require
from layout_e236 import Work, address, bit_rows

MODES = ("one_view", "mirrored")


@dataclass(frozen=True)
class Launch:
    work: Work
    focal: tuple


@dataclass(frozen=True)
class Unit:
    shape: tuple
    selected: tuple
    one_view: tuple
    mirrored: tuple


def shape(work):
    return work.width, len(work.rows)


def regroup(original):
    bins = defaultdict(list)
    for index, work in enumerate(original):
        bins[shape(work)].append(index)
    output = list(original)
    for (width, count), indices in bins.items():
        for rank, index in enumerate(indices):
            # Each physical row slot is a permutation across same-shape batches.
            rows = tuple(original[indices[(rank + slot) % len(indices)]].rows[slot]
                         for slot in range(count))
            output[index] = Work(width, rows)
    return tuple(output)


def audit_regroup(original, candidate, expected_shapes):
    def describe(tasks):
        observations = {}
        for work in tasks:
            coordinates = frozenset(map(address, work.rows))
            require(len(coordinates) == len(work.rows), "duplicate view within numerical replay batch")
            for slot, row in enumerate(work.rows):
                key = address(row)
                require(key not in observations, "view is duplicated across numerical replay batches")
                observations[key] = (shape(work), slot, tuple(row["context"]), tuple(row["keep"]),
                                     coordinates - {key})
        return observations

    require(list(map(shape, original)) == list(map(shape, candidate)), "physical batch schedule changed")
    require(Counter(map(shape, original)) == expected_shapes, "historical physical shape census changed")
    before, after = describe(original), describe(candidate)
    require(before.keys() == after.keys(), "incomplete numerical replay coverage")
    require(all(before[k][:-1] == after[k][:-1] for k in before),
            "physical row, tokens, or score positions changed")
    changed = {k for k in before if before[k][-1] != after[k][-1]}
    require(changed == {k for k, v in before.items() if v[0][1] > 1 and expected_shapes[v[0]] > 1},
            "peer set failed to change in an eligible physical shape")
    return changed


def selected_view(case_id, salt):
    return sha256(f"{salt}/{case_id}".encode("ascii")).digest()[0] & 1


def serving_units(original, total, salt):
    by_case = defaultdict(dict)
    for work in original:
        for row in work.rows:
            case, view = address(row)
            require(view not in by_case[case], "duplicate logical request presentation")
            by_case[case][view] = (shape(work), row)
    require(by_case.keys() == set(range(total)), "logical request denominator changed")
    groups = defaultdict(list)
    for case, pair in sorted(by_case.items()):
        require(pair.keys() == {0, 1} and pair[0][0] == pair[1][0], "pair views do not share a historical shape")
        view = selected_view(case, salt)
        groups[pair[view][0]].append((pair[view][1], pair[1 - view][1]))
    units = []
    for (width, count), pairs in sorted(groups.items()):
        for start in range(0, len(pairs), count):
            selected, other = zip(*pairs[start:start + count], strict=True)
            focal = tuple(range(len(selected)))
            if len(selected) == count:
                primary = Launch(Work(width, selected), focal)
                mirror = (primary, Launch(Work(width, other), focal))
            else:
                require(2 * len(selected) == count, "incomplete logical unit is not a historical half-bin")
                # Opposite blind views already belonging to this unit fill the physical
                # batch. Only the selected requests cross the device-host boundary.
                physical = Work(width, selected + other)
                primary = Launch(physical, focal)
                mirror = (Launch(physical, tuple(range(count))),)
            units.append(Unit((width, count), tuple(map(address, selected)), (primary,), mirror))
    return tuple(units)


def serving_census(units):
    census = {}
    for unit in units:
        width, count = unit.shape
        k = f"{width}/{count}"
        cell = census.setdefault(k, {"logical_units": 0, "logical_requests": 0, **{
            mode: {"physical_batches": 0, "physical_views": 0, "focal_views": 0, "filler_views": 0}
            for mode in MODES
        }})
        cell["logical_units"] += 1
        cell["logical_requests"] += len(unit.selected)
        for mode in MODES:
            launches = getattr(unit, mode)
            physical = sum(len(x.work.rows) for x in launches)
            focal = sum(len(x.focal) for x in launches)
            cell[mode]["physical_batches"] += len(launches)
            cell[mode]["physical_views"] += physical
            cell[mode]["focal_views"] += focal
            cell[mode]["filler_views"] += physical - focal
    return census


def audit_serving(original, units, total, salt):
    physical = {address(row): (shape(work), row) for work in original for row in work.rows}
    served = {mode: [] for mode in MODES}
    for unit in units:
        assigned = set(unit.selected)
        require(len(assigned) == len(unit.selected), "a logical work unit repeats a request")
        mirrored = assigned | {(case, 1 - view) for case, view in assigned}
        require(all(view == selected_view(case, salt) for case, view in assigned),
                "one-view order differs from the frozen label-free rule")
        for mode, expected in (("one_view", assigned), ("mirrored", mirrored)):
            focal = []
            for launch in getattr(unit, mode):
                require(shape(launch.work) == unit.shape, "serving launch changed its physical size")
                require(all(physical[address(row)] == (unit.shape, row) for row in launch.work.rows),
                        "serving schedule changed a carrier or its historical shape")
                require(len(set(map(address, launch.work.rows))) == len(launch.work.rows),
                        "serving launch repeated a physical view")
                require(tuple(sorted(set(launch.focal))) == launch.focal and len(launch.focal) > 0
                        and 0 <= launch.focal[0] <= launch.focal[-1] < len(launch.work.rows),
                        "invalid focal row map")
                require(all(address(row) in mirrored for row in launch.work.rows),
                        "serving filler came from a different logical work unit")
                focal.extend(address(launch.work.rows[i]) for i in launch.focal)
            require(set(focal) == expected and len(focal) == len(expected), "serving unit assembled the wrong views")
            served[mode].extend(focal)
    require(len(served["one_view"]) == total and {case for case, _ in served["one_view"]} == set(range(total)),
            "one-view logical coverage is incomplete")
    require(len(served["mirrored"]) == 2 * total and set(served["mirrored"]) == set(physical),
            "mirrored coverage is incomplete")


def exact_counts(reference, observed):
    coordinates = sorted(observed)
    require(bool(coordinates) and set(coordinates) <= reference.keys(), "invalid exact comparison scope")
    a, b = ([values[k] for k in coordinates] for values in (reference, observed))
    vector = bit_rows(a, b)
    scalar = tuple(pack(">ff", *x) == pack(">ff", *y) for x, y in zip(a, b, strict=True))
    require(tuple(vector) == scalar, "independent IEEE-754 comparison disagreed")
    return {"compared": len(coordinates), "bitwise_exact": sum(scalar),
            "independent_float32_bit_check": True}


def unit_output(unit, mode, observed):
    # Serve one in-process margin per logical request, in assigned-view order.
    def margin(key):
        a, b = observed[key]
        return float(a) - float(b)

    if mode == "one_view":
        result = tuple(margin(k) for k in unit.selected)
    else:
        result = tuple((margin((case, view)) - margin((case, 1 - view))) * .5 for case, view in unit.selected)
    require(len(result) == len(unit.selected), "not all focal logical outcomes assembled")
    return result


def summarize_clocks(sweeps, logical):
    output = {}
    for mode in MODES:
        obs = sweeps[mode]
        wall = np.asarray([x[0] for x in obs], dtype=float)
        host = np.asarray([u[0] for x in obs for u in x[1]], dtype=float)
        device = np.asarray([u[1] for x in obs for u in x[1]], dtype=float)
        require(all(bool(np.isfinite(x).all()) and bool((x > 0).all()) for x in (wall, host, device)),
                "nonpositive or nonfinite synchronized timing")
        output[mode] = {
            "sweep_wall_seconds": wall.tolist(),
            "sweep_wall_ms_p50_p95": np.quantile(wall * 1000, (.50, .95)).tolist(),
            "matched_logical_unit_wall_ms_p50_p95": np.quantile(host * 1000, (.50, .95)).tolist(),
            "matched_logical_unit_device_ms_p50_p95": np.quantile(device * 1000, (.50, .95)).tolist(),
            "logical_requests_per_second_p50_p95": np.quantile(logical / wall, (.50, .95)).tolist(),
        }
    mirror, one = (np.asarray(output[m]["sweep_wall_seconds"]) for m in ("mirrored", "one_view"))
    return {"schedules": output, "paired_median_sustained_throughput_lift": float(np.median(mirror / one - 1))}
