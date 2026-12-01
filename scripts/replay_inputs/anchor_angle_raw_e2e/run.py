#!/usr/bin/env python3
"""Benchmark paired angle decisions from identical ready embeddings."""

from argparse import ArgumentParser
import ctypes
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np

import fixture


BASE = Path(__file__).resolve().parent
ARMS = ("numpy_arcsin", "numpy_algebra", "joint_arcsin", "joint_algebra")


class Input(NamedTuple):
    vectors: tuple
    radii: np.ndarray
    expected: np.ndarray | None

    @property
    def shape(self):
        return self.vectors[0].shape


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Operators:
    def __init__(self, library):
        lib = ctypes.CDLL(str(library))
        self.decision = lib.angle_pair
        self.decision.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self.decision.restype = ctypes.c_int
        self.joint = lib.angle_prepare_joint
        self.joint.argtypes = [ctypes.c_void_p] * 5 + [
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
        ]
        self.joint.restype = None

    def prepare_joint(self, rows, factors):
        pairs, width = rows.shape
        self.joint(*(array.ctypes.data for array in rows.vectors), rows.radii.ctypes.data,
                   pairs, width, rows.radii.ndim == 2, factors.ctypes.data)
        return factors

    def decide(self, factors, algebra, output):
        return self.decision(factors.ctypes.data, len(factors), algebra, output.ctypes.data)


def prepare_numpy(rows):
    q, a, key, b = rows.vectors
    count, _ = rows.shape
    radii = rows.radii

    def radius(col):
        return np.full(count, radii[col]) if radii.ndim == 1 else radii[:, col]

    def stats(x, anchor, col):
        return np.stack((fixture.dot(x, anchor), fixture.norm(x), fixture.norm(anchor),
                         radius(col), radius(col + 1)), axis=-1)

    return np.ascontiguousarray(np.stack((stats(q, a, 0), stats(key, b, 2)), axis=1))


def generated(seed, width, count, epsilon, mode):
    q, a, key, b, _, _, r = fixture.observations(seed, width, epsilon, count, mode)
    radii = np.array([r["query"], r["query_anchor"], r["paired_key"], r["key_anchor"]])
    q_ref = fixture.certificates(q, a, radii[0], radii[1])[2].astype(np.uint8)
    k_ref = fixture.certificates(key, b, radii[2], radii[3])[2].astype(np.uint8)
    vectors = tuple(np.ascontiguousarray(x, dtype=np.float64) for x in (q, a, key, b))
    return Input(vectors, radii, q_ref + 2 * k_ref)


def boundaries(seed, width):
    rng = np.random.default_rng(seed + width)
    count = 2048
    groups = np.arange(count) % 8
    vectors = []
    radii = np.empty((count, 4), dtype=np.float64)
    for factor in range(2):
        nx, na = rng.uniform(.5, 3, size=(2, count))
        rx_angle, ra_angle = rng.uniform(.03, .72, size=(2, count))
        ra_angle[groups == 6] = np.pi / 2 - fixture.TOL - rx_angle[groups == 6]
        c = np.sin(np.minimum(np.pi / 2, rx_angle + ra_angle + fixture.TOL))
        c[groups == 1] = np.nextafter(c[groups == 1], 0.)
        c[groups == 2] = np.nextafter(c[groups == 2], 1.)
        c[groups == 4] = np.nextafter(1., 0.)
        c[groups == 7] = rng.uniform(.12, .8, size=int((groups == 7).sum()))
        rx = nx * np.sin(rx_angle)
        ra = na * np.sin(ra_angle)
        rx[groups == 3] = nx[groups == 3]
        rx[groups == 4] = np.nextafter(nx[groups == 4], 0.)
        nx[groups == 5] = 0.
        x = np.zeros((count, width), dtype=np.float64)
        anchor = np.zeros_like(x)
        x[:, 0] = nx
        anchor[:, 0] = na * c
        anchor[:, 1] = na * np.sqrt((1 - c) * (1 + c))
        vectors.extend((x, anchor))
        radii[:, 2 * factor] = rx
        radii[:, 2 * factor + 1] = ra
    return Input(tuple(vectors), radii, None)


def bit_mismatches(a, b):
    changed = a ^ b
    return [int(np.count_nonzero(changed & mask)) for mask in (1, 2)]


def compare(ops, data):
    count, _ = data.shape
    np_stats = prepare_numpy(data)
    joint = ops.prepare_joint(data, np.empty((count, 2, 5), dtype=np.float64))
    verdicts = {name: np.empty(count, dtype=np.uint8) for name in ARMS}
    fallback = {
        name: ops.decide(np_stats if name.startswith("numpy") else joint,
                         name.endswith("algebra"), verdicts[name])
        for name in ARMS
    }
    original = verdicts["numpy_arcsin"]
    equivalence = {
        f"{name}_versus_numpy_arcsin": bit_mismatches(original, verdicts[name])
        for name in ARMS if name != "numpy_arcsin"
    }
    equivalence["joint_algebra_versus_joint_arcsin"] = bit_mismatches(verdicts["joint_algebra"], verdicts["joint_arcsin"])
    if data.expected is not None:
        equivalence["numpy_arcsin_versus_frozen_independent_python"] = bit_mismatches(original, data.expected)
    return {
        "pairs": count,
        "factor_bit_mismatches": equivalence,
        "guarded_fallbacks": fallback,
        "maximum_absolute_preprocessing_difference_dot_norms_radii": np.max(np.abs(np_stats - joint), axis=(0, 1)).tolist(),
        "numpy_reference_rejects_by_factor": [int(np.count_nonzero((original & mask) == 0)) for mask in (1, 2)],
    }


def combine(reports):
    return {
        "pairs": sum(row["pairs"] for row in reports),
        "factor_bit_mismatches": {
            key: np.sum([row["factor_bit_mismatches"][key] for row in reports], axis=0).tolist()
            for key in reports[0]["factor_bit_mismatches"]
        },
        "guarded_fallbacks": {
            key: sum(row["guarded_fallbacks"][key] for row in reports) for key in ARMS
        },
        "maximum_absolute_preprocessing_difference_dot_norms_radii": np.max(
            [row["maximum_absolute_preprocessing_difference_dot_norms_radii"] for row in reports],
            axis=0,
        ).tolist(),
        "numpy_reference_rejects_by_factor": np.sum(
            [row["numpy_reference_rejects_by_factor"] for row in reports], axis=0,
        ).tolist(),
    }


def time_variants(ops, panel, timing, seed):
    count, _ = panel[0].shape
    output = np.empty(count, dtype=np.uint8)
    scratch = np.empty((count, 2, 5), dtype=np.float64)
    orders = np.random.default_rng(seed)
    blocks = {name: [] for name in ARMS}

    def run(name, repetitions):
        numpy_prep = name.startswith("numpy")
        algebra = name.endswith("algebra")
        fallback_count = 0
        for _ in range(repetitions):
            for item in panel:
                pre = prepare_numpy(item) if numpy_prep else ops.prepare_joint(item, scratch)
                fallback_count += ops.decide(pre, algebra, output)
        return fallback_count

    for name in ARMS:
        run(name, 1)
    repeats = timing["repeat_workload_panel"]
    sequences = []
    for _ in range(timing["blocks"]):
        order = list(orders.permutation(ARMS))
        sequences.append(order)
        for name in order:
            start = perf_counter_ns()
            run(name, repeats)
            elapsed_ms = (perf_counter_ns() - start) / (len(panel) * repeats * 1e6)
            blocks[name].append(elapsed_ms)

    def paired(control, experimental):
        observations = [b / a for a, b in zip(blocks[control], blocks[experimental], strict=True)]
        return {
            "median_ratio": median(observations), "block_ratios": observations,
            "median_elapsed_reduction": 1.0 - median(observations),
        }

    return {
        "timing_blocks_milliseconds_each_batch": blocks,
        "median_batch_milliseconds": {name: median(blocks[name]) for name in ARMS},
        "measured_arm_order": sequences,
        "numpy_same_preprocessing_algebra_vs_arcsin": paired("numpy_arcsin", "numpy_algebra"),
        "joint_same_preprocessing_algebra_vs_arcsin": paired("joint_arcsin", "joint_algebra"),
        "joint_vs_numpy_at_fixed_arcsin": paired("numpy_arcsin", "joint_arcsin"),
        "joint_vs_numpy_at_fixed_algebra": paired("numpy_algebra", "joint_algebra"),
    }


def no_mismatches(reports, key):
    return all(report["factor_bit_mismatches"][key] == [0, 0] for report in reports)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    lock_path = BASE / "lock.json"
    lock = json.loads(lock_path.read_bytes())
    for path, expected in lock["source_sha256"].items():
        require(digest(BASE / path) == expected, "source differs from pinned timing protocol")
    plan = json.loads((BASE / "protocol.json").read_bytes())
    expected = plan["materials"]
    require(digest(BASE / "fixture.py") == expected["parent_generator_sha256"]
            and digest(BASE / "angle.cc") == expected["parent_angle_cpp_sha256"], "parent numerical source changed")
    ops = Operators(args.library)
    edge = {
        width: compare(ops, boundaries(plan["boundary_seed"], width)) for width in plan["widths"]
    }
    require(all(report["guarded_fallbacks"]["numpy_algebra"] > 0 for report in edge.values()),
            "raw edge fixture did not exercise the guard")
    experiments = []
    for width, count in product(plan["widths"], plan["paired_batch_sizes"]):
        draws = [(seed, epsilon, mode) for seed, (epsilon, mode) in product(plan["seeds"], plan["conditions"])]
        panel = [generated(seed, width, count, epsilon, mode) for seed, epsilon, mode in draws]
        comparison = combine([compare(ops, item) for item in panel])
        timing = time_variants(ops, panel, plan["timing"], plan["timing"]["method_order_seed"] + width + count)
        experiments.append({"width": width, "batch": count, "fidelity": comparison, "timing": timing})
    all_fidelity = [item["fidelity"] for item in experiments] + list(edge.values())
    numpy_exact = no_mismatches(all_fidelity, "numpy_algebra_versus_numpy_arcsin")
    numpy_exact &= no_mismatches([item["fidelity"] for item in experiments], "numpy_arcsin_versus_frozen_independent_python")
    joint_exact = no_mismatches(all_fidelity, "joint_algebra_versus_joint_arcsin")
    joint_exact &= no_mismatches(all_fidelity, "joint_arcsin_versus_numpy_arcsin")
    joint_exact &= no_mismatches(all_fidelity, "joint_algebra_versus_numpy_arcsin")
    compiler = subprocess.run(["/usr/bin/clang++", "--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    report = {
        "workflow_lock_sha256": digest(lock_path), "binary_sha256": digest(args.library),
        "runtime": {"platform": platform.platform(), "python": platform.python_version(),
                    "numpy": np.__version__, "compiler": compiler},
        "total_generated_panel_pairs": sum(row["fidelity"]["pairs"] for row in experiments),
        "total_adversarial_raw_boundary_pairs": sum(row["pairs"] for row in edge.values()),
        "scope": plan["timing"]["boundary"],
        "ordinary_panels": experiments,
        "raw_boundary_fidelity": edge,
        "decision": {
            "original_numpy_fidelity_gate_passes": numpy_exact,
            "joint_fidelity_gate_passes": joint_exact,
            "original_numpy_primary_10pct_all_shapes_passes": numpy_exact and all(
                row["timing"]["numpy_same_preprocessing_algebra_vs_arcsin"]["median_ratio"] <= .90 for row in experiments
            ),
            "joint_secondary_10pct_all_shapes_passes": joint_exact and all(
                row["timing"]["joint_same_preprocessing_algebra_vs_arcsin"]["median_ratio"] <= .90 for row in experiments
            ),
        },
    }
    with args.output.open("x") as out:
        out.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["decision"], sort_keys=True))


if __name__ == "__main__":
    main()
