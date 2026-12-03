"""Replay exact E534 snapshots and audit observed dyadic half-product membership."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as Q
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
STUDY = "kam-generated-e544-exact-half-product-membership-v1"
E534_SOURCE = "44514707385003532c5b912dbfee6d8cb4aad4b9c64da1321e899e2eb51b8b7d"
E534_STAGE = "2afbcd34ea241ba1231c24e765459d66df72995e67389d7c508e4cc89477d083"
E534_AGGREGATE = "9755ee1f48f0b1ec82c6dec0547dfb558af3be29a6f468e87ac8ce1754b22389"
E537_STAGE = "7e7831fc397f3fd4e1b6db13211f08e8850ff375c4ac1408569743d4297265ff"
OPT = Q(255, 32768)
HALF = Q(1, 2)
TARGET = Q(1, 1_000_000)
AGES = (0, 50, 200, 800, 2000)


def need(ok, reason):
    if not ok:
        raise ValueError("e544-" + reason)


def verify_manifest(root, file, pin):
    need(root.is_absolute() and root.is_dir() and root == root.resolve(strict=True), "canonical-source-directory")
    raw = (root / file).read_bytes()
    need(sha256(raw).hexdigest() == pin and len(raw) <= 24_000, "exact-parent-manifest")
    names = {}
    for row in raw.decode("ascii").splitlines():
        digest, name = row.split("  ", 1)
        item = root / name
        need(re.fullmatch(r"[A-Za-z0-9_.-]+", name) and name not in names and item.is_file() and
             item == item.resolve(strict=True) and sha256(item.read_bytes()).hexdigest() == digest, "exact-parent-member")
        names[name] = digest
    return names


def sources(parent, proof):
    selected = verify_manifest(parent, "E534_STAGE.sha256", E534_STAGE)
    need(selected["generated-run-v1.safe.json"] == E534_AGGREGATE and selected["E534_SOURCE.sha256"] == E534_SOURCE,
         "exact-e534-original-run-and-source-pins")
    theorem = verify_manifest(proof, "E537_STAGE.sha256", E537_STAGE)
    need({"LogRidgeGraph.lean", "LogRidgeScalar.lean", "lean-audit.txt", "exact-fixture.json"} <= theorem.keys(),
         "exact-e537-proof-and-fixture-members")
    sys.path.insert(0, str(parent))
    mod = import_module("paired_e534")
    need(Path(mod.__file__).resolve() == parent / "paired_e534.py", "same-inherited-fitter-module")
    mod.locked(E534_SOURCE)
    report = json.loads((parent / "generated-run-v1.safe.json").read_bytes())
    need(report["study"] == mod.STUDY and report["generated_only"] is True and report["old_optimizer_unchanged"] is True
         and tuple(report["seeds"]) == mod.SEEDS and tuple(report["ages"]) == mod.AGES == AGES
         and tuple(report["arms"]) == mod.ARMS and report["worlds_per_seed"] == 2 and report["exact_optimum"] == str(OPT)
         and report["numpy"] == np.__version__, "exact-source-schedule-and-numeric-runtime")
    return mod, report


@dataclass(frozen=True)
class State:
    half_product: bool
    exact_boundary: bool
    all_raw_signs: bool
    positive_edges: int
    tied_edges: int
    exact_gap: Q
    exact_near: bool
    archived_float_near: bool
    gauge: str
    canonical_sign_agreement: int
    exact_minimum_product: Q


def q_from_float(value):
    return Q.from_float(float(value))


def gauge_choice(factors, signs, parts):
    exact_signs = tuple((v > 0) - (v < 0) for v in factors)
    together = tuple(v * int(s) for v, s in zip(exact_signs, signs, strict=True))
    matches = together.count(1)
    if 0 in together:
        return "contains_zero_factor", matches
    relative = {i: set() for i in parts}
    for j, side in zip(parts, together, strict=True):
        relative[j].add(side)
    if any(len(s) != 1 for s in relative.values()):
        return "mixed_signs_within_component", matches
    by_component = {next(iter(s)) for s in relative.values()}
    if by_component == {1}:
        return "canonical_chart", matches
    if by_component == {-1}:
        return "coherent_all_components_reversed", matches
    return "coherent_some_components_reversed", matches


def evaluate_state(state, reported_loss, edges, labels, chart):
    need(state.dtype == np.float64 and state.shape == chart.signs.shape == chart.component.shape and
         state.shape[0] == 2 and np.isfinite(state).all() and np.isfinite(reported_loss), "binary64-factor-shape")
    u, v = (tuple(map(q_from_float, side)) for side in state)
    products = [int(label) * u[a] * v[b] for (a, b), label in zip(edges, labels, strict=True)]
    positive = sum(p > 0 for p in products)
    ties = sum(p == 0 for p in products)
    m = min(products)
    risk = sum((p - 1) ** 2 for p in products) / (2 * len(edges))
    square = sum(t * t for t in u + v)
    objective = risk + Q(1, 128) * square / (2 * len(u))
    gap = objective - OPT
    need(gap >= 0 and abs(float(objective) - reported_loss) <= 3e-15, "same-e534-objective-and-ridge-optimum")
    gauge, agrees = gauge_choice(u + v, chart.signs.ravel(), chart.component.ravel())
    coherent = gauge in {"canonical_chart", "coherent_all_components_reversed", "coherent_some_components_reversed"}
    need((m > 0) == coherent, "coherent-gauge-equivalent-to-observed-strict-signs")
    return State(m >= HALF, m == HALF, m > 0, positive, ties, gap, gap <= TARGET, reported_loss - float(OPT) <= 1e-6,
                 gauge, agrees, m)


def summary(records, edges):
    n = len(records)
    positives = sum(x.positive_edges for x in records)
    return {
        "worlds": n, "exact_half_product_regions": sum(x.half_product for x in records),
        "exact_minimum_half_boundary": sum(x.exact_boundary for x in records),
        "all_raw_train_signs_strictly_correct": sum(x.all_raw_signs for x in records),
        "strict_observed_edge_count": positives, "strict_observed_edge_accuracy": positives / (edges * n),
        "tied_observed_edge_count": sum(x.tied_edges for x in records),
        "exact_near_optimum": sum(x.exact_near for x in records), "archived_numeric_near_optimum": sum(x.archived_float_near for x in records),
        "exact_vs_archived_near_optimum_disagreements": sum(x.archived_float_near != x.exact_near for x in records),
        "strict_signs_outside_half_region": sum(x.all_raw_signs and not x.half_product for x in records),
        "inside_half_region_but_not_near_optimum": sum(x.half_product and not x.exact_near for x in records),
        "near_optimum_but_outside_half_region": sum(x.exact_near and not x.half_product for x in records),
        "canonical_gauge_factor_sign_agreement_32_mean": sum(x.canonical_sign_agreement for x in records) / n,
        "chart_gauge_class_counts": dict(sorted(Counter(x.gauge for x in records).items())),
        "minimum_over_worlds_exact_min_product": str(min(x.exact_minimum_product for x in records)),
        "maximum_over_worlds_exact_min_product": str(max(x.exact_minimum_product for x in records)),
        "maximum_exact_objective_gap_approx": float(max(x.exact_gap for x in records)),
    }


def first_status(bits):
    first = next((i for i, b in enumerate(bits) if b), None)
    if first is None:
        return "never", False, False
    later_leave = any(not b for b in bits[first + 1:])
    later_reenter = any(not a and b for a, b in zip(bits[first:], bits[first + 1:]))
    return str(AGES[first]), later_leave, later_reenter


def entry_hist(columns):
    computed = [first_status(record) for record in columns]
    names = [str(a) for a in AGES] + ["never"]
    return {"first_saved_inside_histogram": {k: sum(row[0] == k for row in computed) for k in names},
            "with_later_saved_exit": sum(row[1] for row in computed),
            "with_later_saved_reentry": sum(row[2] for row in computed), "count": len(computed)}


def group_report(age_table, seeds, edges):
    events = ("half_product", "all_raw_signs", "exact_near")
    ages = {}
    for age in AGES:
        pool = [tw for s in seeds for tw in age_table[age][s]]
        pairs = [age_table[age][s] for s in seeds]
        ages[str(age)] = {
            "world_0": summary([tw[0] for tw in pairs], edges), "world_1": summary([tw[1] for tw in pairs], edges),
            "pooled_fit_worlds": summary(pool, edges), "paired_seed_count": len(seeds),
            "both_worlds": {ev: sum(all(getattr(w, ev) for w in group) for group in pairs) for ev in events},
        }
    through = {}
    for event in events:
        per = {w: [[bool(getattr(age_table[a][s][w], event)) for a in AGES] for s in seeds] for w in range(2)}
        both = [[all(x) for x in zip(a, b, strict=True)] for a, b in zip(per[0], per[1], strict=True)]
        through[event] = {
            "world_0": entry_hist(per[0]), "world_1": entry_hist(per[1]), "pooled_fit_worlds": entry_hist(per[0] + per[1]),
            "first_saved_age_with_both_worlds_inside": entry_hist(both),
            "paired_seeds_both_worlds_ever_observed_inside": sum(any(a) and any(b) for a, b in zip(per[0], per[1], strict=True)),
        }
    return {"by_age": ages, "through_saved_ages": through}


def run(fitter, prior):
    geo = fitter.original.make_geometry()
    started = perf_counter()
    prepared = fitter.prep(geo)
    tape, obs, unused_latents, attested = fitter.fit(geo, prepared)
    # No held-label construction or scorer is called. The generated source helper
    # retains latent variables internally to make its replay exactly match E534.
    del unused_latents, prepared
    need(attested == prior["attestation"] and len(tape) == 384 and attested["fixed_adam_steps"] == 768_000,
         "bitwise-exact-e534-pre-fit-and-snapshot-tape-replay")
    duration = perf_counter() - started
    tables = {}
    for graph in fitter.GRAPHS:
        edges = geo.graph(graph)
        tables[graph] = {}
        for arm in fitter.ARMS:
            slots = {age: {} for age in AGES}
            for seed in fitter.SEEDS:
                for w in range(2):
                    labels, initializers = obs[seed, graph, w]
                    chart = fitter.charts.observed_chart(geo.n, edges, labels, initializers["random"])
                    for age in AGES:
                        values = slots[age].setdefault(seed, [])
                        if graph == "disconnected" and w == 1:
                            left, right = (tape[seed, graph, h, arm][age] for h in range(2))
                            need(fitter.bits(left[0], right[0]) and left[1:] == right[1:], "paired-disconnected-bitwise-states")
                        state, loss, _ = tape[seed, graph, w, arm][age]
                        values.append(evaluate_state(state, loss, edges, labels, chart))
                        if graph == "disconnected" and w == 1:
                            need(values[0] == values[1], "same-disconnected-observed-gauge-and-region-decisions")
            tables[graph][arm] = group_report(slots, fitter.SEEDS, len(edges))
            for age in AGES:
                archived = prior["absolute"][graph][arm][str(age)]
                own = tables[graph][arm]["by_age"][str(age)]["pooled_fit_worlds"]
                need(own["archived_numeric_near_optimum"] == archived["near_optimum_world_count"] and
                     abs(own["strict_observed_edge_accuracy"] - archived["train"]["strict_edge_accuracy"]) <= 1e-15,
                     "original-e534-training-only-aggregate-parity")
    return {
        "study": STUDY, "generated_only": True, "only_original_training_observations_used": True, "held_evaluator_used": False,
        "e534_stage_sha256": E534_STAGE, "e534_source_manifest_sha256": E534_SOURCE, "e534_aggregate_sha256": E534_AGGREGATE,
        "e537_proof_stage_sha256": E537_STAGE, "unchanged_original_snapshot_tape_sha256": attested["fit_snapshot_tape_sha256"],
        "original_fit_inputs_sha256": attested["fit_inputs_sha256"], "original_start_tape_sha256": attested["matched_starts_sha256"],
        "numerical_runtime": np.__version__, "fit_cells_replayed": len(tape), "saved_states_checked": 1920, "observed_edges_per_state": 32,
        "both_observed_fit_worlds": True, "parents_and_training_metrics_verified": True,
        "exact_inclusive_half_threshold": str(HALF), "exact_inclusive_optimality_gap_threshold": str(TARGET),
        "finite_saved_age_membership_only": True, "continuous_adam_basin_or_convergence_claim": False,
        "replay_seconds": duration, "total_seconds": perf_counter() - started, "results": tables,
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--e534", required=True, type=Path)
    p.add_argument("--e537", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    fitter, prior = sources(a.e534, a.e537)
    record = dict(run(fitter, prior), protocol_sha256=sha256((HERE / "PROSPECTIVE_E544.md").read_bytes()).hexdigest())
    with a.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
