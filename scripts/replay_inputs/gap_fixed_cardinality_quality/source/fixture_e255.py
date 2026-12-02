"""Generated checks of E255 assignment, aggregate custody, and grade arithmetic."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import os

import numpy as np

from analyze_e209 import measures, paired, point
from common import HERE, digest, key, require, write
from control_e248 import shell_counts
from fixture_e248 import generated, negative
from grade import SEEDS, UNT
from grade_e255 import (design_e255, e248_gate, effects, pre_role, reconstruct_assignment,
                        replay_original, sealed_margins)
from layout_e248 import summarize_clocks
from verify_e248 import PIN_FIELDS, summarize


def generated_e248_terminals(parent, design, practical=True):
    cfg, _, models, e236, _, e248, shapes, census, peers, lock, _, roster = design
    shape_info = shell_counts(shapes)
    units = sum(row["logical_units"] for row in census.values())
    views, logical = e236["presentations"], e236["rows"]
    arms = {}
    admissible = {
        "go": True, "wire_opened": False, "projected_seconds": 250., "model_load_seconds": 3.,
        "peak_gpu": {"allocated_bytes": 150, "reserved_bytes": 200},
        "generated_canary": {"scalar_truth_table_exact": True, "full_stock_choice_tie_exact": True,
                             "masked_id_bitwise_invariant": True, "unmasked_positive": True,
                             "future_causal_bitwise_invariant": True, "max_stock_label_logit_difference": 0.},
        "max_generated_wall_seconds_by_shape": {k: .1 for k in census},
        "prospective_call_bound_by_shape": {k: 2 * batches + (e248["timing_pairs"] + 1) *
            sum(census[k][m]["physical_batches"] for m in ("one_view", "mirrored")) for k, batches in shape_info.items()},
    }

    def exact(n):
        return {"compared": n, "bitwise_exact": n, "independent_float32_bit_check": True}

    for slot, tag in enumerate(roster):
        folder = parent / str(slot)
        folder.mkdir()
        pins = dict(zip(PIN_FIELDS, (e248["study"], tag, e236["base_role_source_sha256"],
                                     e236["historical_e209_score_sha256"], lock["e248_lock_sha256"]), strict=True))
        admit = write(folder / "generated-admission.json", {**pins, **admissible})
        clocks = {
            mode: [(base + i * .1, [(base / 65, base / 99)] * units) for i in range(e248["timing_pairs"])]
            for mode, base in (("one_view", 2.), ("mirrored", 3.5 if practical else 2.))
        }
        timing = summarize_clocks(clocks, logical)
        timing.update(paired_sweeps=e248["timing_pairs"], matched_logical_units_per_sweep=units,
                      logical_requests_per_sweep=logical, all_timed_focal_views_exact_on_every_repeat=True,
                      practical_saturated_throughput_passed=practical)
        data = {
            **pins,
            "runtime": cfg["runtime"], "adapter_sha256": models[tag]["adapter_sha256"],
            "generated_admission_sha256": admit, "historical_checkpoint_score_sha256": str(slot + 1) * 64,
            "source_labels_or_direction_assignments_opened": False, "per_case_values_written": False,
            "historical_layout_batches_by_shape": shape_info, "reference": exact(views),
            "peer_regroup": {"all_views": exact(views), "changed_peers": exact(peers),
                             "preserved_peers": exact(views - peers),
                             "all_views_by_shape": {f"{w}/{b}": exact(b * n) for (w, b), n in shapes.items()},
                             "width_cardinality_physical_row_tokens_positions_preserved": True},
            "schedules_by_shape": census,
            "schedule_exact": {"one_view": exact(logical), "mirrored": exact(views)},
            "timing": timing, "semantic_quality_graded": False, "singleton_latency_measured": False,
            "peak_gpu": admissible["peak_gpu"],
        }
        agg = write(folder / "aggregate.json", data)
        t = folder / "terminal.json"
        pin = write(t, {**pins, "status": "sealed-complete", "aggregate_sha256": agg, "elapsed_seconds": 130.})
        arms[tag] = (str(t), pin)
    summary = parent / "e248-summary.json"
    terminals = list(arms.values())
    summarize(SimpleNamespace(terminal=terminals, output=summary))
    return terminals, summary, digest(summary)


def custody_check(design):
    with TemporaryDirectory(prefix="e255-generated-custody-") as tmp:
        parent = Path(tmp)
        for name in ("passing", "not-practical"):
            (parent / name).mkdir()
        good, path, pin = generated_e248_terminals(parent / "passing", design)
        require(set(e248_gate(good, path, pin, design)) == set(design[-1]), "all exact arms should admit generated pre-role")
        no_gain, p2, s2 = generated_e248_terminals(parent / "not-practical", design, practical=False)
        negative(lambda: e248_gate(no_gain, p2, s2, design))
        negative(lambda: e248_gate([*good[:2], good[1]], path, pin, design))
        negative(lambda: e248_gate(good, path, "1" * 64, design))
        all_correct_timing_changed_pin = [(good[0][0], "a" * 64), *good[1:]]
        with patch("grade_e255.authenticate", side_effect=AssertionError("opened history before E248")) as opened:
            args = SimpleNamespace(terminal=all_correct_timing_changed_pin, e248_summary=(str(path), pin))
            negative(lambda: pre_role(args, design))
            require(opened.call_count == 0, "bad E248 terminal accessed E209 historical data")


def grade_math(design):
    cfg, e209, _, e236, source, e248, shapes, census, peers, lock, _, roster = design
    orders = reconstruct_assignment(generated(source["width_buckets"]), source, e236, e248, shapes, census, peers)
    require(orders.shape == (384,) and len(set(orders)) == 2, "full generated schedule did not cover both orders")
    y = np.array([1, -1, 1, 1, -1, -1])
    f = np.array([[4., 2.], [0., -2.], [2., 2.], [-4., 0.], [1., -1.], [-1., 1.]])
    order = np.array([0, 1, 0, 1, 0, 1])
    given = {"hashed_one_view_raw_as_timed": np.array([4., 2., 2., 0., 1., -1.]),
             "hashed_one_view_corrected": np.array([2., 4., 0., 2., -1., 1.]),
             "mirrored_pool": np.array([1., 1., 0., -2., 1., -1.])}
    out = sealed_margins(f, 2., order)
    require(all(np.array_equal(out[k], v) for k, v in given.items()), "sealed assigned-order and offset algebra changed")
    draws = np.random.default_rng(255123).integers(len(y), size=(96, len(y)))
    scored = effects(out, y, draws, lock)
    require(scored == effects({k: -v for k, v in out.items()}, -y, draws, lock),
            "candidate relabeling changes accuracy, tie, or binary NLL evidence")
    ties = scored["hashed_one_view_corrected"]["tie_effects"]
    require(ties["one_view_ties"] == ties["mirror_ties"] == ties["both_tied"] == 1,
            "strict exact tie did not abstain")
    equiv = effects({k: given["mirrored_pool"] for k in given}, y, draws, lock)
    require(equiv["hashed_one_view_corrected"]["paired_accuracy_equivalence_passed"] is True
            and scored["hashed_one_view_corrected"]["paired_accuracy_equivalence_passed"] is False,
            "paired equivalence pass and fail control did not separate")

    # Rebuild the original seven-arm aggregate fields on an unrelated synthetic cohort.
    tags = [key(c) for c in cfg["checkpoints"]]
    rng = np.random.default_rng(255077)
    source_data = {tag: rng.integers(-11, 11, size=(16, 2)).astype(float) for tag in tags}
    offsets = {tag: j * .125 for j, tag in enumerate(tags)}
    truth = np.array([1., -1.] * 8)
    assignment = np.array([True, False, True, False] * 4)
    near = np.array([True, True, False, False] * 4)
    tiny_lock = {**e209, "bootstrap": {**e209["bootstrap"], "draws": 128}}
    measured = {tag: measures(z, offsets[tag], truth, assignment) for tag, z in source_data.items()}
    reports = {t: point(c) for t, c in measured.items()}
    st, old = paired(measured, tiny_lock)
    arms = {"untouched": reports[UNT]}
    for arm in ("kam", "dot"):
        fixed = [measured[f"{seed}-lower_lr_kl05-{arm}"] for seed in SEEDS]
        arms[arm] = point({m: np.concatenate([f[m] for f in fixed]) for m in fixed[0]})
    original = {"checkpoint_summary": reports, "arm_summary": arms, "matched_raw_order_confirmation": st,
                "prospective_one_pass_calibration": old, "nearest_reference": .5}
    replay_original(source_data, offsets, truth, assignment, near, tiny_lock, original)
    negative(lambda: replay_original(source_data, offsets, truth, assignment, near, tiny_lock,
                                     {**original, "nearest_reference": .49}))
    return len(orders), len(roster)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    design = design_e255()
    custody_check(design)
    cases, arms = grade_math(design)
    print("E255 generated fixture", write(a.output, {
        "generated_only": True, "full_opaque_schedule_requests_verified": cases, "fixed_arms": arms,
        "tampered_terminal_cannot_reach_e209": True, "practical_gate_required_for_pre_role": True,
        "calibrated_and_raw_orientation_exact": True, "candidate_relabeling_and_strict_tie_checked": True,
        "accuracy_equivalence_positive_and_negative_checks": True,
        "inherited_seven_arm_grade_replay_and_mismatch_checked": True,
        "score_lock_sha256": digest(HERE / "SCORE_LOCK_E255.json"),
    }))
