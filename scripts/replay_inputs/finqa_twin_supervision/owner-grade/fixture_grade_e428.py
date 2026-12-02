"""Generated-only admission and independent metric replay for owner grading."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import grade_e428 as grade
from e424_features import NATIVE
from e424_io import Stop, digest, encode, stable_json, write_new
from metrics_e428 import AXES, BACKGROUND, BASE, GENUINE, SEEDS, decision, measure, stable_ranks


def rejects(call, reason):
    try:
        call()
    except Stop as e:
        assert str(e) == reason, str(e)
    else:
        raise AssertionError(f"expected {reason}")


def exact_decision_bounds():
    def interval(point, lower, n=4):
        return {"point_pp": point, "per_seed_pp": [1.] * n + [0.] * (5 - n),
                "fixed_seed_report_cluster95_pp": [lower, 20.], "crossed_report_seed_cluster95_pp": [-90., 90.]}

    base, rival, control = interval(0., -1.999), interval(5., .01), interval(3., .01)
    assert decision(base, rival, control)["passes"]
    for a, b, c in [(interval(100., -2.), rival, control), (base, interval(4.999, .01), control),
                    (base, interval(5., 0.), control), (base, interval(5., .001, 3), control),
                    (base, rival, interval(2.999, 1.)), (base, rival, interval(3., 0.)),
                    (base, rival, interval(3., .001, 3))]:
        assert decision(a, b, c)["passes"] is False


def generate_data():
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    offsets = np.arange(0, 51, 5, dtype=np.int64)
    gold = [{0, 1}, {0, 2}] * 4 + [{0, 1, 2, 3, 4}, {0}]
    groups = (0, 0, 0, 0, 1, 1, 2, 2, 3, 3)
    baseline = np.array([[5., 4., 4., 3., 2.]] * 9 + [[5., 4., 3., 2., 1.]])
    genuine = np.array([[5., 4., -1., 3., 2.], [5., -1., 4., 3., 2.]] * 4 + baseline[-2:].tolist())
    methods = {BASE: baseline, GENUINE: genuine, BACKGROUND: baseline}
    scores = np.stack([methods[m].ravel() for m, _ in AXES]).astype(np.float32)
    orders = stable_ranks(scores, offsets)
    for logit, ranking in zip(scores, orders, strict=True):
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            assert ranking[lo:hi].tolist() == sorted(range(hi - lo), key=lambda x: (-float(logit[lo + x]), x))
    return scores, orders, offsets, gold, groups, pairs


def metric_replay(data):
    scores, orders, offsets, gold, groups, pairs = data
    result = measure(scores, orders, offsets, gold, groups, pairs, scores.astype(np.float64), draws=100)
    odds = "genuine_twin_minus_nll_only"
    strict = result["twins"]["paired"]["strict_exclusive"][odds]
    joint = result["twins"]["paired"]["strict_and_complete_at_3"][odds]
    swap = result["twins"]["paired"]["crossover_complete_at_3"][odds]
    ordinary = result["ordinary"]["paired"]["complete_at_3"][odds]
    assert result["decision"]["passes"]
    assert strict["point_pp"] == joint["point_pp"] == swap["point_pp"] == 100.
    assert mirror_sums(result, "complete_at_3", BASE) == [9.] * 5 and ordinary["point_pp"] == 0.
    assert result["diagnostics"]["exact_twin_endpoint_margin_ties"][BASE]["sum_by_seed"] == [4.] * 5
    assert result["diagnostics"]["weakest_exclusive_raw_logit_margin"][BASE]["pooled_q05_median_q95"] == [0.] * 3
    assert result["twins"]["fp64_stress"]["strict_exclusive"][odds]["adverse"]["point_pp"] == 0.
    assert strict["fixed_seed_report_cluster95_pp"] == strict["crossed_report_seed_cluster95_pp"] == [100., 100.]
    assert strict["leave_one_report_component_range_pp"] == [100., 100.]
    original = {"ordinary": {"scores": {}}, "twin": {"scores": {}}}
    ordinary_map = {"complete@3": "complete_at_3", "recall@3": "recall_at_3",
                    "complete@5": "complete_at_5", "recall@5": "recall_at_5"}
    native_twin_map = {"twin_strict_exclusive": "strict_exclusive", "twin_strict_and_complete@3": "strict_and_complete_at_3"}
    for old, new in ordinary_map.items():
        original["ordinary"]["scores"][old] = {"true": {"row_score_sums_by_seed": mirror_sums(result, new, BASE)}}
    for old, new in native_twin_map.items():
        sums = result["twins"]["scores"][new][BASE]["sum_by_seed"]
        original["twin"]["scores"][old] = {"true": {"row_score_sums_by_seed": sums.copy()}}
    assert len(grade.parent_counts(result, original)) == 6
    original["twin"]["scores"]["twin_strict_exclusive"]["true"]["row_score_sums_by_seed"][0] = 1.
    rejects(lambda: grade.parent_counts(result, original), "e428-owner-original-baseline-counts")
    return result


def mirror_sums(result, metric, arm):
    return result["ordinary"]["scores"][metric][arm]["sum_by_seed"].copy()


def shape_replay(root, data):
    scores, orders, offsets, *_ = data
    extent = scores.shape[1]
    old_values = np.zeros((len(grade.PARENT_AXES), extent), dtype=np.float32)
    old_values[grade.PARENT_ROWS] = scores[grade.BASE_ROWS]
    old_order = stable_ranks(old_values, offsets)
    folder = root / "numeric"
    folder.mkdir(mode=0o700)
    buffer = BytesIO()
    np.savez(buffer, scores=scores, candidate_indptr=offsets, ranked_ordinals=orders)
    h = write_new(folder / "ranking.private.npz", buffer.getvalue())
    opened = grade.load_scores(folder, {"ranking_sha256": h}, AXES, 10, extent)
    grade.check_base_arrays(opened, (old_values, offsets, old_order))
    altered = old_values.copy()
    idx = grade.PARENT_ROWS[-1]
    altered[idx, 0] = np.nextafter(altered[idx, 0], np.float32(np.inf))
    unchanged_order = stable_ranks(altered, offsets)
    assert np.array_equal(unchanged_order, old_order)
    rejects(lambda: grade.check_base_arrays(opened, (altered, offsets, unchanged_order)),
            "e428-owner-baseline-full-array-bitwise-replay")


def fake_seal(stopped):
    noop = digest(b"generated-static-placeholder")
    cols = {"complete_at_3": .7, "recall_at_3": .8, "positive_nll": .5,
            "strict_exclusive_both": .6, "strict_and_complete_at_3": .4}
    trials = []
    for arm in (GENUINE, BACKGROUND):
        for lam in grade.LAMBDAS:
            for seed in SEEDS:
                values = {**cols, "complete_at_3": .65 if stopped else .7}
                trials.append({"arm": arm, "lambda": lam, "seed": seed, **values})
    again = [{"seed": s, "weights_bit_exact": True, "tuning_logits_bit_exact": True,
              "selected_tuning_metrics_exact": True, "archived_state_sha256": noop,
              "state_arrays_sha256": noop, "tuning_logits_sha256": noop} for s in SEEDS]
    exposures = [{"seed": s, "updates": 256, "query_exposures": 8154, "active_query_exposures": 1300,
                  "batches_with_twin": 249, "directed_comparisons": 1600, "update_tape_sha256": noop,
                  "parent_full_tape_sha256": noop, "auxiliary_roster_sha256": noop} for s in SEEDS]
    product = {"study": grade.E428_STUDY, "protocol_sha256": grade.PROTOCOL, "driver_sha256": grade.DRIVER,
               "pre_fit_stage_sha256": grade.PRE_FIT, "parent_stage_sha256": grade.PARENT_STAGE,
               "parent_selection_sha256": grade.PARENT_SELECTION, "native_dev_opened": False,
               "runtime": dict(grade.RUNTIME), "schedule": dict(grade.NATIVE_SCHEDULE), "states": [],
               "status": grade.STOPPED if stopped else grade.SELECTED, "chosen_lambda": None if stopped else .125,
               "base_replay": again, "matched_exposure": exposures,
               "tuning_nll_only": [{"seed": s, **cols} for s in SEEDS], "tuning_grid": trials}
    for role in ("fit", "tuning"):
        numeric = {k: noop for k in grade.DEV_PINS | {"owner_label_receipt_sha256"}}
        numeric.update(source_safe_sha256=NATIVE[role].source, blind_input_sha256=NATIVE[role].wire)
        product[role] = {"numeric": numeric, "twin_role_receipt_sha256": grade.ROLE_TWINS[role]}
    return product


def guard_replay(root):
    choice = fake_seal(stopped=False)
    assert grade.check_selection_choice(choice) == .125
    changed = deepcopy(choice)
    changed["chosen_lambda"] = .25
    rejects(lambda: grade.check_selection_choice(changed), "e428-owner-tuning-choice")
    stopped = fake_seal(stopped=True)
    assert grade.check_selection_choice(stopped) is None
    folder = root / "stopped"
    folder.mkdir(mode=0o700)
    stop_pin = write_new(folder / "selection.safe.json", encode(stopped))
    staged = SimpleNamespace(fit_dir=folder, fit_sha256=stop_pin, fit_job_id="53859820", rank_job_id=None,
                             grade_job_id=None, grade_stage_sha256=digest(b"generated-stage"), output=root / "safe.json")
    with patch.object(grade, "verify_grade_stage"), patch.object(grade, "load_rank_pair",
                                                                side_effect=AssertionError("rank opened on stop")), patch.object(
        grade, "source", side_effect=AssertionError("owner targets opened on stop")
    ):
        h = grade.run(staged)
    outcome = stable_json(staged.output.read_bytes())
    assert digest(staged.output.read_bytes()) == h
    assert outcome["status"] == "stopped-on-tuning-guard" and outcome["decision"] is None
    assert outcome["owner_support_keys_opened"] is False and outcome["native_ranks_opened"] is False


def test(root):
    exact_decision_bounds()
    data = generate_data()
    result = metric_replay(data)
    shape_replay(root, data)
    guard_replay(root)
    return {"study": "kam-e428-generated-owner-grade-v1", "scope": "generated only",
            "frozen_dual_gate_boundary_checks": True, "native_order_stable_tie_replayed": True,
            "tied_baseline_ordinary_complete_and_strict_failure": True,
            "generated_strict_genuine_gain_pp": result["twins"]["paired"]["strict_exclusive"][
                "genuine_twin_minus_nll_only"]["point_pp"],
            "baseline_full_array_ulp_tamper_rejected": True, "original_strict_sums_tamper_rejected": True,
            "paired_and_crossed_report_intervals_replayed": True, "adverse_fp64_tie_bound_exercised": True,
            "tuning_stop_leaves_full_held_ingress_closed": True, "native_data_opened": False}


if __name__ == "__main__":
    with TemporaryDirectory() as place:
        print(encode(test(Path(place).resolve())).decode("ascii"), end="")
