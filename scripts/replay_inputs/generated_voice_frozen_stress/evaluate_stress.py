"""Join a frozen prediction receipt to stress truth and summarize verified atomic margins."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from build_stress import LOCK, checked, roster, sha, spec
from score import MODES, precheck

TIE = 1e-10
FLOAT_MARGIN_TOLERANCE = 2e-5


def positions(labels):
    units = sorted({row["unit"] for row in labels})
    names = tuple(roster())
    counts = np.full((len(units), len(names), 2, 2, 2), -1, dtype=int)
    u, s = {name: i for i, name in enumerate(units)}, {name: i for i, name in enumerate(names)}
    for i, row in enumerate(labels):
        offset = (u[row["unit"]], s[row["scene"]], int(row["voice_origin"] == "by_passive"),
                  int(row["role"] == "other"), int(row["layout_origin"] == "other_first"))
        if counts[offset] != -1:
            raise ValueError("scorekeeper repeated a stress cell")
        counts[offset] = i
    if counts.shape != (24, 22, 2, 2, 2) or set(counts.ravel()) != set(range(len(labels))):
        raise ValueError("scorekeeper lacks exact stress tile coverage")
    return counts, names


def stat(array):
    return {"mean": float(array.mean()), "by_seed": array.reshape(len(array), -1).mean(axis=1).tolist()}


def this_panel(values, expected):
    answered = abs(values) > TIE
    high = abs(values) >= math.log(9)
    mirror = np.abs(values[..., 0] + values[..., 1])
    has_truth = bool((expected != 0).all())
    if not has_truth and bool((expected != 0).any()):
        raise ValueError("stress panel mixes defined and unanswerable targets")
    correct = (np.sign(values) == expected[None, ...]) & answered if has_truth else ~answered
    result = {"rows": int(expected.size), "units": int(expected.shape[0]), "valid_target": has_truth,
              "row_accuracy_or_correct_abstention": stat(correct), "row_coverage": stat(answered),
              "strict_unit_accuracy_or_correct_abstention": stat(correct.all(axis=(-1, -2, -3))),
              "active_origin_strict": stat(correct[:, :, 0].all(axis=(-1, -2))),
              "passive_origin_strict": stat(correct[:, :, 1].all(axis=(-1, -2))),
              "mirror_antisymmetry_absolute_max": float(mirror.max()),
              "role_complement_when_both_answered": stat((answered[..., 0, :] & answered[..., 1, :]) &
                                                         (np.sign(values[..., 0, :]) == -np.sign(values[..., 1, :])))}
    if not has_truth:
        result["invalid_high_margin_row_fraction_at_log9"] = stat(high)
        result["invalid_high_margin_mirror_consistency_fraction"] = stat(high.all(axis=-1) & (mirror <= FLOAT_MARGIN_TOLERANCE) &
                                                                        (np.sign(values[..., 0]) == -np.sign(values[..., 1])))
        result["invalid_raw_abs_logit_max"] = float(abs(values).max())
    return result


def summarize_atomic(tensors):
    output = {}
    for mode, head in tensors.items():
        output[mode] = {}
        for name, values in head.items():
            if values.shape != (5, 2, 2, 2):
                raise ValueError("atomic reader feature grid drifted")
            groups = {}
            for e, v, r in itertools.product(range(2), repeat=3):
                key = "/".join(("match" if e else "nonmatch", "passive" if v else "active", "other" if r else "actor"))
                chosen = values[:, e, v, r]
                groups[key] = {"mean_signed_correct_margin": float(chosen.mean()), "min_signed_correct_margin": float(chosen.min()),
                               "max_signed_correct_margin": float(chosen.max()), "signed_margin_by_frozen_seed": chosen.tolist()}
                if e == 0:
                    groups[key]["mean_signed_contribution_in_reversed_filler"] = float(-chosen.mean())
            output[mode][name] = groups
    return output


def algebra_check(arrays, atomic, indexed, names, expected):
    report = {}
    for shape, count, mix in (("len16_balanced", 16, "balanced"), ("len32_balanced", 32, "balanced"),
                              ("len32_all_active", 32, "all_active"), ("len32_all_passive", 32, "all_passive"),
                              ("pos_middle_near0", 8, "balanced")):
        s = names.index(shape)
        active_count = count if mix == "all_active" else 0 if mix == "all_passive" else count // 2
        passive_count = count - active_count
        # Atomic margins are signed relative to the correct answer in the record's own grammar.
        match = atomic[:, 1, :, :]
        reversed_filler = active_count * atomic[:, 0, 0, :] + passive_count * atomic[:, 0, 1, :]
        expect = (match - reversed_filler[:, None, :]) / (count + 1)
        observed = arrays[:, indexed[:, s]] * expected[:, s][None, ...]
        error = float(np.max(abs(observed - expect[:, None, :, :, None])))
        if error > FLOAT_MARGIN_TOLERANCE:
            raise ArithmeticError("observed pooled score disagrees with frozen atomic contribution model")
        report[shape] = {"atomic_pooling_prediction_max_abs_error": error,
                         "signed_margin_min": float(observed.min()), "signed_margin_max": float(observed.max())}
    return report


def compare_interventions(arrays, indexed, names, expected):
    base = names.index("pos_middle_near0")
    initial = arrays[:, indexed[:, base]]
    result = {"near_key_max_delta_by_position": {}, "position_shift_max_delta_against_middle": {}}
    for place in ("first", "middle", "last"):
        far = arrays[:, indexed[:, names.index(f"pos_{place}_near0")]]
        for number in (4, 8):
            near = arrays[:, indexed[:, names.index(f"pos_{place}_near{number}")]]
            delta = float(abs(far - near).max())
            result["near_key_max_delta_by_position"][f"{place}_near{number}"] = delta
            if delta != 0:
                raise ArithmeticError("ignored nonmatch key spelling changes a frozen head score")
        result["position_shift_max_delta_against_middle"][place] = float(abs(far - initial).max())
    swap = names.index("reference_swap")
    revised = arrays[:, indexed[:, swap]]
    flips = ((abs(initial) > TIE) & (abs(revised) > TIE) & (np.sign(initial) == -np.sign(revised)))
    both = (np.sign(initial) == expected[:, base][None]) & (np.sign(revised) == expected[:, swap][None])
    result["key_swap_exact_flip_and_correct_both_targets_per_unit"] = stat((flips & both).all(axis=(-1, -2, -3)))
    result["key_swap_slot_prediction_flip_row_fraction"] = stat(flips)
    return result


def run(src, stage, seal, reg, out):
    settings = spec()
    pre = precheck(reg)
    blind = json.loads(checked(stage / "manifest.json", seal))
    if (blind["protocol_sha256"] != LOCK or blind["precheck_sha256"] != pre or blind["frozen_checkpoint_count"] != 40
            or blind["original_unchanged_fit_receipt"] != settings["original_lock"]["fit_selection_sha256"]
            or blind["opened_stress_truth_during_score"] or blind["trained_after_initial_study"]):
        raise ValueError("frozen matched score receipt mismatch")
    checked(stage / "scores.npz", blind["scores_sha256"])
    with np.load(stage / "scores.npz", allow_pickle=False) as store:
        scores = {key: store[key] for key in store.files}
    if len(set(scores["row_ids"].tolist())) != 4224 or blind["original_compatible_reader_rows"] != 1536:
        raise ValueError("sealed cohort or original input compatibility changed")
    # Open stress truth only after checking the separate pre-label scoring commitment and output bytes.
    manifest = json.loads(checked(src / "manifest.json", blind["data_manifest_sha256"]))
    truth_meta = manifest["files"]["truth.jsonl"]
    truth = {row["id"]: row for row in map(json.loads, checked(src / "truth.jsonl", truth_meta["sha256"]).splitlines())}
    if set(truth) != set(scores["row_ids"].tolist()) or len(truth) != truth_meta["rows"]:
        raise ValueError("new labels are not the exact previously scored stress rows")
    labels = [truth[id_] for id_ in scores["row_ids"].tolist()]
    indexed, names = positions(labels)
    signed = np.asarray([0 if x["gold_slot"] is None else 1 if x["gold_slot"] == 0 else -1 for x in labels], dtype=np.int8)
    expected = signed[indexed]
    scope_matches = np.array_equal(scores["accepted"], signed != 0)
    if not scope_matches or not np.array_equal(scores["exact_product_oracle"], signed):
        raise ValueError("printed-key guard or typed product reference implementation disagrees with independently vetted scope")
    original = settings["original_lock"]
    cells, seeds = original["full_and_marked_cells"], original["paired_seeds"]
    method, atomic, paired = {}, {}, {}
    for mode in MODES:
        method[mode], paired[mode] = {}, {}
        for key in cells:
            raw = np.stack([scores[f"{mode}|{key}|{seed}"] for seed in seeds])
            if not np.isfinite(raw).all() or raw.shape != (5, 4224):
                raise ValueError("misformed raw frozen score matrix")
            method[mode][key] = {name: this_panel(raw[:, indexed[:, i]], expected[:, i]) for i, name in enumerate(names)}
            paired[mode][key] = compare_interventions(raw, indexed, names, expected)
    for mode in ("full", "marked"):
        atomic[mode] = {cell: np.stack([scores[f"atomic_{mode}|{cell}|{seed}"] for seed in seeds]) for cell in cells}
    exact_oracle = {name: this_panel(scores["exact_product_oracle"][None, indexed[:, i]], expected[:, i]) for i, name in enumerate(names)}
    both_cell = "silu_q_silu_k"
    raw_both = np.stack([scores[f"full_raw|{both_cell}|{seed}"] for seed in seeds])
    algebra = algebra_check(raw_both, atomic["full"][both_cell], indexed, names, expected)
    result = {"protocol": settings["protocol"], "protocol_sha256": LOCK, "preregistration_sha256": pre,
              "blind_sha256": seal, "source_data_manifest_sha256": blind["data_manifest_sha256"],
              "original_checkpoint_receipt_sha256": original["fit_selection_sha256"], "unchanged_fits_used": 40,
              "used_new_fit": False, "model_nominal_invalid_threshold_logit": math.log(9),
              "scope_guard_matched_all_generated_validity_labels": bool(scope_matches), "valid_rows": int(np.count_nonzero(signed)),
              "invalid_rows": int(np.count_nonzero(signed == 0)), "total_seed_count": len(seeds), "base_units": indexed.shape[0],
              "exact_key_counts_by_scenario": {name: sorted(set(scores["key_count"][indexed[:, i]].ravel().tolist())) for i, name in enumerate(names)},
              "metrics": method, "exact_typed_product_oracle": exact_oracle, "paired_interventions": paired,
              "atomic_score_readback": summarize_atomic(atomic), "both_silu_full_atomic_pooling_readback": algebra}
    with out.open("x") as stream:
        stream.write(json.dumps(result, sort_keys=True, indent=2) + "\n")


def fixture():
    indicators = np.array([[[[[3.0, -3.0], [-3.0, 3.0]], [[-3.0, 3.0], [3.0, -3.0]]]]])
    no_truth = np.zeros(indicators.shape[1:], dtype=int)
    a = this_panel(indicators, no_truth)
    assert a["invalid_high_margin_row_fraction_at_log9"]["mean"] == 1 and a["invalid_high_margin_mirror_consistency_fraction"]["mean"] == 1
    assert a["strict_unit_accuracy_or_correct_abstention"]["mean"] == 0 and a["mirror_antisymmetry_absolute_max"] == 0
    assert this_panel(indicators * 0, no_truth)["strict_unit_accuracy_or_correct_abstention"]["mean"] == 1


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "stage", "preregistration", "out"):
        p.add_argument(f"--{key}", type=Path)
    p.add_argument("--sealed")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        fixture()
        print("Generated decisive but unsafe mirrored negative and explicit abstention fixtures passed")
    elif all((a.source, a.stage, a.preregistration, a.out, a.sealed)):
        run(a.source, a.stage, a.sealed, a.preregistration, a.out)
    else:
        p.error("expected exact blind score seal and aggregate destination")
