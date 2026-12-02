"""Exact two-layout offset fitting, prediction sealing and owner-local aggregate grading."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
import re

import numpy as np


STUDY = "kam-e352-cross-benchmark-letter-offset-v1"
PROTOCOL = "729df654a49f64542deb6b5abbb4dab74c22a536f809d82c9ba1c1a4cc8a267a"
REGISTRY = "379f892c81f8141e230b9e8776c1a49478267e32a3de9a656c9ef4e04f126d52"
PARENT = {
    "quartz": "33411c79a7a08ca72720734050f11b99ddf80ecea65af6cea0952bb9ffc7ce8e",
    "piqa": "07b994520bc9b89f047955291043b074ec2843c93977599bae672b151de6db8e",
}
ROWS = {"quartz": 384, "piqa": 1838}
GROUPS = {"quartz": 41, "piqa": 1801}
SEEDS = (731201, 731211, 731221)
PAIRS = ((1, 2), (3, 4), (5, 6))
DRAWS = 8192
DIRECTIONS = {"quartz-to-piqa": ("quartz", "piqa", 352346),
              "piqa-to-quartz": ("piqa", "quartz", 352334)}
SIGNED_MODES = ("displayed_logits", "displayed_gaps", "aligned_original_gaps")
READOUTS = ("native", "mirror", "fair_one_view", "both")
BOOT_OBSERVATIONS = tuple(f"{stage}_{view}" for stage in ("raw", "corrected") for view in READOUTS) + (
    "pooled", "midpoint_both", "raw_both_strict", "corrected_both_strict",
)
BOOT_METRICS = BOOT_OBSERVATIONS + tuple(f"gain_{view}" for view in READOUTS) + ("gain_both_strict",)
FAMILIES = ("untouched", "KAM", "dot", "KAM_minus_dot")
HEX = re.compile(r"[0-9a-f]{64}")
F32_MAX = float(np.finfo(np.float32).max)


def require(value, name):
    if not value:
        raise ValueError(name)


def is_pin(value):
    return type(value) is str and HEX.fullmatch(value) is not None


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode()


def commitment(value):
    return sha256(canonical_bytes(value)).hexdigest()


def _hashed(receipt):
    require("receipt_sha256" not in receipt, "E352_receipt_already_sealed")
    return {**receipt, "receipt_sha256": commitment(receipt)}


def _sealed(value):
    return (type(value) is dict and is_pin(value.get("receipt_sha256"))
            and commitment({k:v for k,v in value.items() if k != "receipt_sha256"}) == value["receipt_sha256"])


def sequence(value, size):
    return (isinstance(value, (tuple, list, np.ndarray))
            and (not isinstance(value, np.ndarray) or value.ndim > 0) and len(value) == size)


def ratio(value):
    return [value.numerator, value.denominator]


def restore(values):
    require(type(values) is list and len(values) == 2 and all(type(v) is int for v in values)
            and values[1] > 0 and values[1] & (values[1] - 1) == 0
            and values[1].bit_length() <= 1200 and values[0].bit_length() <= 1250,
            "E352_invalid_exact_offset_ratio")
    value = Fraction(*values)
    require(ratio(value) == values and abs(value) <= 4 * F32_MAX, "E352_noncanonical_exact_ratio")
    return value


def score_number(value):
    require(type(value) in (int, float) or
            (isinstance(value, (np.integer, np.floating)) and not isinstance(value, np.bool_)),
            "E352_score_not_numeric")
    try:
        binary64 = float(value)
    except OverflowError as error:
        raise ValueError("E352_score_outside_numeric_range") from error
    require(isfinite(binary64) and abs(binary64) <= 4 * F32_MAX, "E352_score_outside_numeric_range")
    if type(value) is int or isinstance(value, np.integer):
        return Fraction(int(value))
    return Fraction.from_float(binary64)


def _gaps(values, n, encoding):
    require(encoding in SIGNED_MODES and sequence(values, 7), "E352_seven_checkpoint_scores_required")
    slots = []
    for records in values:
        require(sequence(records, n), "E352_full_dataset_score_count_required")
        out = []
        for item in records:
            require(sequence(item, 2), "E352_native_and_mirror_required")
            if encoding == "displayed_logits":
                require(all(sequence(view, 2) for view in item), "E352_malformed_A_B_logits")
                gaps = tuple(score_number(view[0]) - score_number(view[1]) for view in item)
                require(all(abs(g) <= 2 * F32_MAX for g in gaps), "E352_displayed_logit_gap_overflow")
            else:
                native, mirror = map(score_number, item)
                gaps = (native, -mirror) if encoding == "aligned_original_gaps" else (native, mirror)
                require(all(abs(g) <= 2 * F32_MAX for g in gaps), "E352_displayed_gap_overflow")
            out.append(gaps)
        slots.append(tuple(out))
    return tuple(slots)


def _gap_pin(gaps):
    return commitment([[[ratio(x), ratio(y)] for x, y in slot] for slot in gaps])


def _roles(direction):
    require(type(direction) is str and direction in DIRECTIONS, "E352_unregistered_transfer_direction")
    return DIRECTIONS[direction]


def _median(gaps):
    centers = sorted((native + mirror) / 2 for native, mirror in gaps)
    n = len(centers)
    lower, upper = centers[(n - 1) // 2], centers[n // 2]
    return {"median": ratio((lower + upper) / 2),
            "lower_median_endpoint": ratio(lower), "upper_median_endpoint": ratio(upper)}


def _fit_donor(values, *, direction, source_sha256, n, encoding):
    donor, _, _ = _roles(direction)
    require(is_pin(source_sha256), "E352_donor_source_sha256_required")
    gaps = _gaps(values, n, encoding)
    return _hashed({
        "study": STUDY, "protocol_sha256": PROTOCOL, "checkpoint_registry_sha256": REGISTRY,
        "type": "label_free_donor_offset", "direction": direction,
        "donor": donor, "rows_per_slot": n, "donor_parent_aggregate_sha256": PARENT[donor],
        "donor_input_sha256": source_sha256, "donor_exact_gap_projection_sha256": _gap_pin(gaps),
        "score_order": "original-mirrored displayed A-minus-B",
        "slot_offsets": [{"slot": slot, **_median(rows)} for slot, rows in enumerate(gaps)],
        "donor_labels_used": False, "recipient_scores_or_labels_used_to_fit": False,
    })


def fit_donor(donor_logits, *, direction, source_sha256, encoding="displayed_logits"):
    """Seal donor medians using one complete unlabeled 7 × N × 2-layout panel."""
    donor, _, _ = _roles(direction)
    return _fit_donor(donor_logits, direction=direction, source_sha256=source_sha256,
                      n=ROWS[donor], encoding=encoding)


def _offsets(seal, direction, donor_n):
    donor, _, _ = _roles(direction)
    require(_sealed(seal) and seal.get("study") == STUDY and seal.get("protocol_sha256") == PROTOCOL
            and seal.get("checkpoint_registry_sha256") == REGISTRY
            and seal.get("type") == "label_free_donor_offset" and seal.get("direction") == direction
            and seal.get("donor") == donor and seal.get("donor_parent_aggregate_sha256") == PARENT[donor]
            and type(seal.get("rows_per_slot")) is int and seal["rows_per_slot"] == donor_n
            and is_pin(seal.get("donor_input_sha256")) and is_pin(seal.get("donor_exact_gap_projection_sha256"))
            and seal.get("donor_labels_used") is False and seal.get("recipient_scores_or_labels_used_to_fit") is False
            and seal.get("score_order") == "original-mirrored displayed A-minus-B"
            and type(seal.get("slot_offsets")) is list and len(seal["slot_offsets"]) == 7,
            "E352_donor_seal_or_direction_changed")
    offsets = []
    for slot, row in enumerate(seal["slot_offsets"]):
        require(type(row) is dict and set(row) == {"slot", "median", "lower_median_endpoint", "upper_median_endpoint"}
                and type(row["slot"]) is int and row["slot"] == slot, "E352_donor_slot_order_changed")
        b, left, right = (restore(row[k]) for k in ("median", "lower_median_endpoint", "upper_median_endpoint"))
        require(left <= right and 2 * b == left + right, "E352_donor_even_median_changed")
        offsets.append(b)
    return tuple(offsets)


@dataclass(frozen=True)
class Predictions:
    """Private in-memory projection. Only receipt metadata is safe to persist externally."""
    receipt: dict
    exact_gaps: tuple
    offsets: tuple


def _choices(a, b, bias):
    # The original view maps displayed A to original option 0. The mirror maps it to option 1.
    return int(a < bias), int(b >= bias), int(a < b)


def _decision_projection(gaps, offsets):
    exact = []
    for slot, bias in zip(gaps, offsets, strict=True):
        projected = []
        for a, b in slot:
            raw = _choices(a, b, Fraction(0))
            adjusted = _choices(a, b, bias)
            mid = _choices(a, b, (a + b) / 2)
            lo, hi = sorted((a, b))
            covers = lo < bias <= hi
            require((adjusted[0] == adjusted[1] == adjusted[2]) == covers
                    and (mid[0] == mid[1] == mid[2]) == (a != b)
                    and adjusted[2] == raw[2] == mid[2]
                    and ((a - bias) - (b - bias)) / 2 == (a - b) / 2,
                    "E352_exact_interval_or_pool_identity_failed")
            projected.append((raw, adjusted, mid, (a == 0, b == 0, a == b),
                              (a == bias, b == bias, a == b), covers, bias == lo, bias == hi))
        exact.append(projected)
    return commitment(exact)


def _seal_recipient(values, donor_seal, *, direction, source_sha256, n, donor_n, encoding):
    _, recipient, _ = _roles(direction)
    require(is_pin(source_sha256), "E352_recipient_source_sha256_required")
    offsets = _offsets(donor_seal, direction, donor_n)
    gaps = _gaps(values, n, encoding)
    receipt = _hashed({
        "study": STUDY, "protocol_sha256": PROTOCOL, "checkpoint_registry_sha256": REGISTRY,
        "type": "label_free_recipient_prediction", "direction": direction,
        "recipient": recipient, "rows_per_slot": n, "recipient_parent_aggregate_sha256": PARENT[recipient],
        "recipient_input_sha256": source_sha256, "recipient_exact_gap_projection_sha256": _gap_pin(gaps),
        "donor_offset_receipt_sha256": donor_seal["receipt_sha256"],
        "native_mirror_pool_decision_and_interval_sha256": _decision_projection(gaps, offsets),
        "offsets_by_slot": [ratio(x) for x in offsets],
        "recipient_labels_used": False, "recipient_reference_policy_chosen": False,
    })
    return Predictions(receipt, gaps, offsets)


def seal_recipient(recipient_scores, donor_seal, *, direction, source_sha256, encoding="displayed_logits"):
    """Return a private pre-key projection. Store its receipt, not the projection rows."""
    donor, recipient, _ = _roles(direction)
    return _seal_recipient(recipient_scores, donor_seal, direction=direction, source_sha256=source_sha256,
                           n=ROWS[recipient], donor_n=ROWS[donor], encoding=encoding)


def _capacity(intervals):
    changes = defaultdict(int)
    for lo, hi in intervals:
        require(lo < hi, "E352_empty_interval_in_capacity")
        changes[lo] += 1
        changes[hi] -= 1
    active = maximum = 0
    for endpoint in sorted(changes):
        maximum = max(maximum, active)
        active += changes[endpoint]
    require(active == 0, "E352_half_open_interval_sweep_unbalanced")
    return maximum


def _options(a, b, offset, label):
    first, second, pooled = _choices(a, b, offset)
    native, mirror = first == label, second == label
    sign = 1 - 2 * label
    strengths = (sign * (a - offset), sign * (offset - b), sign * (a - b) / 2)
    native_strict, mirror_strict, pooled_strict = (x > 0 for x in strengths)
    ties = a == offset, b == offset, a == b
    return {
        "native": native, "mirror": mirror, "fair_one_view": (native + mirror) / 2,
        "both": native and mirror, "pooled": pooled == label, "native_strict": native_strict,
        "mirror_strict": mirror_strict, "fair_one_view_strict": (native_strict + mirror_strict) / 2,
        "both_strict": native_strict and mirror_strict, "pooled_strict": pooled_strict,
        "native_tie": ties[0], "mirror_tie": ties[1], "pooled_tie": ties[2], "layout_disagreement": first != second,
        "native_nll": float(np.logaddexp(0, -float(strengths[0]))),
        "mirror_nll": float(np.logaddexp(0, -float(strengths[1]))),
        "pooled_nll": float(np.logaddexp(0, -float(strengths[2]))),
        "native_choice": first, "mirror_choice": second, "pooled_choice": pooled,
    }


def _sample_records(gaps, bias, labels):
    records = []
    for (a, b), gold in zip(gaps, labels, strict=True):
        raw = _options(a, b, Fraction(0), gold)
        corr = _options(a, b, bias, gold)
        mid = _options(a, b, (a + b) / 2, gold)
        lo, hi = sorted((a, b))
        require(raw["pooled_choice"] == corr["pooled_choice"] == mid["pooled_choice"]
                and raw["pooled_nll"] == corr["pooled_nll"] == mid["pooled_nll"]
                and corr["both"] == (raw["pooled"] and lo < bias <= hi)
                and corr["both_strict"] == (raw["pooled"] and lo < bias < hi)
                and mid["both"] == (raw["pooled"] and lo != hi),
                "E352_offset_interval_or_pooled_grading_changed")
        records.append((raw, corr, mid, lo, hi))
    return records


def _view_summary(records, name):
    n = len(records)
    count = sum(record[name] for record in records)
    strict = sum(record[f"{name}_strict"] for record in records)
    result = {"rows": n, "correct": count, "accuracy": count / n,
              "strict_correct": strict, "strict_accuracy": strict / n}
    if name in ("native", "mirror", "pooled"):
        result["exact_ties"] = sum(record[f"{name}_tie"] for record in records)
        result["conditional_nll"] = float(np.mean([record[f"{name}_nll"] for record in records]))
    if name == "fair_one_view":
        result["conditional_nll"] = float(np.mean(
            [(record["native_nll"] + record["mirror_nll"]) / 2 for record in records]))
    if name in ("native", "mirror", "both"):
        result["pooled_wrong_but_view_correct"] = sum(r[name] and not r["pooled"] for r in records)
        result["pooled_correct_but_view_wrong"] = sum(r["pooled"] and not r[name] for r in records)
    return result


def _report_slot(records, bias, slot):
    n = len(records)
    raw, corrected, midpoint = ([row[i] for row in records] for i in range(3))
    eligible = [(lo, hi) for a, _, _, lo, hi in records if a["pooled"] and lo != hi]
    maximum = _capacity(eligible)
    covered = sum(lo < bias <= hi for _, _, _, lo, hi in records)
    covered_correct = sum(lo < bias <= hi for lo, hi in eligible)
    require(covered_correct <= maximum <= len(eligible)
            and covered_correct == sum(r["both"] for r in corrected)
            and len(eligible) == sum(r["both"] for r in midpoint),
            "E352_constant_capacity_or_midpoint_ceiling_changed")
    changed = {}
    for view in ("native", "mirror", "both"):
        changed[view] = {
            "raw_wrong_to_corrected_correct": sum(not a[view] and b[view] for a, b in zip(raw, corrected)),
            "raw_correct_to_corrected_wrong": sum(a[view] and not b[view] for a, b in zip(raw, corrected)),
        }
        if view in ("native", "mirror"):
            key = f"{view}_choice"
            changed[view]["decision_changed"] = sum(a[key] != b[key] for a, b in zip(raw, corrected))
    return {
        "slot": slot, "offset_exact_ratio": ratio(bias),
        "raw": {v: _view_summary(raw,v) for v in READOUTS},
        "corrected": {v: _view_summary(corrected,v) for v in READOUTS},
        "pooled_two_forward": _view_summary(raw,"pooled"),
        "midpoint_two_forward": {"both": _view_summary(midpoint,"both")},
        "raw_to_corrected": changed,
        "raw_layout_disagreement": sum(r["layout_disagreement"] for r in raw),
        "corrected_layout_disagreement": sum(r["layout_disagreement"] for r in corrected),
        "recipient_interval_census": {
            "rows": n, "covered_any_class": covered, "pooled_correct_covered": covered_correct,
            "lower_endpoints_exclusive_non_ties":
                sum(bias == lo for _, _, _, lo, hi in records if lo != hi),
            "upper_endpoints_inclusive_non_ties":
                sum(bias == hi for _, _, _, lo, hi in records if lo != hi),
            "pooled_ties_with_empty_interval": sum(lo == hi for _, _, _, lo, hi in records),
            "pooled_correct_residual_after_donor_offset":
                sum(row["pooled"] for row in raw) - covered_correct,
            "pooled_correct_non_tied_midpoint_ceiling": len(eligible),
            "maximum_pooled_correct_with_any_recipient_constant_count_only": maximum,
            "incompatible_with_any_single_constant_vs_midpoint_count": len(eligible) - maximum,
        },
    }


def _group_ids(context_groups, n, expected_groups):
    require(sequence(context_groups,n), "E352_context_group_row_count_changed")
    names, result = {}, []
    for group in context_groups:
        require(type(group) in (str, int) or (isinstance(group,np.integer) and not isinstance(group,np.bool_)),
                "E352_malformed_context_component")
        require(not isinstance(group,str) or bool(group.strip()), "E352_empty_context_component")
        if group not in names:
            names[group] = len(names)
        result.append(names[group])
    if expected_groups is not None:
        require(len(names) == expected_groups, "E352_parent_cluster_count_changed")
    return np.asarray(result,dtype=np.int64)


def _labels(values, n):
    require(sequence(values,n), "E352_full_native_key_required")
    output = []
    for value in values:
        require((type(value) is int or (isinstance(value,np.integer) and not isinstance(value,np.bool_)))
                and value in (0,1), "E352_invalid_original_option_key_label")
        output.append(int(value))
    return output


def _observations(records):
    raw, adjusted, mid = ([row[i] for row in records] for i in range(3))
    cols = {f"{stage}_{view}": np.asarray([r[view] for r in lane],dtype=np.float64)
            for stage,lane in (("raw",raw),("corrected",adjusted)) for view in READOUTS}
    cols.update({
        "pooled": np.asarray([r["pooled"] for r in raw],dtype=np.float64),
        "midpoint_both": np.asarray([r["both"] for r in mid],dtype=np.float64),
        "raw_both_strict": np.asarray([r["both_strict"] for r in raw],dtype=np.float64),
        "corrected_both_strict": np.asarray([r["both_strict"] for r in adjusted],dtype=np.float64),
    })
    return np.stack([cols[key] for key in BOOT_OBSERVATIONS],axis=1)


def _sample_group_cube(observations, ids, seed, draws, selections=None):
    n, slots, m = observations.shape
    sizes = np.bincount(ids)
    groups = len(sizes)
    cube = np.zeros((groups, slots * m),dtype=np.float64)
    np.add.at(cube, ids, observations.reshape(n,-1))
    post = np.empty((draws, slots, m),dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    if selections is not None:
        require(isinstance(selections,np.ndarray) and selections.shape == (draws,groups)
                and selections.dtype.kind in "iu" and np.all((0 <= selections) & (selections < groups)),
                "E352_bad_generated_group_draws")
    for start in range(0,draws,128):
        stop = min(draws,start+128)
        indices = (rng.integers(0,groups,size=(stop-start,groups))
                   if selections is None else selections[start:stop])
        multiplicity = np.stack([np.bincount(row,minlength=groups) for row in indices])
        sampled_n = multiplicity @ sizes
        require(np.all(sampled_n > 0), "E352_empty_bootstrap_draw")
        post[start:stop] = ((multiplicity @ cube) / sampled_n[:,None]).reshape(-1,slots,m)
    require(np.isfinite(post).all(), "E352_invalid_bootstrap_result")
    return post


def _with_gains(cube):
    extra = []
    for stage in READOUTS + ("both_strict",):
        k = BOOT_OBSERVATIONS.index(f"raw_{stage}")
        l = BOOT_OBSERVATIONS.index(f"corrected_{stage}")
        extra.append(cube[...,l] - cube[...,k])
    return np.concatenate((cube,np.stack(extra,axis=-1)),axis=-1)


def _family_columns(cube, family):
    if family == "untouched":
        return cube[...,0:1,:]
    k = [p[0] for p in PAIRS]
    d = [p[1] for p in PAIRS]
    if family == "KAM":
        return cube[...,k,:]
    if family == "dot":
        return cube[...,d,:]
    return cube[...,k,:] - cube[...,d,:]


def _inference(observations, groups, direction, draws, selections=None):
    _, _, seed = _roles(direction)
    boot = _with_gains(_sample_group_cube(observations,groups,seed,draws,selections))
    original = _with_gains(observations.mean(0))
    # A secondary seed sensitivity resamples the SAME seed-pair index together for all arms.
    cross_seed = seed + 1
    seed_picks = np.random.Generator(np.random.PCG64(cross_seed)).integers(0,3,size=(draws,3))
    report = {}
    for f in FAMILIES:
        a, b = _family_columns(original,f), _family_columns(boot,f)
        fixed = b.mean(axis=1)
        cross = None if f == "untouched" else b[np.arange(draws)[:, None],seed_picks,:].mean(axis=1)
        if f == "KAM_minus_dot":
            # Closure = raw effect minus corrected effect = minus the comparative correction gain.
            idx = BOOT_METRICS.index("gain_both")
            a = np.column_stack((a,-a[:,idx]))
            fixed = np.column_stack((fixed,-fixed[:,idx]))
            cross = np.column_stack((cross,-cross[:,idx]))
        names = BOOT_METRICS + (("both_gap_closure",) if f == "KAM_minus_dot" else ())
        qa = np.quantile(fixed,(.025,.975),axis=0,method="linear").T
        qb = None if cross is None else np.quantile(cross,(.025,.975),axis=0,method="linear").T
        report[f] = {key: {
            "point": float(a[:,i].mean()),
            "by_fixed_seed": None if f == "untouched" else
                {str(s): float(x) for s,x in zip(SEEDS,a[:,i],strict=True)},
            "fixed_seed_paired_context_interval_95": qa[i].tolist(),
            "crossed_seed_group_sensitivity_interval_95": None if qb is None else qb[i].tolist(),
        } for i,key in enumerate(names)}
    return report, {"draws": draws, "group_seed": seed, "crossed_seed_sensitivity_seed": cross_seed,
                    "rows": len(groups), "components": int(groups.max())+1,
                    "maximum_component_size": int(np.bincount(groups).max()),
                    "conditional_fixed_seeds_and_donor_offsets_primary": True,
                    "multiplicities_shared_across_conditions_and_readers": True,
                    "draw_denominator": "resampled_component_rows_with_multiplicity"}


def _decision_by_direction(direction, inference, observations):
    dot = inference["dot"]["gain_both"]
    contrast = inference["KAM_minus_dot"]
    raw, corrected, closure = (contrast[name] for name in ("raw_both","corrected_both","both_gap_closure"))
    row_count = observations.shape[0]
    count_raw, count_corr = (observations[:,:,BOOT_OBSERVATIONS.index(key)].sum(0).astype(int)
                            for key in ("raw_both","corrected_both"))
    dot_wins = int(sum(count_corr[d] - count_raw[d] for _,d in PAIRS))
    raw_gap = int(sum(count_raw[k] - count_raw[d] for k,d in PAIRS))
    corrected_gap = int(sum(count_corr[k] - count_corr[d] for k,d in PAIRS))
    positive_seeds = sum(v > 0 for v in dot["by_fixed_seed"].values())
    dot_point_gate = dot_wins * 100 >= 5 * row_count * len(PAIRS)
    dot_lower_gate = dot["fixed_seed_paired_context_interval_95"][0] > 0
    close_gate = raw_gap > 0 and 2 * (raw_gap - corrected_gap) >= raw_gap
    closure_lower_gate = closure["fixed_seed_paired_context_interval_95"][0] > 0
    lower, upper = corrected["fixed_seed_paired_context_interval_95"]
    corrected_margin_gate = -.05 < lower and upper < .05
    primary = direction == "quartz-to-piqa"
    return {
        "forward_promotion_gate_applies": primary,
        "dot_both_gain": dot,
        "dot_at_least_five_points": dot_point_gate,
        "dot_positive_lower_bound": dot_lower_gate,
        "dot_positive_fixed_seed_pairs": positive_seeds,
        "forward_dot_both_gain_passed": (dot_point_gate and dot_lower_gate and positive_seeds >= 2) if primary else None,
        "raw_KAM_minus_dot_both_gap": raw,
        "corrected_KAM_minus_dot_both_gap": corrected,
        "both_gap_closure": closure,
        "at_least_half_positive_raw_gap_closed": close_gate,
        "positive_closure_lower_bound": closure_lower_gate,
        "corrected_gap_interval_strictly_inside_five_points": corrected_margin_gate,
        "forward_most_gap_accounted_for":
            (close_gate and closure_lower_gate and corrected_margin_gate) if primary else None,
    }


def _grade_recipient(predictions, labels, context_groups, *, expected_receipt_sha256, n, expected_groups,
                     draws, selections=None):
    require(type(predictions) is Predictions, "E352_requires_sealed_recipient_projection")
    receipt = predictions.receipt
    require(is_pin(expected_receipt_sha256) and _sealed(receipt)
            and receipt.get("receipt_sha256") == expected_receipt_sha256,
            "E352_expected_pre_key_receipt_sha256_mismatch")
    direction = receipt.get("direction")
    _, recipient, _ = _roles(direction)
    require(receipt.get("study") == STUDY and receipt.get("protocol_sha256") == PROTOCOL
            and receipt.get("checkpoint_registry_sha256") == REGISTRY
            and receipt.get("type") == "label_free_recipient_prediction" and receipt.get("recipient") == recipient
            and receipt.get("recipient_parent_aggregate_sha256") == PARENT[recipient]
            and receipt.get("rows_per_slot") == n and receipt.get("recipient_labels_used") is False
            and receipt.get("recipient_reference_policy_chosen") is False
            and all(is_pin(receipt.get(k)) for k in ("recipient_input_sha256","donor_offset_receipt_sha256"))
            and receipt.get("offsets_by_slot") == [ratio(x) for x in predictions.offsets]
            and receipt.get("recipient_exact_gap_projection_sha256") == _gap_pin(predictions.exact_gaps)
            and receipt.get("native_mirror_pool_decision_and_interval_sha256")
                == _decision_projection(predictions.exact_gaps,predictions.offsets),
            "E352_label_blind_decision_projection_changed")
    require(len(predictions.exact_gaps) == len(predictions.offsets) == 7
            and all(len(slot) == n for slot in predictions.exact_gaps),
            "E352_verified_full_item_roster_changed")
    labels = _labels(labels,n)
    groups = _group_ids(context_groups,n,expected_groups)
    all_rows = [_sample_records(gaps,bias,labels) for gaps,bias in
                zip(predictions.exact_gaps,predictions.offsets,strict=True)]
    out = [_report_slot(rows,bias,slot)
           for slot,(rows,bias) in enumerate(zip(all_rows,predictions.offsets,strict=True))]
    observations = np.stack([_observations(x) for x in all_rows],axis=1)
    inference, method = _inference(observations,groups,direction,draws,selections)
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL, "checkpoint_registry_sha256": REGISTRY,
        "direction": direction, "recipient": recipient, "rows": n, "sealed_parent_rows_reused": True,
        "recipient_prediction_receipt_sha256": receipt["receipt_sha256"],
        "donor_offset_receipt_sha256": receipt["donor_offset_receipt_sha256"],
        "recipient_input_sha256": receipt["recipient_input_sha256"], "pooled_margin_exactly_invariant": True,
        "per_reader": out, "paired_comparisons": inference, "uncertainty": method,
        "decision": _decision_by_direction(direction,inference,observations),
        "recipient_labels_used_to_fit_offset": False,
        "individual_scores_predictions_labels_groups_or_fitted_recipient_offset_emitted": False,
    }


def grade_recipient(predictions, labels, groups, *, expected_receipt_sha256):
    """Grade with the original key only after verifying the durable pre-key receipt digest."""
    require(type(predictions) is Predictions, "E352_requires_sealed_recipient_projection")
    _, recipient, _ = _roles(predictions.receipt.get("direction"))
    return _grade_recipient(predictions,labels,groups,expected_receipt_sha256=expected_receipt_sha256,
                            n=ROWS[recipient],expected_groups=GROUPS[recipient],draws=DRAWS)
