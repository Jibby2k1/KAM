#!/usr/bin/env python3
"""Verify E209's frozen public aggregates without opening any protected input."""

from fractions import Fraction
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
RECEIPTS = HERE / "receipts"
STAGE = HERE / "reader-stage"
ROWS = 384
SEEDS = (731201, 731211, 731221)
BASE = "0-untouched-pretrained"
PINNED_RECEIPTS = {
    "held-decision": "555aab4ec2d38e3932d4d60b50c3aa7a6a39b6b3da07291a63654626290e77c6",
    "calibration-decision": "a17ad4f8fd0f5117f905d080406dd9cbace8687a9724121b9b346f8ae2821ac8",
    "calibration-offsets": "81da5ab8580635826eb2fc5589fff0b59d5867f40eadd2c345cf9d934ff0705d",
    "calibration-role-source": "6cdb58cc79199549b52771e0fc36570590d8542d4fbdbf68f3421d1d751c17fd",
    "held-role-source": "852e73985bb582b08377477746985248a92fe311606a99e289b8c620c4835868",
    "source-qualification": "0bcb226875958ad87f82bf41993052fc05e4f79388e064b6a4a4f86bf142b673",
    "independent-selection": "9467753d6b6c88c0c341edcc7434365e0e453c768b991b61c2c91042f5a680b6",
    "title-inventory-aggregate": "9f50beeb138f2674c9486ef2e2ce3e18dc7d8f7e72bdb1177c661564ffa115c8",
}
EVENTS = (
    "raw_forward", "raw_mirror", "raw_strict_both", "raw_pooled",
    "raw_assigned_one_pass", "corrected_assigned_one_pass", "corrected_forward",
    "corrected_mirror", "corrected_strict_both", "order_loss_unconditional",
    "one_pass_correctness_disagreement", "raw_oracle_any_order", "raw_random_tie",
    "corrected_random_tie", "pooled_tie",
)
EXPECTED = {
    BASE: (298, 277, 215, 314, 292, 312, 316, 295, 254, 99, 46, 360, 13, 0, 6),
    "731201-lower_lr_kl05-dot": (233, 245, 101, 315, 233, 309, 314, 290, 257, 214, 40, 377, 8, 0, 3),
    "731201-lower_lr_kl05-kam": (280, 278, 194, 314, 282, 305, 310, 286, 251, 120, 47, 364, 7, 0, 4),
    "731211-lower_lr_kl05-dot": (244, 258, 131, 312, 244, 307, 309, 294, 257, 181, 41, 371, 10, 0, 6),
    "731211-lower_lr_kl05-kam": (277, 271, 186, 313, 275, 306, 309, 288, 252, 127, 49, 362, 13, 0, 4),
    "731221-lower_lr_kl05-dot": (231, 245, 104, 313, 236, 307, 310, 287, 252, 209, 38, 372, 6, 0, 5),
    "731221-lower_lr_kl05-kam": (288, 272, 197, 314, 281, 310, 318, 288, 254, 117, 46, 363, 19, 0, 4),
}


def require(test, message):
    if not test:
        raise ValueError(message)


def same(got, want, label):
    require(got == want, f"{label}: {got!r} != {want!r}")


def close(got, want, label):
    require(isfinite(got) and isclose(got, float(want), rel_tol=0, abs_tol=1e-14),
            f"{label}: {got!r} != {want!r}")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def receipt(key):
    path = RECEIPTS / f"{key}.json"
    same(digest(path), PINNED_RECEIPTS[key], key)
    return json.loads(path.read_bytes())


def manifest(path, expected_sha256=None):
    if expected_sha256:
        same(digest(path), expected_sha256, path.name)
    checked = set()
    for line in path.read_text(encoding="ascii").splitlines():
        want, name = line.split(None, 1)
        rel = Path(name)
        require(not rel.is_absolute() and ".." not in rel.parts and name not in checked, f"invalid path: {name}")
        same(digest(path.parent / rel), want, name)
        checked.add(name)
    return len(checked)


def source_checks(r, lock):
    cal, held = r["calibration-decision"], r["held-decision"]
    qualify, independent = r["source-qualification"], r["independent-selection"]
    offsets = r["calibration-offsets"]
    pins = {
        f"{Path(name).stem}_sha256": digest(STAGE / name)
        for name in ("ANALYSIS_PROPOSAL_E209.md", "SCORE_LOCK_E209.json", "SCORE_PROTOCOL_E209.md")
    }
    same(qualify["status"], "qualified", "source qualification")
    same(qualify["all_source_rows_seen"], 2454, "total author release source rows")
    for field in ("author_development_opened", "fixed_one_pass_seed_uses_labels",
                  "universal_canonical_redirect_independence_proven"):
        same(qualify[field], False, field)
    same(qualify["exact_candidate_source_roles_disjoint"], True, "disjoint source roles")
    same(qualify["historical_inventory_receipt_sha256"], PINNED_RECEIPTS["title-inventory-aggregate"],
         "history receipt link")
    same(independent["source_receipt_sha256"], PINNED_RECEIPTS["source-qualification"], "independent study link")
    same(independent["exact_selected_overlap_with_reserved_titles_or_e191"], 0, "checked overlap")
    same(independent["original_annotated_span_and_title_verified"], True, "original source qualification")
    widths = {"calibration": {"128": 48, "192": 136, "256": 8},
              "held": {"128": 206, "192": 512, "256": 42, "384": 8}}
    for phase, decision in (("calibration", cal), ("held", held)):
        record = r[f"{phase}-role-source"]
        n = lock["source_role_rows"][phase]
        if phase == "held":
            same(record["offsets_sha256"], PINNED_RECEIPTS["calibration-offsets"], "held release offsets")
            same(record["calibration_decision_sha256"], PINNED_RECEIPTS["calibration-decision"], "held release gate")
        else:
            same(record["offsets_sha256"], None, "calibration starts without offset")
            same(record["calibration_decision_sha256"], None, "calibration starts without competence decision")
        same(record["source_selection_readback_sha256"], PINNED_RECEIPTS["independent-selection"], f"{phase} readback")
        same(record["source_qualification_sha256"], PINNED_RECEIPTS["source-qualification"], f"{phase} qualification")
        same(record["qualified_blind_source_sha256"], qualify["private_commitments"][phase]["blind_source_sha256"],
             f"{phase} blind body commitment")
        same(record["qualified_scorer_sha256"], qualify["private_commitments"][phase]["gold_attribution_sha256"],
             f"{phase} gold commitment")
        same(record["frozen_protocol_pins"], pins, f"{phase} role protocol")
        same(record["scorer_labels_opened"], False, f"{phase} role gold boundary")
        same(record["label_ids"], [362, 426], f"{phase} shared choice token IDs")
        same(record["width_buckets"], widths[phase], f"{phase} width counts")
        same(record["presentations"], 2 * n, f"{phase} presentation count")
        same(sum(record["width_buckets"].values()), record["presentations"], f"{phase} width total")
        same(record["rows"], n, f"{phase} role row count")
        same(decision["rows"], n, f"{phase} decision row count")
        same(decision["frozen_protocol_pins"], pins, f"{phase} scoring protocol")
        same(decision["aggregate_only"], True, f"{phase} aggregate scope")
        same(decision["gold_access_after_score_and_offset_seals"], True, f"{phase} grade after seals")
        same(decision["inference_consumed_no_labels"], True, f"{phase} blind inference")
        same(decision["source_receipt_sha256"], PINNED_RECEIPTS[f"{phase}-role-source"], f"{phase} signed role binding")
        same(decision["offsets_sha256"], PINNED_RECEIPTS["calibration-offsets"], f"{phase} offset binding")
        role = qualify["source_role_counts"][phase]
        same(role["admitted_components"], n, f"{phase} source groups")
        same(role["target_per_native_stratum"] * 4, n, f"{phase} balanced source strata")
        same(role["fixed_assignment_count"], {"forward": n // 2, "mirror": n // 2}, f"{phase} balanced assignment")
        row_audit = independent["role_counts"][phase]
        same(row_audit["offsets_verified"], 3 * n, f"{phase} original character offsets")
        same(row_audit["seed_neutral_global_assignment_exact"], True, f"{phase} seed-neutral order")
        same(row_audit["rows"], n, f"{phase} independent row count")
    same(offsets["frozen_protocol_pins"], pins, "offset protocol")
    same(offsets["role"], "calibration", "offset stage")
    same(offsets["rows"], 96, "offset calibration count")
    same(offsets["method"], "mean raw two-order common center", "offset method")
    same(offsets["labels_opened"], False, "offset label boundary")
    same(set(offsets["offsets"]), set(EXPECTED), "one offset for each exact checkpoint")
    require(all(isfinite(v) for v in offsets["offsets"].values()), "nonfinite offset")
    same(offsets["calibration_source_receipt_sha256"], cal["source_receipt_sha256"], "offset source chain")
    same(offsets["calibration_score_seal_sha256"], cal["score_seal_sha256"], "offset score chain")
    same(offsets["calibration_blind_roster_sha256"], r["calibration-role-source"]["blind_roster_sha256"],
         "offset blind roster chain")
    same(cal["matched_performance_never_selects_offset"], True, "offset independent of competence scores")
    same(held["optimization_or_picker_using_held"], False, "held outcomes never select treatment")
    same(held["calibration_decision_sha256"], PINNED_RECEIPTS["calibration-decision"], "held decision gate binding")
    same(held["raw_any_order_ceiling_uses_gold"], True, "oracle scope")
    close(cal["nearest_reference"], Fraction(53, 96), "calibration nearest")
    close(cal["untouched_full_pooled"], Fraction(75, 96), "calibration untouched pooled")
    close(cal["untouched_pooled_minus_nearest"], Fraction(22, 96), "competence delta")
    close(held["nearest_reference"], Fraction(193, ROWS), "held nearest")
    competent = (Fraction(75, 96) >= lock["untouched_competence_min_pooled"]
                 and Fraction(22, 96) > lock["untouched_min_margin_over_nearest"])
    same(cal["competence_passed"], competent, "calibration gate")
    require(competent, "held release without a competent untouched arm")
    return widths


def counts(summary, n):
    same(summary["seed_case_cells"], n, "seed-case denominator")
    same(set(summary["events"]), set(EVENTS), "scored event names")
    c = {key: summary["events"][key]["count"] for key in EVENTS}
    for key, value in c.items():
        require(type(value) is int and 0 <= value <= n, f"invalid count: {key}")
        close(summary["events"][key]["rate"], Fraction(value, n), f"{key} count/rate")
    pooled, loss = c["raw_pooled"], c["order_loss_unconditional"]
    same(pooled, c["raw_strict_both"] + loss, "pooled = strict + order loss")
    same(c["raw_oracle_any_order"], c["raw_forward"] + c["raw_mirror"] - c["raw_strict_both"], "any-order union")
    for prefix in ("raw", "corrected"):
        strict, forward, mirror = (c[f"{prefix}_{k}"] for k in ("strict_both", "forward", "mirror"))
        require(max(0, forward + mirror - n) <= strict <= min(forward, mirror, pooled), f"{prefix} intersection invalid")
        single = c[f"{prefix}_assigned_one_pass"]
        require(strict <= single <= forward + mirror - strict, f"{prefix} assigned choice outside either-view bounds")
        require(single + c[f"{prefix}_random_tie"] <= n, f"{prefix} tie counted as success")
    fixed = c["corrected_assigned_one_pass"]
    overlap, remainder = divmod(fixed + pooled - c["one_pass_correctness_disagreement"], 2)
    require(remainder == 0 and max(0, fixed + pooled - n) <= overlap <= min(fixed, pooled), "paired overlap impossible")
    require(pooled + c["pooled_tie"] <= n, "pooled tie counted as success")
    g = summary["offset_geometry"]
    close(g["corrected"]["mean_absolute_source"], g["uncorrected"]["mean_absolute_source"], "pooled source unchanged")
    for kind, prefix in (("corrected", "corrected"), ("uncorrected", "raw")):
        close(g[kind]["strict_among_correctly_pooled"], Fraction(c[f"{prefix}_strict_both"], pooled),
              f"{kind} strict among pooled")
        require(0 <= g[kind]["mean_normalized_position_size"] <= 1, f"invalid {kind} center ratio")
        require(0 <= g[kind]["zero_denominator_count"] <= n, f"invalid {kind} zero denominator")
        require(abs(g[kind]["mean_signed_center"]) <= g[kind]["mean_absolute_center"], f"invalid {kind} center")
    return c


def check_stat(stat, per_seed):
    same(len(stat["per_fixed_seed"]), len(per_seed), "paired contrast seed count")
    for i, (actual, expected) in enumerate(zip(stat["per_fixed_seed"], per_seed)):
        close(actual, expected, f"contrast seed index {i}")
    close(stat["point"], sum(per_seed) / len(per_seed), "contrast mean")
    lo95, hi95 = stat["conditional_95"]
    lo90, hi90 = stat["conditional_90"]
    require(all(isfinite(v) for v in (lo95, lo90, hi90, hi95)) and lo95 <= lo90 <= hi90 <= hi95,
            "bootstrap intervals are not finite and nested")


def strict_equivalence(stat, edge):
    lo, hi = stat["conditional_90"]
    return -edge < lo <= hi < edge


def main():
    n_reader_files = manifest(STAGE / "E209_READER_STAGE.sha256",
                              "e4d8e9075699db27a8f0c3ae93cbb29579c4f734cf1a9543a61743034136fb96")
    n_inherited_files = manifest(STAGE / "E191_READER_INPUTS.sha256")
    n_preinventory = manifest(HERE / "PRE_INVENTORY.sha256")
    r = {name: receipt(name) for name in PINNED_RECEIPTS}
    lock = json.loads((STAGE / "SCORE_LOCK_E209.json").read_bytes())
    widths = source_checks(r, lock)
    held = r["held-decision"]
    same(held["seed_order"], list(SEEDS), "paired fixed-seed order")
    same(held["bootstrap"], lock["bootstrap"], "resampling metadata")
    edge = lock["practical_equality_margin"]
    same(held["equivalence_tolerance"], edge, "equivalence margin")
    arms = {"untouched": [BASE], **{a: [f"{seed}-lower_lr_kl05-{a}" for seed in SEEDS] for a in ("kam", "dot")}}
    check = held["checkpoint_summary"]
    same(set(check), set(EXPECTED), "matched checkpoints")
    c = {tag: counts(data, ROWS) for tag, data in check.items()}
    for tag, expect in EXPECTED.items():
        same(tuple(c[tag][k] for k in EVENTS), expect, f"{tag} held counts")
        g = check[tag]["offset_geometry"]
        close(g["uncorrected"]["mean_signed_center"] - g["corrected"]["mean_signed_center"],
              r["calibration-offsets"]["offsets"][tag], f"{tag} offset applied unchanged")
    totals = {}
    for arm, tags in arms.items():
        totals[arm] = counts(held["arm_summary"][arm], ROWS * len(tags))
        for key, value in totals[arm].items():
            same(value, sum(c[tag][key] for tag in tags), f"{arm} {key} seed sum")
        totals[arm]["corrected_pooled_by_common_shift_identity"] = totals[arm]["raw_pooled"]

    matched = held["matched_raw_order_confirmation"]
    diffs = {}
    for key in ("raw_strict_both", "raw_pooled", "order_loss_unconditional"):
        nums = [c[k][key] - c[d][key] for k, d in zip(arms["kam"], arms["dot"])]
        check_stat(matched[key], [Fraction(v, ROWS) for v in nums])
        diffs[key] = nums
    same(diffs["raw_strict_both"],
         [p - loss for p, loss in zip(diffs["raw_pooled"], diffs["order_loss_unconditional"])],
         "matched strict difference decomposes by seed")
    st = matched["raw_strict_both"]
    passed = (st["point"] >= lock["strict_replication_minimum"] and st["conditional_95"][0] > 0
              and all(v > 0 for v in diffs["raw_strict_both"]))
    same(matched["strict_both_replication_passed"], passed, "strict replication gate")
    pooled_equal = strict_equivalence(matched["raw_pooled"], edge)
    same(matched["pooled_equal_within_practical_margin"], pooled_equal, "pooled equivalence gate")

    policy, improvements, equivalence, attenuation = {}, {}, {}, {}
    for arm, tags in arms.items():
        recorded = held["prospective_one_pass_calibration"][arm]
        eq = [c[t]["corrected_assigned_one_pass"] - c[t]["raw_pooled"] for t in tags]
        gain = [c[t]["corrected_assigned_one_pass"] - c[t]["raw_assigned_one_pass"] for t in tags]
        center = [check[t]["offset_geometry"]["corrected"]["mean_absolute_center"]
                  - check[t]["offset_geometry"]["uncorrected"]["mean_absolute_center"] for t in tags]
        check_stat(recorded["corrected_one_pass_minus_exact_two_order"], [Fraction(v, ROWS) for v in eq])
        check_stat(recorded["corrected_one_pass_minus_raw_one_pass"], [Fraction(v, ROWS) for v in gain])
        check_stat(recorded["mean_absolute_position_offset_change"], center)
        equivalence[arm] = strict_equivalence(recorded["corrected_one_pass_minus_exact_two_order"], edge)
        attenuation[arm] = recorded["mean_absolute_position_offset_change"]["conditional_95"][1] < 0
        same(recorded["one_pass_equivalent_to_two_order_at_practical_margin"], equivalence[arm], f"{arm} equivalence")
        same(recorded["held_position_offset_reduced"], attenuation[arm], f"{arm} attenuation")
        policy[arm], improvements[arm] = eq, gain

    return {
        "study": held["study"],
        "scope": "linked public receipts, exact count arithmetic and registered conditional decisions",
        "protected_inputs_read": 0,
        "bootstrap_resampled": False,
        "bootstrap_intervals_carried_as_sealed_aggregates": True,
        "frozen_manifest_files_checked": {"reader": n_reader_files, "inherited": n_inherited_files, "source": n_preinventory},
        "exact_receipts": PINNED_RECEIPTS,
        "held_rows": ROWS,
        "calibration_rows": 96,
        "role_width_counts": widths,
        "per_checkpoint_counts": c,
        "arm_counts": totals,
        "matched_kam_minus_dot_count_differences_by_fixed_seed": diffs,
        "corrected_one_pass_minus_pooled_counts_by_fixed_seed": policy,
        "corrected_minus_raw_one_pass_counts_by_fixed_seed": improvements,
        "decisions": {
            "untouched_calibration_competent": True,
            "strict_both_architecture_replication": passed,
            "raw_pooled_architecture_equivalence": pooled_equal,
            "corrected_one_pass_equivalence": equivalence,
            "absolute_position_offset_reduction": attenuation,
        },
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True, allow_nan=False))
