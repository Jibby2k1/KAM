"""Authenticate native HotpotQA observation receipts and pool descriptive fit summaries."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import fmean


SEEDS = (731201, 731211, 731221)
AGES = ("64", "128", "192", "256")
ENDPOINTS = ("64", "256")
ARMS = ("top4-linear", "top4-silu")
HEADS = ("0", "1", "2", "3")
COHORTS = {"all": 192, "linked": 96, "unlinked": 96}
SCOPE = "kam-hotpot-weight-observation-v1"
STUDY = SCOPE + "-pooled"
OLD_PHASE_PINS = dict(zip(SEEDS, (
    "9b3b9777e8f78e9c171d706099dc1ab3ae5220abdec3037122306caf564d7383",
    "ff3a4b2d025c4cea78ba6889c5a884d5ece843fc07ff55c1323e015ebe3bf3de",
    "48d83484e660da6db0ca5bcc64c48ab906e8661dfe83b439c7e7915e1bad0405",
), strict=True))
NATIVE_GPU = "NVIDIA RTX PRO 6000 Blackwell Server Edition"
SHARED = {
    "study": SCOPE, "model": "meta-llama/Meta-Llama-3-8B-Instruct", "revision": "uf-hpg-2024-04-19",
    "layer": 23, "endpoint_ages": [64, 256], "source_questions": 192, "source_presentations": 384,
    "source_archive_sha256": "baf87f157725def78043a88f993e9ab96c8d9b68ecf4980027ba60116c2a85bf",
    "protocol_sha256": "213fe04d7a7839011c44627eb84b772c5f3a60578d3e93197ad3b7f1b0a98c9f",
    "input_manifest_sha256": "4b58257f2c65a138c25c3d26ec41c5b31425b0c6bec483eccc05a6a972d77d8d",
    "source_tag_sha256": "522894055a1028137fe90322b6cf310d2d07dd31411edc4e054dd64dd39c9f0f",
    "source_mask_sha256": "b61f8e19e06ac87d76df635786b818ad435df9fa6aba326b30102dff358c28cf",
    "odd_comparison": {"top4-linear": "exact same stock tape", "top4-silu": "native all-query even removal"},
    "mass_restoration": "restore stock-score mass on the edited support, at the final query only",
    "pair_weighting": "average eligible mirrored orders per question then equally weight questions",
}
FIDELITY = ("stock_archive_margin_words_exact", "stock_and_odd_observed_answer_words_exact",
            "native_probability_read_projection_residual_anchors_exact", "same_native_key_and_value_words",
            "stable_support_crosses_exact")
RESTORE_STATES = ("empty_support", "group_absent", "complement_absent", "degenerate_mass", "target_outside_total",
                  "zero_dose", "rounded_unchanged", "unrepresentable_support", "applied")
ROLE_NAMES = ("earlier", "gold")
PROJECTIONS = ("out_input", "up", "issued", "residual")
LOCAL_PROJECTION = ("up", "issued", "residual")
CROSS = ("weight_on_stock", "membership_under_edited", "membership_under_stock", "weight_on_edited")
HEAD_EVENTS = {"stable", "stock_boundary_tied", "edited_boundary_tied"} | {
    role + "_" + suffix for role in ROLE_NAMES
    for suffix in ("source_available", "stock_available", "edited_available", "stock_mixed", "edited_mixed",
                   *("restoration_" + state for state in RESTORE_STATES))
}
HEAD_MEANS = HEAD_EVENTS | {"stock_read_norm", "edited_read_norm", "read_delta_norm"} | {
    f"{name}_read_delta_norm" for name in CROSS
} | {
    role + "_" + suffix for role in ROLE_NAMES
    for suffix in ("stock_mass", "edited_mass", "mass_shift", "absolute_mass_shift", "fixed_support_mass_shift",
                   "absolute_fixed_support_mass_shift", "restoration_ideal_mass_delta", "restoration_issued_mass_delta",
                   "restoration_ideal_read_delta_norm", "restoration_issued_read_delta_norm", "restoration_read_roundoff_norm")
}
ROW_EVENTS = {"stable"} | {f"{role}_restoration_{level}_changed" for role in ROLE_NAMES for level in LOCAL_PROJECTION}
ROW_MEANS = ROW_EVENTS | {"stock_issued_norm", "edited_issued_norm"} | {
    f"{path}_{projection}_delta_norm" for path in ("total", *CROSS, *(role + "_restoration" for role in ROLE_NAMES))
    for projection in PROJECTIONS
}
SIGNED = {role + "_" + suffix for role in ROLE_NAMES for suffix in (
    "mass_shift", "fixed_support_mass_shift", "restoration_ideal_mass_delta", "restoration_issued_mass_delta",
)}
HEX = re.compile(r"[0-9a-f]{64}\Z")
REL_TOL = 3e-12
ABS_TOL = 3e-13


def close(a, b):
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=ABS_TOL)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_from_pin(path, commitment):
    payload = path.read_bytes()
    require(type(commitment) is str and HEX.fullmatch(commitment) and sha256(payload).hexdigest() == commitment,
            "receipt failed its independent SHA256 commitment")
    return json.loads(payload)


def exact_equal(a, b):
    return type(a) is type(b) and a == b


def check_receipt(receipt, seed, *, canary):
    phase = "fidelity_canary" if canary else "aggregate_observation"
    expected = SHARED | dict.fromkeys(FIDELITY, True) | {
        "phase": phase, "seed": seed, "observed_presentations_per_arm_age": 2 if canary else 384,
        "prior_even_reference_sha256": OLD_PHASE_PINS[seed],
    }
    extra = {"arms", "native_precision", "job"} | ({"canary_widths"} if canary else set())
    require(set(receipt) == set(expected) | extra and all(exact_equal(receipt.get(k), v) for k, v in expected.items()),
            "wrong phase, scope, fit lineage, or unaudited fitting receipt")
    precision = receipt["native_precision"]
    require(set(precision) == {"torch", "cuda", "gpu", "float32_matmul_precision", "matmul_allow_tf32"}
            and all(type(precision[k]) is str and precision[k] for k in ("torch", "cuda"))
            and precision["gpu"] == NATIVE_GPU and type(precision["matmul_allow_tf32"]) is bool
            and precision["float32_matmul_precision"] in {"highest", "high", "medium"},
            "registered native precision or GPU differs")
    require(type(receipt["job"]) is str and receipt["job"].isdigit(), "missing native job receipt")
    if canary:
        widths = receipt["canary_widths"]
        require(type(widths) is list and len(widths) == 2 and all(type(width) is int for width in widths)
                and 4 <= widths[0] < widths[1], "canary must cover two distinct native sequence widths")
    arms = receipt["arms"]
    require(set(arms) == set(ARMS), "both registered adapter variants are required")
    ages = ENDPOINTS if canary else AGES
    for arm, checkpoints in arms.items():
        require(set(checkpoints) == set(ages), "checkpoint ages differ from the frozen trajectory")
        for age, checkpoint in checkpoints.items():
            expected_checkpoint = {"adapter_sha256", "independent_odd_reference"} | (set() if canary else {"cohorts"})
            stamp = checkpoint.get("adapter_sha256")
            odd = arm == "top4-silu" and age in ENDPOINTS
            require(set(checkpoint) == expected_checkpoint and type(stamp) is str and HEX.fullmatch(stamp)
                    and checkpoint["independent_odd_reference"] is odd,
                    "missing frozen checkpoint or independent endpoint parity")
    return arms


def check_cell(cell, source_questions, events, means, *, stable):
    q, p = cell["questions"], cell["presentations"]
    counts, averages = cell["counts"], cell["question_mean"]
    fields = {"questions", "presentations", "counts", "question_mean"}
    require(type(q) is int and type(p) is int and 0 <= q <= source_questions, "invalid cohort denominator")
    if stable and q == 0:
        require(set(cell) == fields and p == 0 and counts == averages == {}, "invalid empty stable stratum")
        return
    both = cell["questions_with_both_orders"]
    require(set(cell) == fields | {"questions_with_both_orders"} and type(both) is int
            and 0 <= both <= q and p == q + both and (stable or q == both == source_questions)
            and set(counts) == events and set(averages) == means, "invalid paired head or row metric schema")
    require(all(type(value) is int and 0 <= value <= p for value in counts.values()), "invalid event denominator")
    require(all(type(value) in (float, int) and math.isfinite(value) and (key in SIGNED or value >= 0)
                for key, value in averages.items()), "nonfinite or impossible metric")
    for event, count in counts.items():
        mean = averages[event]
        compatible = count / (2 * q) - ABS_TOL <= mean <= min(1, count / q) + ABS_TOL if stable else close(mean, count / p)
        require(compatible, "event count conflicts with question-level mean")
    if stable:
        require(counts["stable"] == p, "conditional stratum includes a changed support")


def check_partition(total, linked, unlinked):
    pair = (linked, unlinked)
    for key in ("questions", "presentations", "questions_with_both_orders"):
        require(total.get(key, 0) == sum(cell.get(key, 0) for cell in pair), "cohort partition is inconsistent")
    if not total["questions"]:
        return
    for key, value in total["counts"].items():
        require(value == sum(cell["counts"].get(key, 0) for cell in pair), "cohort event counts are not additive")
    for key, value in total["question_mean"].items():
        expected = math.fsum(cell["questions"] * cell["question_mean"].get(key, 0) for cell in pair) / total["questions"]
        require(close(value, expected), "pooled cohort mean did not weight independent question families")


def check_pair(pair, expected, events, means, conditional):
    require(set(pair) == {"full", conditional}, "wrong head or residual stratum")
    full, selected = pair["full"], pair[conditional]
    check_cell(full, expected, events, means, stable=False)
    check_cell(selected, expected, events, means, stable=True)
    require(selected["presentations"] == full["counts"]["stable"]
            and all(value <= full["counts"][key] for key, value in selected["counts"].items()),
            "stable head or row stratum does not match exact support counts")
    return full, selected


def head_invariants(full, stable, *, linear):
    for cell in (full, stable):
        p = cell["presentations"]
        if p == 0:
            continue
        counts, metric = cell["counts"], cell["question_mean"]
        for role in ROLE_NAMES:
            get = lambda suffix: metric[role + "_" + suffix]
            count = lambda suffix: counts[role + "_" + suffix]
            require(count("source_available") == p and count("stock_mixed") <= count("stock_available")
                    and count("edited_mixed") <= count("edited_available")
                    and sum(count("restoration_" + state) for state in RESTORE_STATES) == p
                    and max(get("stock_mass"), get("edited_mass"), get("absolute_mass_shift"),
                            get("absolute_fixed_support_mass_shift")) <= 1 + 5e-7
                    and abs(get("mass_shift")) <= get("absolute_mass_shift") + ABS_TOL
                    and abs(get("fixed_support_mass_shift")) <= get("absolute_fixed_support_mass_shift") + ABS_TOL,
                    "evidence availability, normalized mass, or restoration status disagrees")
            if linear:
                require(get("stock_mass") == get("edited_mass") and count("stock_available") == count("edited_available")
                        and all(get(key) == 0 for key in ("absolute_mass_shift", "absolute_fixed_support_mass_shift",
                                                        "restoration_issued_read_delta_norm")),
                        "linear identity altered an evidence read")
        if linear:
            require(counts["stable"] == p and metric["read_delta_norm"] == 0, "linear identity changed its support or read")
    require(all(stable["question_mean"].get(key, 0) == 0 for key in (
        "membership_under_edited_read_delta_norm", "membership_under_stock_read_delta_norm")),
        "membership changed inside the fixed-support stratum")


def check_cohorts(cohorts, *, linear):
    require(set(cohorts) == set(COHORTS), "cohort roster changed")
    for name, expected in COHORTS.items():
        cohort = cohorts[name]
        heads = cohort["heads"]
        require(set(cohort) == {"questions", "presentations", "heads", "issued_write_and_residual"}
                and type(cohort["questions"]) is int and cohort["questions"] == expected
                and type(cohort["presentations"]) is int and cohort["presentations"] == 2 * expected
                and set(heads) == set(HEADS), "case count, mirror count, or native head roster changed")
        p = 2 * expected
        for pair in heads.values():
            full, stable = check_pair(pair, expected, HEAD_EVENTS, HEAD_MEANS, "stable")
            head_invariants(full, stable, linear=linear)
        full, stable = check_pair(cohort["issued_write_and_residual"], expected, ROW_EVENTS, ROW_MEANS, "all_heads_stable")
        head_stable = [pair["full"]["counts"]["stable"] for pair in heads.values()]
        require(max(0, sum(head_stable) - (len(HEADS) - 1) * p) <= full["counts"]["stable"] <= min(head_stable),
                "row-level stable support disagrees with component heads")
        if linear:
            require(full["counts"]["stable"] == p and all(value == 0 for key, value in full["question_mean"].items()
                    if key.endswith(("_delta_norm", "_changed"))), "linear identity altered the native write")
        require(all(value == 0 for key, value in stable["question_mean"].items()
                    if key.startswith(("membership_under_edited_", "membership_under_stock_"))),
                "a wholly stable row recorded a membership write")
    for head in HEADS:
        for stratum in ("full", "stable"):
            check_partition(*(cohorts[c]["heads"][head][stratum] for c in COHORTS))
    for stratum in ("full", "all_heads_stable"):
        check_partition(*(cohorts[c]["issued_write_and_residual"][stratum] for c in COHORTS))


def read_metrics(cohort):
    heads = tuple(cohort["heads"].values())
    denom = cohort["presentations"] * len(heads)
    stable = [pair["stable"] for pair in heads if pair["stable"]["questions"]]
    write = cohort["issued_write_and_residual"]
    same = write["all_heads_stable"]
    result = {"head_view_denominator": denom, "stable_head_views": sum(part["presentations"] for part in stable),
              "stable_mass_head_count": len(stable), "all_heads_stable_views": same["presentations"],
              "all_heads_stable_questions": same["questions"]}
    result["stable_support_fraction"] = result["stable_head_views"] / denom
    for mode in ("stock", "edited"):
        result[f"gold_{mode}_available_fraction"] = sum(
            part["full"]["counts"][f"gold_{mode}_available"] for part in heads
        ) / denom
    result["gold_abs_mass_shift_stable"] = fmean(
        part["question_mean"]["gold_absolute_fixed_support_mass_shift"] for part in stable
    ) if stable else None
    result["residual_l2_all"] = write["full"]["question_mean"]["total_residual_delta_norm"]
    result["residual_l2_all_heads_stable"] = same["question_mean"].get("total_residual_delta_norm")
    return result


def fit_summary(values):
    finite = [value for value in values if value is not None]
    low, high = (min(finite), max(finite)) if finite else (None, None)
    return {"values_by_seed": values, "fits_present": len(finite),
            "mean": min(high, max(low, fmean(finite))) if finite else None, "min": low, "max": high}


def both_order_ceiling(cohort):
    mixed, stable_both = [], []
    for head in HEADS:
        stable = cohort["heads"][head]["stable"]
        count = stable["counts"].get("gold_edited_mixed", 0)
        require(count == stable["counts"].get("gold_stock_mixed", 0),
                "unchanged support has different mixed-gold counts")
        mixed.append(count)
        stable_both.append(stable.get("questions_with_both_orders", 0))
    total = sum(mixed)
    by_head = [min(both, count // 2) + total - count for count, both in zip(mixed, stable_both, strict=True)]
    return min(cohort["questions"], total // 2, *by_head)


def two_of_three_ceiling(caps, population):
    total = sum(caps)
    return min(population, total // 2, total - max(caps))


def opportunity_ceiling(runs):
    by_cohort = {}
    for cohort in ("linked", "unlinked"):
        caps = [both_order_ceiling(runs[seed]["top4-silu"]["256"]["cohorts"][cohort]) for seed in SEEDS]
        by_cohort[cohort] = {"both_order_caps_in_seed_order": caps,
                             "two_of_three_cap": two_of_three_ceiling(caps, COHORTS[cohort])}
    joint = sum(row["two_of_three_cap"] for row in by_cohort.values())
    return {"rule": "stable mixed-gold support, both orders, at least two fixed fits",
            "age": 256, "gain_or_dose_checked": False, "by_cohort": by_cohort,
            "joint_upper_bound": joint, "required_families": 48, "closed_by_upper_bound": joint < 48}


def reduce(canary, canary_pin, fit_receipts, receipt_pins):
    require(set(fit_receipts) == set(receipt_pins) == set(SEEDS), "exactly three independently sealed fits are required")
    require(all(type(pin) is str and HEX.fullmatch(pin) for pin in (canary_pin, *receipt_pins.values()))
            and len({canary_pin, *receipt_pins.values()}) == 4, "canary and fits need distinct receipt commitments")
    canonical = check_receipt(canary, SEEDS[0], canary=True)
    runs = {seed: check_receipt(fit_receipts[seed], seed, canary=False) for seed in SEEDS}
    require(len({canary["job"], *(fit_receipts[seed]["job"] for seed in SEEDS)}) == 4
            and all(fit_receipts[seed]["native_precision"] == canary["native_precision"] for seed in SEEDS),
            "canary and fit jobs must be distinct and use the same registered native precision")
    for arm in ARMS:
        for age in ENDPOINTS:
            require(canonical[arm][age]["adapter_sha256"] == runs[SEEDS[0]][arm][age]["adapter_sha256"],
                    "canonical canary and first full fit loaded different checkpoints")
    require(len({run[arm][age]["adapter_sha256"] for run in runs.values() for arm in ARMS for age in AGES}) == 24,
            "an adapter checkpoint was reused between independently fitted ages or arms")

    measurements = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for age in AGES:
            for seed in SEEDS:
                check_cohorts(runs[seed][arm][age]["cohorts"], linear=(arm == "top4-linear"))
            metrics = {}
            for cohort in COHORTS:
                values = [read_metrics(runs[seed][arm][age]["cohorts"][cohort]) for seed in SEEDS]
                metrics[cohort] = {key: fit_summary([value[key] for value in values]) for key in values[0]}
            measurements[arm][age] = metrics
    return {
        "study": STUDY, "source_questions": COHORTS, "seeds": SEEDS, "ages": list(map(int, AGES)),
        "canary": {"seed": SEEDS[0], "job": canary["job"], "sha256": canary_pin, "widths": canary["canary_widths"]},
        "fits": {str(seed): {"job": fit_receipts[seed]["job"], "sha256": receipt_pins[seed]} for seed in SEEDS},
        "protocol_sha256": SHARED["protocol_sha256"], "source_tag_sha256": SHARED["source_tag_sha256"],
        "source_mask_sha256": SHARED["source_mask_sha256"], "native_precision": canary["native_precision"],
        "linear_identity_exact": True,
        "summary_unit": "Three fixed fits. Ranges are fit minima and maxima.",
        "head_rates": "Count over all four heads and both presentations per question within each fit.",
        "stable_mass_unit": "Average the available head-level question means within each fit.",
        "residual_unit": "Question means of the native residual difference in L2 units.",
        "causal_opportunity_ceiling": opportunity_ceiling(runs),
        "arms": measurements,
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--canary", required=True, type=Path)
    parser.add_argument("--canary-sha256", required=True)
    parser.add_argument("--fit", required=True, nargs=3, metavar=("SEED", "RECEIPT", "SHA256"), action="append")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    receipts, pins = {}, {}
    for seed_arg, filename, stamp in args.fit:
        seed = int(seed_arg)
        require(seed in SEEDS and seed not in receipts, "duplicate or unexpected fit seed")
        receipts[seed] = json_from_pin(Path(filename), stamp)
        pins[seed] = stamp
    canary = json_from_pin(args.canary, args.canary_sha256)
    result = reduce(canary, args.canary_sha256, receipts, pins)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    with args.output.open("x") as handle:
        handle.write(encoded)
    if args.figure is not None:
        from plot_weight_observation import render

        render(result, args.figure)


if __name__ == "__main__":
    main()
