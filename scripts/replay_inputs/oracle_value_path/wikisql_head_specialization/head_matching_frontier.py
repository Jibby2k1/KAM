"""Posthoc geometry-only enumeration around the nine already registered masks."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import comb
import os
from pathlib import Path
import stat

import numpy as np

import reduce_head_geometry as grade
import select_head_masks as original


STUDY = "kam-wikisql-development-head-sibling-hamming-frontier-v1"
POOLED_PIN = "d3e900d8233a5a4e1bcbb47758e339ac45b296ab49644b8953debfee8ad0ebde"
SELECTOR_PIN = "7a66f3893f08edc2c65eb63f2baf9f5fc19289d4c0f193ff68926714bff55018"
GRADER_PIN = "3187ef343bee8da1f52fc5d9534a3956f2c96559ecc86132f4f9febef79ebc6e"
SEEDS = original.FIT_IDS
LAYERS = original.LAYERS
HEAD_LOCATIONS = 2 * len(LAYERS)
GATE_NAMES = ("pass_mass", "pass_pre_norm", "pass_post_norm")
METRIC_NAMES = ("source_mass_difference", "pre_projection_norm_ratio", "post_projection_norm_ratio")
DECIMAL_GATES = ((Fraction(-1, 20), Fraction(1, 20)), (Fraction(4, 5), Fraction(5, 4)),
                 (Fraction(4, 5), Fraction(5, 4)))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def exact(value):
    return Fraction.from_float(float(value))


def fraction_record(value):
    return {"numerator": value.numerator, "denominator": value.denominator, "value": float(value)}


def exact_sum_extrema(block_options):
    """Check separable sums of local extrema with independent exact enumeration."""
    scale = max(value.denominator for options in block_options for value in options)
    # All denominators here are powers of two from represented binary64 entries.
    require(all(scale % value.denominator == 0 for options in block_options for value in options),
            "exact layer addition expects compatible binary64 denominators")
    integer_options = [[value.numerator * (scale // value.denominator) for value in options]
                       for options in block_options]
    separable = (sum(map(min, integer_options)), sum(map(max, integer_options)))
    enumerated = [sum(row) for row in product(*integer_options)]
    require(separable == (min(enumerated), max(enumerated)), "exact full Cartesian extrema did not replay")
    return tuple(Fraction(endpoint, scale) for endpoint in separable)


def exact_metric(profile, layer, left, right, metric):
    if metric == 0:
        mass = profile["source_mass"][layer]
        return exact(mass[left]) + exact(mass[right])
    return exact(profile[original.NORM_FIELDS[metric - 1]][layer, left, right])


def full_replacement_extrema(profile, mask, full_values, baseline):
    report = {}
    for metric, (name, (lower_gate, upper_gate)) in enumerate(zip(METRIC_NAMES, DECIMAL_GATES, strict=True)):
        block_options = [tuple(exact_metric(profile, layer, left, right, metric)
                               for left, right in product(original._siblings(a), original._siblings(b)))
                         for layer, (a, b) in enumerate(mask)]
        low, high = exact_sum_extrema(block_options)
        reference = sum(exact_metric(profile, layer, left, right, metric)
                        for layer, (left, right) in enumerate(mask))
        values = full_values[metric]
        if metric == 0:
            low, high = (low - reference) / HEAD_LOCATIONS, (high - reference) / HEAD_LOCATIONS
            values = values - baseline["mean_head_source_mass"]
        else:
            require(reference > 0, "the exact norm reference must be positive")
            low, high = low / reference, high / reference
            values = values / baseline[f"mean_{original.NORM_FIELDS[metric - 1]}"]
        floating = [float(values.min()), float(values.max())]
        require(np.allclose(floating, [float(low), float(high)], rtol=2e-15, atol=2e-15),
                "registered binary64 and exact additive extrema disagree beyond rounding")
        report[name] = {
            "minimum_exact": fraction_record(low), "maximum_exact": fraction_record(high),
            "binary64_enumerated_min_max": floating,
            "registered_decimal_gate": [float(lower_gate), float(upper_gate)],
            "max_strictly_below_lower_gate": high < lower_gate,
            "min_strictly_above_upper_gate": low > upper_gate,
            "lower_gate_minus_maximum_exact": fraction_record(lower_gate - high),
        }
    return report


def census(chosen, checks):
    return {"enumerated": int(chosen.sum()),
            **{name: int(np.count_nonzero(chosen & gate)) for name, gate in zip(GATE_NAMES, checks, strict=True)},
            "pass_all": int(np.count_nonzero(chosen & np.logical_and.reduce(checks)))}


def one_comparison(profile, registered, donor_mask):
    mask = original._validate_mask(registered["candidate"]["mask"])
    require(mask == donor_mask and registered["passed"] is False and not registered["controls"],
            "this diagnostic requires the same previously closed donor mask")
    baseline = original._summarize(profile, mask)
    require(baseline == registered["candidate"], "the registered recipient evaluation changed")
    by_block = [tuple(product((a, *original._siblings(a)), (b, *original._siblings(b)))) for a, b in mask]
    alternatives = np.array(list(product(*by_block)), dtype=np.intp)
    require(alternatives.shape == (4 ** HEAD_LOCATIONS, len(LAYERS), 2), "invalid keep-or-swap enumeration size")
    layers = np.arange(len(LAYERS))
    distances = np.count_nonzero(alternatives != np.array(mask), axis=(1, 2))
    left, right = alternatives[..., 0], alternatives[..., 1]
    values = (
        np.mean(profile["source_mass"][layers[:, None], alternatives], axis=(1, 2)),
        *(np.mean(profile[field][layers, left, right], axis=1) for field in original.NORM_FIELDS),
    )
    checks = original._matching_checks(baseline, *values)
    by_distance = {str(k): census(distances == k, checks) for k in range(HEAD_LOCATIONS + 1)}
    require(all(row["enumerated"] == comb(HEAD_LOCATIONS, int(k)) * 3 ** int(k) for k, row in by_distance.items()),
            "distance classes do not reproduce their binomial cardinalities")
    full = str(HEAD_LOCATIONS)
    require(by_distance[full] == registered["census"], "the full-replacement census did not replay exactly")
    balanced = [int(k) for k, row in by_distance.items() if row["pass_all"] > 0]
    twice_balanced = [int(k) for k, row in by_distance.items() if row["pass_all"] >= original.CONTROL_COUNT]
    return {
        "registered_mask_sha256": baseline["mask_sha256"],
        "full_replacement_all_census_fields_exact": True,
        "keep_or_swap_enumerated": len(alternatives),
        "by_hamming_distance": by_distance,
        "max_changed_heads_with_any_balance": max(balanced, default=None),
        "max_changed_heads_with_two_or_more_balanced": max(twice_balanced, default=None),
        "full_replacement_exact_extrema": full_replacement_extrema(
            profile, mask, tuple(v[distances == HEAD_LOCATIONS] for v in values), baseline),
    }


def profile_receipts(bundle):
    require(file_digest(original.__file__) == SELECTOR_PIN and file_digest(grade.__file__) == GRADER_PIN,
            "registered selector or grader source is not pinned")
    pooled = grade.authenticated(bundle / "head-geometry-pooled.safe.json", POOLED_PIN)
    require(pooled["study"] == "kam-wikisql-development-head-mask-selection-v1"
            and pooled["scope"] == "stock development geometry only"
            and all(pooled.get(k) == v for k, v in grade.PINS.items()), "the pooled selection authority changed")
    fits = pooled["fit_receipts"]
    require(set(fits) == set(map(str, SEEDS)), "pooled authority omitted a registered fit")
    profiles = {}
    for index, seed in enumerate(SEEDS):
        authority = fits[str(seed)]
        worker = grade.authenticated(bundle / f"head-geometry-{seed}.safe.json", authority["sha256"])
        required = grade.COMMON | {"phase": "stock_only", "seed": seed, "array_index": index, "paired_components": 48,
                                  "job_id": authority["job_id"], "adapter_sha256": authority["adapter_sha256"],
                                  "stock_profiles_exported": True}
        require(all(type(worker.get(k)) is type(v) and worker.get(k) == v for k, v in required.items()),
                "a worker differs from the published safe stock authority")
        profiles[seed] = original._validated_profile(worker["profiles"])
    return pooled, profiles


def summarize_group(group):
    return {
        "comparisons": len(group),
        "max_feasible_distance_histogram": Counter(str(row["max_changed_heads_with_any_balance"]) for row in group),
        "max_distance_with_two_or_more_histogram": Counter(str(row["max_changed_heads_with_two_or_more_balanced"]) for row in group),
        "balanced_alternatives_at_each_comparison_frontier": [
            row["by_hamming_distance"][str(row["max_changed_heads_with_any_balance"])]["pass_all"] for row in group],
        "full_replacement_comparisons_strictly_below_each_lower_gate": {
            metric: sum(row["full_replacement_exact_extrema"][metric]["max_strictly_below_lower_gate"] for row in group)
            for metric in METRIC_NAMES},
    }


def reduce(bundle):
    pooled, profiles = profile_receipts(bundle)
    registered = pooled["selection"]
    require(registered["all_own_and_ordered_transfer_matches_passed"] is False
            and registered["prospect_sha256"] == original.PLAN_SHA256
            and registered["geometry_only"] is True and registered["fixed_fit_ids"] == list(SEEDS)
            and registered["blocks_one_based"] == list(LAYERS), "the frozen selection is from a different admission")
    selection_hash = registered["selection_sha256"]
    require(sha256(original.DOMAIN + original._canonical({k: v for k, v in registered.items() if k != "selection_sha256"}))
            .hexdigest() == selection_hash, "the original mask commitment did not replay")
    masks = {seed: original._validate_mask(registered["candidate_masks"][str(seed)]["mask"]) for seed in SEEDS}
    matches = registered["comparisons_by_recipient_then_donor"]
    output, own, transferred = {}, [], []
    for recipient in SEEDS:
        output[str(recipient)] = {}
        for donor in SEEDS:
            row = one_comparison(profiles[recipient], matches[str(recipient)][str(donor)], masks[donor])
            output[str(recipient)][str(donor)] = row
            (own if recipient == donor else transferred).append(row)
    return {
        "study": STUDY, "scope": "posthoc stock development geometry, fixed registered masks only",
        "original_gate_amended": False, "further_masks_nominated": False, "new_outcomes_scored": False,
        "selector_sha256": SELECTOR_PIN, "pooled_receipt_sha256": POOLED_PIN, "selection_sha256": selection_hash,
        "source_script_sha256": file_digest(__file__), "fit_receipts": pooled["fit_receipts"],
        "gates": {"absolute_source_mass_difference": original.ABS_MASS_LIMIT,
                  "mean_pre_and_post_norm_ratios": list(original.DOSE_LIMITS)},
        "exact_extrema_note": "independent metric extrema on rational lifts of the saved binary64 profiles; extrema need not share a mask",
        "results_by_recipient_then_donor": output,
        "summary": {"own": summarize_group(own), "ordered_transfer": summarize_group(transferred),
                    "combined": summarize_group(own + transferred)},
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    parent = args.out.parent.lstat()
    require(stat.S_ISDIR(parent.st_mode) and stat.S_IMODE(parent.st_mode) == 0o700 and parent.st_uid == os.geteuid()
            and not args.out.parent.resolve().is_relative_to(args.receipts.resolve())
            and not args.out.exists() and not args.out.is_symlink(), "use a fresh output in a separate owner-only directory")
    grade.write_receipt(args.out, reduce(args.receipts))


if __name__ == "__main__":
    main()
