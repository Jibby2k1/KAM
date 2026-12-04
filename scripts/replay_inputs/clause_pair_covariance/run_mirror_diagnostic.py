"""Inspect frozen two-clause mirror margins. Release only paired aggregate counts."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import ModuleType

import torch
from torch.nn import functional as F


STUDY = "kam-generated-clause-pair-mirror-diagnostic-v1"
RUNNER_PIN = "28809d60c6e7e22abbcb6544b43edc2f281a41ffcbe7619d885aa400ed5da558"
PARENT_PROTOCOL_PIN = "97332b9b28b0996239b9991e58b87d589b1bd2a32e694e96673c06f86ab88a34"
FIT_LOCK_PIN = "e8de249963c77d3b6c598bd2bde59d8861701ebffdde0e85682381999192e7b3"
PROSPECT_PIN = "8f57a372c94cd88117711116c773d6affb1c3a58a19d18f4804f6805e638f295"
ROLES = {"id": "mirror-diagnostic-v1:id", "shifted": "mirror-diagnostic-v1:shifted"}
ARMS = ("product", "context_silu", "context_square")
ANALYTIC_ABS_TOL = 2e-6
ANALYTIC_REL_TOL = 2e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read_pinned(path, pin):
    require(type(pin) is str and len(pin) == 64, "the expected digest must be frozen before this run")
    data = path.read_bytes()
    require(digest(data) == pin, f"source digest mismatch for {path.name}")
    return data


def load_runner(path, pin):
    data = read_pinned(path, pin)
    module = ModuleType(f"_frozen_clause_runner_{pin[:16]}")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    try:
        exec(compile(data, module.__file__, "exec"), module.__dict__)
    except BaseException:
        del sys.modules[module.__name__]
        raise
    return module


def admit_archives(runner, archives, lock_pin):
    directories = tuple(root / "checkpoints" for root in archives)
    require(len(directories) == 2 and directories[0].resolve() != directories[1].resolve(),
            "two distinct frozen archive roots are required")
    require(not (directories[0] / "fit-lock.json").samefile(directories[1] / "fit-lock.json"),
            "the two authenticated fit locks must be distinct files")
    # Verify both lock bytes prior to loading any checkpoint.
    for directory in directories:
        read_pinned(directory / "fit-lock.json", lock_pin)
    left, right = (runner.open_fit_lock(directory, lock_pin) for directory in directories)
    require(torch.equal(left[0], right[0]), "archived latent directions differ")
    require(left[1].keys() == right[1].keys(), "archived model rosters differ")
    return left[0], left[1], right[1]


def tensor_words_equal(left, right):
    return (left.dtype == right.dtype and left.shape == right.shape
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def count(bits):
    return int(bits.count_nonzero())


def signed_threshold_counts(center, odd):
    amplitude = odd.abs()
    return {
        "nonpositive_center": count(center <= 0),
        "positive_center_at_or_below_abs_odd": count((center > 0) & (center <= amplitude)),
        "center_above_abs_odd": count(center > amplitude),
        "positive_center_equal_abs_odd": count((center > 0) & (center == amplitude)),
    }


def mirror_summary(margins):
    require(margins.ndim == 2 and margins.shape[1] == 2 and margins.shape[0] > 0
            and bool(torch.isfinite(margins).all()), "expected two finite margins per family")
    first, second = margins.double().unbind(dim=1)
    center, odd = (first + second) / 2, (first - second) / 2
    strict = (first > 0) & (second > 0)
    even = center > 0
    rescued = even & ~strict
    strict_identity = (center > odd.abs()) == strict
    rescue_identity = ((0 < center) & (center <= odd.abs())) == rescued
    return {
        "first_correct": count(first > 0),
        "second_correct": count(second > 0),
        "strict_correct": count(strict),
        "mirror_average_correct": count(even),
        "strict_fail_average_correct": count(rescued),
        "first_ties": count(first == 0),
        "second_ties": count(second == 0),
        "average_ties": count(center == 0),
        "represented_strict_arithmetic_mismatches": count(~strict_identity),
        "represented_rescue_arithmetic_mismatches": count(~rescue_identity),
        "signed_threshold": signed_threshold_counts(center, odd),
    }, strict, even, center, odd


def paired_counts(left, right):
    require(left.shape == right.shape, "paired family arrays differ")
    return {
        "both_correct": count(left & right),
        "left_only_correct": count(left & ~right),
        "right_only_correct": count(~left & right),
        "both_fail": count(~left & ~right),
    }


def analytical_silu(model, families):
    a = F.linear(families.x.double(), model.x_weight.double())
    b = F.linear(families.y.double(), model.y_weight.double())
    coefficient = model.output_weight.double() / model.scale.double()
    plus, minus = (a + b) / 2, (a - b) / 2
    interaction = (plus * plus.tanh() - minus * minus.tanh()) @ coefficient
    linear = b @ coefficient
    sign = families.target.double()
    return sign * (families.stock.double() + interaction), sign * linear


def analytic_summary(center, odd, expected_center, expected_odd, strict, even):
    center_error = (center - expected_center).abs()
    odd_error = (odd - expected_odd).abs()
    kwargs = {"atol": ANALYTIC_ABS_TOL, "rtol": ANALYTIC_REL_TOL}
    return {
        "max_center_abs_difference": float(center_error.max()),
        "max_odd_abs_difference": float(odd_error.max()),
        "center_outside_tolerance": count(~torch.isclose(center, expected_center, **kwargs)),
        "odd_outside_tolerance": count(~torch.isclose(odd, expected_odd, **kwargs)),
        "distinct_strict_count": count((expected_center > expected_odd.abs()) != strict),
        "distinct_average_count": count((expected_center > 0) != even),
        "signed_threshold": signed_threshold_counts(expected_center, expected_odd),
    }


def checked_margins(models, payload):
    left, right = (model.paired_margins(payload) for model in models)
    require(tensor_words_equal(left, right), "independent archive replay differed at represented margins")
    return left


@torch.inference_mode()
def summarize_age(paired_models, families):
    stock_value = (families.target * families.stock)[:, None].expand(-1, 2)
    stock_summary, stock_strict, _, _, _ = mirror_summary(stock_value)
    swapped = replace(families, y=-families.y)
    summaries, estimates = {}, {}
    for arm in ARMS:
        models = paired_models[arm]
        leaf, estimates[arm] = {}, {}
        for condition, payload in (("original", families), ("partner_counterfactual", swapped)):
            represented = checked_margins(models, payload)
            summary, strict, even, center, odd = mirror_summary(represented)
            estimates[arm][condition] = (strict, even)
            if arm == "context_silu":
                expected_center, expected_odd = analytical_silu(models[0], payload)
                require(bool(torch.isfinite(expected_center).all() and torch.isfinite(expected_odd).all()),
                        "nonfinite analytical SiLU reconstruction")
                summary["analytic_fp64"] = analytic_summary(center, odd, expected_center, expected_odd, strict, even)
            else:
                summary["unequal_mirror_scores"] = count(odd != 0)
            leaf[condition] = summary
        leaf["original_vs_counterfactual"] = {
            mode: paired_counts(estimates[arm]["original"][index], estimates[arm]["partner_counterfactual"][index])
            for index, mode in enumerate(("strict", "mirror_average"))
        }
        leaf["original_vs_stock_strict"] = paired_counts(estimates[arm]["original"][0], stock_strict)
        summaries[arm] = leaf

    comparisons = {
        comparator: {
            mode: paired_counts(estimates["product"]["original"][index], estimates[comparator]["original"][index])
            for index, mode in enumerate(("strict", "mirror_average"))
        }
        for comparator in ("context_silu", "context_square")
    }
    return {"stock": stock_summary, "arms": summaries, "product_vs": comparisons}


def pool_numeric_leaves(rows):
    pooled = {}
    for key, first in rows[0].items():
        values = [row[key] for row in rows]
        if isinstance(first, dict):
            pooled[key] = pool_numeric_leaves(values)
        elif key.startswith("max_"):
            pooled[key] = max(values)
        else:
            pooled[key] = sum(values)
    return pooled


def replay(runner, archives, lock_pin):
    latent, left, right = admit_archives(runner, archives, lock_pin)
    require(tuple(runner.ARMS) == ARMS, "parent arm roster changed")
    roles = {}
    for law, role in ROLES.items():
        by_fit, panel_pins = {}, {}
        for seed in runner.SEEDS:
            families = runner.generate(seed, role, runner.HELD_FAMILIES, runner.ROLE_NOISE[law], latent)
            panel_pins[str(seed)] = families.digest()
            by_fit[str(seed)] = {}
            for age in runner.AGES:
                pair = {arm: (left[(seed, arm, age)], right[(seed, arm, age)]) for arm in ARMS}
                by_fit[str(seed)][str(age)] = summarize_age(pair, families)
        roles[law] = {
            "role": role, "noise_sd": runner.ROLE_NOISE[law], "families_per_fit": runner.HELD_FAMILIES,
            "by_fit_and_age": by_fit, "generated_panel_sha256_by_fit": panel_pins,
            "pooled_by_age": {
                str(age): pool_numeric_leaves([data[str(age)] for data in by_fit.values()]) for age in runner.AGES
            },
        }
    return roles


def main():
    parser = ArgumentParser(description=__doc__)
    for flag in ("runner", "parent-protocol", "prospect", "archive-one", "archive-two", "output"):
        parser.add_argument(f"--{flag}", required=True, type=Path)
    args = parser.parse_args()
    read_pinned(args.prospect, PROSPECT_PIN)
    read_pinned(args.parent_protocol, PARENT_PROTOCOL_PIN)
    archives = (args.archive_one.resolve(strict=True), args.archive_two.resolve(strict=True))
    require(not args.output.exists() and args.output.name.endswith(".safe.json"),
            "use a new aggregate-safe output filename")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runner = load_runner(args.runner.resolve(strict=True), RUNNER_PIN)
    roles = replay(runner, archives, FIT_LOCK_PIN)
    read_pinned(args.runner, RUNNER_PIN)
    read_pinned(args.parent_protocol, PARENT_PROTOCOL_PIN)
    read_pinned(args.prospect, PROSPECT_PIN)
    output = {
        "study": STUDY, "scope": "descriptive generated frozen checkpoint replay",
        "prospect_sha256": PROSPECT_PIN, "parent_protocol_sha256": PARENT_PROTOCOL_PIN,
        "runner_sha256": RUNNER_PIN, "implementation_sha256": digest(Path(__file__).read_bytes()),
        "fit_lock_sha256": FIT_LOCK_PIN, "independently_authenticated_archives": len(archives),
        "represented_margins_exact_across_archives": True, "seeds": list(runner.SEEDS), "ages": list(runner.AGES),
        "analytic_silu_tolerance": {"atol": ANALYTIC_ABS_TOL, "rtol": ANALYTIC_REL_TOL,
                                    "used_for_disagreement_reporting_only": True},
        "training_occurred": False, "family_outcomes_exported": False, "roles": roles,
    }
    data = (json.dumps(output, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(data)
    print(digest(data))


if __name__ == "__main__":
    main()
