"""Decompose the stored readout enrichment at the frozen checkpoint."""

from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch


PROSPECT = "7dbee8e3b3730681e71d08051b16a0406b481895d4f50f8dd1e93831feb4605d"
OLD_READER = "8d3238802e6fac82e9ef0e3f8181e121396ce374bd1763ae25686787efaadefc"
OLD_PROSPECT = "1db950fd98797f39d369e2c5eefc45d18cf85bcef1e12d9c2ae1dc20064ac519"
OLD_RECEIPT = "dd839f2fa27e0b8928d87e11d84a2d09bb923e742d3e0fa4908b4e669a25cebe"
RUNNER = "b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d"
GENERATOR = "3c0eb6c8a3f80568eb5420c6ab188d8516ea56bc81f462c71a927df258a65110"
FIT_LOCK = "517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde"
SELECTION = "165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3"
SEEDS = tuple(range(731531, 731543))
ARMS = ("full", "frozen_factors", "direct_matrix")
AGE, RATE = 512, .045
MATRIX_DIM = 16
DOMINANCE_SHARE = 2 / 3
DOMINANCE_FITS = 10
TOLERANCE = 2e-12
ANGLE_TOLERANCE = 2e-14
STUDY = "kam-generated-clause-factor-angle-mass-enrichment-v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signed(path, expected):
    data = path.read_bytes()
    require(sha256(data).hexdigest() == expected, f"Frozen input mismatch: {path.name}")
    return data


def read_original_inspector(path):
    source = signed(path, OLD_READER)
    spec = importlib.util.spec_from_file_location("factor_tangent_reference", path)
    require(spec is not None and spec.loader is not None, "could not load the pinned tangent reader")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(source, str(path), "exec"), module.__dict__)
    require((module.PROSPECT, module.FIT_LOCK, module.RUNNER, module.GENERATOR, module.SELECTION,
             module.SEEDS, module.ARMS) == (OLD_PROSPECT, FIT_LOCK, RUNNER, GENERATOR, SELECTION, SEEDS, ARMS),
            "prior reader authorities changed")
    return module


def factor_coordinates(left, right, unit_left, unit_right):
    arrays = (left, right, unit_left, unit_right)
    require(all(v.dtype == torch.float64 and v.device.type == "cpu"
                and bool(torch.isfinite(v).all()) for v in arrays), "factor geometry requires finite CPU FP64")
    require(left.ndim == 2 and left.shape == right.shape and len(left) > 0
            and unit_left.shape == unit_right.shape == (left.shape[1],), "incompatible factor slots and teacher directions")
    require(all(math.isclose(float(v.norm()), 1., rel_tol=0, abs_tol=ANGLE_TOLERANCE)
                for v in (unit_left, unit_right)), "teacher direction changed unit normalization")
    mass = left.square().sum(dim=1) * right.square().sum(dim=1)
    require(bool(torch.isfinite(mass).all()) and bool((mass > 0.).all())
            and math.isfinite(float(mass.sum())), "zero or nonfinite slot mass cannot participate in the cross")
    alignment = (left @ unit_left).square() * (right @ unit_right).square() / mass
    require(bool(torch.isfinite(alignment).all()) and bool((alignment >= 0.).all())
            and bool((alignment <= 1. + ANGLE_TOLERANCE).all()), "invalid squared teacher alignment")
    return mass, alignment


def enrichment(mass, angle):
    require(mass.shape == angle.shape, "hybrids require the same original factor slot roster")
    result = MATRIX_DIM * float(mass @ angle) / float(mass.sum())
    require(math.isfinite(result), "nonfinite hybrid enrichment")
    return result


def decompose(frozen, learned):
    mass0, angle0 = frozen
    mass1, angle1 = learned
    e00, e01, e10, e11 = (
        enrichment(mass0, angle0), enrichment(mass0, angle1),
        enrichment(mass1, angle0), enrichment(mass1, angle1),
    )
    a0, a1 = e01 - e00, e11 - e10
    n0, n1 = e10 - e00, e11 - e01
    angular = .5 * (a0 + a1)
    relative_mass = .5 * (n0 + n1)
    total = e11 - e00
    require(abs(angular + relative_mass - total) <= TOLERANCE, "factor decomposition did not close")
    return {"frozen_norm_frozen_direction": e00, "frozen_norm_learned_direction": e01,
            "learned_norm_frozen_direction": e10, "learned_norm_learned_direction": e11,
            "angular_direction": angular, "relative_norm_mass": relative_mass,
            "path_interaction": a1 - a0, "endpoint_change": total,
            "unit_weight_direction_change": MATRIX_DIM * float((angle1 - angle0).mean()),
            "angular_change_at_frozen_norm": a0, "angular_change_at_learned_norm": a1,
            "mass_change_at_frozen_angle": n0, "mass_change_at_learned_angle": n1,
            "absolute_decomposition_closure": abs(angular + relative_mass - total)}


def mean(values):
    return math.fsum(values) / len(values)


def fields_summary(cases):
    result = {}
    for key in next(iter(cases.values())):
        values = [row[key] for row in cases.values()]
        result[key] = {"mean": mean(values), "min": min(values), "max": max(values),
                       "positive": sum(value > 0. for value in values),
                       "negative": sum(value < 0. for value in values),
                       "ties": sum(value == 0. for value in values)}
    return result


def descriptive_dominance(cases, summaries):
    angular = summaries["angular_direction"]["mean"]
    mass = summaries["relative_norm_mass"]["mean"]
    magnitude = abs(angular) + abs(mass)
    shares = (abs(angular) / magnitude, abs(mass) / magnitude) if magnitude else (None, None)
    fields = ("angular_direction", "relative_norm_mass")
    larger = [
        sum(row[key] > 0. and abs(row[key]) > abs(row[other]) for row in cases.values())
        for key, other in (fields, fields[::-1])
    ]
    positive_total = summaries["endpoint_change"]["mean"] > 0.
    called = [key for i, key in enumerate(fields) if positive_total and summaries[key]["mean"] > 0.
              and shares[i] is not None and shares[i] >= DOMINANCE_SHARE and larger[i] >= DOMINANCE_FITS]
    require(len(called) <= 1, "dominance rule admitted incompatible labels")
    return {"classification": called[0] if called else "no_descriptive_dominance",
            "absolute_pooled_shares": dict(zip(fields, shares, strict=True)),
            "positive_strictly_larger_fixed_fits": dict(zip(fields, larger, strict=True)),
            "required_share": DOMINANCE_SHARE, "required_fixed_fits": DOMINANCE_FITS}


def read_prior(primary, replay, original):
    require(primary.resolve() != replay.resolve() and not primary.samefile(replay), "prior reruns are not independent files")
    primary_bytes, replay_bytes = (signed(path, OLD_RECEIPT) for path in (primary, replay))
    require(primary_bytes == replay_bytes, "the prior independent outputs differ")
    prior = json.loads(primary_bytes)
    require(prior["study"] == original.STUDY and prior["prospect_sha256"] == OLD_PROSPECT
            and prior["implementation_sha256"] == OLD_READER and prior["fit_lock_sha256"] == FIT_LOCK
            and prior["selected_rates_sha256"] == SELECTION and prior["runner_sha256"] == RUNNER
            and prior["generator_sha256"] == GENERATOR and prior["fixed_seeds"] == list(SEEDS)
            and prior["held_roles_opened"] is False, "old aggregate differs in role or method")
    return prior


def previous_parity(prior, checks, cases):
    previous_pairs = prior["paired_comparisons"]["0.045"]["512"]
    full_checked = 0
    numerical = []
    for seed, (learned, frozen) in checks.items():
        old = prior["fixed_fit_geometry"]["0.045"][seed]["512"]
        require(learned == old["full"] and frozen == old["frozen_factors"],
                "existing tangent endpoint, trace or spectrum did not replay exactly")
        case = cases[seed]
        origins = (
            (case["frozen_norm_frozen_direction"], frozen["total"]["enrichment"]),
            (case["learned_norm_learned_direction"], learned["readout"]["enrichment"]),
            (case["endpoint_change"], previous_pairs["full_readout_minus_frozen"]["by_fixed_fit"][seed]),
            (learned["total"]["enrichment"] - learned["readout"]["enrichment"],
             previous_pairs["full_minus_its_readout"]["by_fixed_fit"][seed]),
            (learned["total"]["enrichment"] - frozen["total"]["enrichment"],
             previous_pairs["full_minus_frozen"]["by_fixed_fit"][seed]),
        )
        errors = [abs(actual - reference) for actual, reference in origins]
        require(max(errors) <= TOLERANCE, "new enrichment does not match the sealed tangent aggregate")
        numerical.extend(errors)
        full_checked += 1
    aggregate_error = abs(mean([row["endpoint_change"] for row in cases.values()])
                          - previous_pairs["full_readout_minus_frozen"]["mean"])
    require(aggregate_error <= TOLERANCE and full_checked == len(SEEDS),
            "earlier pooled enrichment contrast did not reproduce")
    return {"fixed_fit_tangent_replays_exact": full_checked,
            "original_max_abs_numerical_parity_error": max(numerical),
            "original_pooled_readout_contrast": previous_pairs["full_readout_minus_frozen"]["mean"],
            "pooled_readout_contrast_absolute_parity_error": aggregate_error}


@torch.no_grad()
def analyze(args):
    signed(args.prospect, PROSPECT)
    signed(args.prior_prospect, OLD_PROSPECT)
    signed(args.generator, GENERATOR)
    original = read_original_inspector(args.prior_reader)
    prior = read_prior(args.prior_primary, args.prior_replay, original)
    runner = original.import_pinned(args.runner, RUNNER)
    reference = runner.parent_runner(args.generator)
    selected = runner.open_selection(reference, args.selection, SELECTION)
    require(selected == dict.fromkeys(ARMS, RATE), "selected rates differ at 512 labels")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    latent, models, _ = runner.open_fit(reference, args.archive, FIT_LOCK, "main-fit", SEEDS,
                                        runner.config_grid(selected), SELECTION)
    unit_left, unit_right = (v.double() / v.double().norm() for v in latent)
    geometry = original.teacher_geometry(*[entry.double() for entry in latent])
    cases, checks = {}, {}
    for seed in SEEDS:
        learned, frozen = (models[(seed, arm, RATE, AGE)] for arm in ("full", "frozen_factors"))
        require(learned.left.shape == frozen.left.shape == (30, 4), "stored factor slot roster changed")
        def coordinates(model):
            return factor_coordinates(model.left.detach().double(), model.right.detach().double(),
                                      unit_left, unit_right)
        cases[str(seed)] = decompose(coordinates(frozen), coordinates(learned))
        checks[str(seed)] = (original.inspect_model("full", learned, geometry),
                             original.inspect_model("frozen_factors", frozen, geometry))
    previous = previous_parity(prior, checks, cases)
    summaries = fields_summary(cases)
    return {"study": STUDY, "scope": "post_first_result_checkpoint_only_stored_factor_coordinates",
            "prospect_sha256": PROSPECT, "prior_prospect_sha256": OLD_PROSPECT,
            "prior_reader_sha256": OLD_READER, "prior_pair_safe_sha256": OLD_RECEIPT,
            "fit_lock_sha256": FIT_LOCK, "runner_sha256": RUNNER, "generator_sha256": GENERATOR,
            "selection_sha256": SELECTION, "implementation_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch": str(torch.__version__), "threads": torch.get_num_threads(),
            "age_distinct_labels": AGE, "selected_rate": RATE, "factor_slots": 30,
            "matrix_dimension": MATRIX_DIM, "fixed_fit_seeds": list(SEEDS),
            "checkpoint_authorities_admitted": len(models), "checkpoints_in_factor_decomposition": 2 * len(SEEDS),
            "held_roles_opened": False, "examples_scored": 0, "optimizer_steps_taken": 0,
            "pooled": summaries, "fixed_fit_summaries": cases, "prior_parity": previous,
            "dominance_rule": descriptive_dominance(cases, summaries)}


def main():
    parser = ArgumentParser(description=__doc__)
    for key in ("prospect", "prior-prospect", "prior-reader", "prior-primary", "prior-replay",
                "runner", "generator", "selection", "archive", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    result = analyze(args)
    encoded = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with args.out.open("xb") as stream:
        stream.write(encoded)
    args.out.chmod(0o600)
    print(sha256(encoded).hexdigest())


if __name__ == "__main__":
    main()
