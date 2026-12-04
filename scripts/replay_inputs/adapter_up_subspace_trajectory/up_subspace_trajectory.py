"""Measure authenticated checkpoint up-column geometries without running models."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec
from itertools import combinations, product
from pathlib import Path
from statistics import fmean
import math
import os

import torch


LOADER_SHA256 = "0a6a45c4bec1aef41c88741bba8ac7ac7d2e663b04233628c2d0dd2c1446ba8d"
PROTOCOL_SHA256 = "3a202bcd7fbba0f70dc3db4db81e31e08ef81e80a86d068729f270614d6fb764"
loader_spec = find_spec("live_operator_shape")
if loader_spec is None or loader_spec.origin is None:
    raise ImportError("the registered live_operator_shape.py is required on PYTHONPATH")
if sha256(Path(loader_spec.origin).read_bytes()).hexdigest() != LOADER_SHA256:
    raise ImportError("live_operator_shape.py differs from the registered loader")
import live_operator_shape as authority


STUDY = "kam-live-token-adapter-up-subspace-trajectory-v1"
AGES, ARMS, LAYERS, SEEDS = authority.AGES, authority.ARMS, authority.LAYERS, authority.SEEDS
BLOCKS = tuple(layer + 1 for layer in LAYERS)
AMBIENT, WIDTH = authority.SHAPES["up"]
PRECISIONS = ("stored_fp32", "rounded_bf16")
PRIMARY_BLOCK, PRIMARY_AGES = 16, (64, 256)
THRESHOLD, EPS, TOLERANCE = .05, torch.finfo(torch.float64).eps, 2e-11
AGE_PAIRS, FIT_PAIRS = tuple(combinations(AGES, 2)), tuple(combinations(SEEDS, 2))
STATES = tuple(product(SEEDS, ARMS, AGES))
QUANTILES = (0., .10, .25, .50, .75, .90, 1.)
SPECTRUM_KEYS = ("min", "p10", "p25", "median", "p75", "p90", "max")


@dataclass(frozen=True)
class Basis:
    frame: torch.Tensor
    audit: dict


def bound_roundoff(value, lower=0., upper=1.):
    authority.require(math.isfinite(value) and lower-TOLERANCE <= value <= upper+TOLERANCE,
                      "theoretically bounded geometry fell outside rounding tolerance")
    return min(upper, max(lower, value))


def make_basis(weight):
    """Return the resolved full column basis and its numerical checks."""
    authority.require(isinstance(weight, torch.Tensor) and weight.ndim == 2
                      and weight.dtype == torch.float64 and weight.device.type == "cpu"
                      and 1 <= weight.shape[1] <= weight.shape[0]
                      and bool(torch.isfinite(weight).all()), "invalid finite CPU FP64 up operand")
    ambient, width = weight.shape
    basis, singular, _ = torch.linalg.svd(weight, full_matrices=False)
    largest, smallest = float(singular[0]), float(singular[-1])
    rank_tol = ambient * EPS * largest
    rank = int(torch.count_nonzero(singular > rank_tol))
    authority.require(largest > 0. and rank == width, "up column range is numerically rank-deficient")
    gram_error = float((basis.T @ basis - torch.eye(width, dtype=torch.float64)).abs().max())
    reconstruction_error = float(torch.linalg.vector_norm(weight-basis @ (basis.T @ weight))
                                 / torch.linalg.vector_norm(weight))
    authority.require(math.isfinite(gram_error) and gram_error <= TOLERANCE
                      and math.isfinite(reconstruction_error) and reconstruction_error <= TOLERANCE,
                      "up basis failed orthonormality or relative reconstruction")
    return Basis(basis, {
        "rank": rank, "sigma_max": largest, "sigma_min": smallest,
        "sigma_min_over_max": smallest/largest, "relative_rank_cutoff": ambient*EPS,
        "orthonormality_max_abs": gram_error, "input_projection_relative_frobenius_error": reconstruction_error,
    })


def basis_pair(left, right):
    """Calculate principal cosines and independently verify projector identities."""
    a, b = left.frame, right.frame
    authority.require(a.shape == b.shape, "only equal-rank column ranges can be compared")
    width = a.shape[1]
    cross = a.T @ b
    raw_cosines = torch.linalg.svdvals(cross)
    authority.require(bool(torch.isfinite(raw_cosines).all()) and float(raw_cosines[-1]) >= -TOLERANCE
                      and float(raw_cosines[0]) <= 1.+TOLERANCE, "principal-angle spectrum is out of range")
    cosines = raw_cosines.clamp(0., 1.)
    affinity = bound_roundoff(float(cosines.square().mean()))
    trace_affinity = float(cross.square().sum()) / width
    left_residual = float((a-b @ cross.T).square().sum()) / width
    right_residual = float((b-a @ cross).square().sum()) / width
    checks = {
        "thin_trace_identity_abs_error": abs(affinity-trace_affinity),
        "left_projector_identity_abs_error": abs(affinity+left_residual-1.),
        "right_projector_identity_abs_error": abs(affinity+right_residual-1.),
    }
    authority.require(all(math.isfinite(value) and value <= TOLERANCE for value in checks.values()),
                      "projector identities failed reconciliation")
    quantiles = torch.quantile(cosines, torch.tensor(QUANTILES, dtype=torch.float64), interpolation="linear")
    return {
        "affinity": affinity, "normalized_projector_distance": math.sqrt(1.-affinity),
        "cosines": {**dict(zip(SPECTRUM_KEYS, quantiles.tolist(), strict=True)), "mean": float(cosines.mean())},
        **checks,
    }


def site_bases(weights):
    authority.require(set(weights) == set(STATES), "missing or extra archived state")
    converted = {name: {} for name in PRECISIONS}
    for state in STATES:
        weight = weights[state]
        authority.require(isinstance(weight, torch.Tensor) and weight.dtype == torch.float32
                          and weight.device.type == "cpu" and weight.ndim == 2,
                          "only stored CPU FP32 up weights can be recast")
        for name, values in zip(PRECISIONS, (weight.double(), weight.bfloat16().double()), strict=True):
            try:
                converted[name][state] = make_basis(values)
            except authority.ShapeStop as error:
                raise authority.ShapeStop(f"state {state}, {name}: {error}") from error
    return converted


def state_tags(state):
    return dict(zip(("seed", "arm", "age"), state, strict=True))


def measure_site(block, weights):
    """Consume one complete block of states without keeping raw basis vectors."""
    converted = site_bases(weights)
    representations = {}
    for precision, bank in converted.items():
        within_fit = [
            {"seed": seed, "arm": arm, "ages": [early, late],
             **basis_pair(bank[seed, arm, early], bank[seed, arm, late])}
            for seed, arm, (early, late) in product(SEEDS, ARMS, AGE_PAIRS)
        ]
        between_arms = [
            {"seed": seed, "age": age, **basis_pair(*(bank[seed, arm, age] for arm in ARMS))}
            for seed, age in product(SEEDS, AGES)
        ]
        between_fits = [
            {"seeds": [first, second], "arm": arm, "age": age,
             **basis_pair(bank[first, arm, age], bank[second, arm, age])}
            for arm, age, (first, second) in product(ARMS, AGES, FIT_PAIRS)
        ]
        donor_means = [
            {"recipient_seed": seed, "arm": arm, "age": age,
             "donor_seeds": [donor for donor in SEEDS if donor != seed],
             "mean_affinity": fmean(row["affinity"] for row in between_fits
                                    if row["arm"] == arm and row["age"] == age and seed in row["seeds"])}
            for seed, arm, age in STATES
        ]
        representations[precision] = {
            "bases": [{**state_tags(state), **bank[state].audit} for state in STATES],
            "within_fit_age_pairs": within_fit, "same_age_matched_arm_pairs": between_arms,
            "same_age_same_arm_cross_fit_pairs": between_fits, "two_other_fit_affinity_means": donor_means,
        }
    return {"block": block, "zero_based_layer": block-1, "representations": representations,
            "same_checkpoint_precision_pairs": [
                {**state_tags(state), **basis_pair(*(converted[name][state] for name in PRECISIONS))}
                for state in STATES
            ]}


def primary_summary(sites):
    authority.require([site["block"] for site in sites] == list(BLOCKS), "the four blocks differ from the frozen roster")
    focus = sites[BLOCKS.index(PRIMARY_BLOCK)]["representations"]
    report = {}
    for precision in PRECISIONS:
        rows = [row for row in focus[precision]["within_fit_age_pairs"] if tuple(row["ages"]) == PRIMARY_AGES]
        selected = {(row["seed"], row["arm"]): row["affinity"] for row in rows}
        authority.require(len(rows) == len(selected) and set(selected) == set(product(SEEDS, ARMS)),
                          "fixed primary age pair is incomplete or duplicated")
        pairs = [{"seed": seed, "linear_affinity": selected[seed, ARMS[0]], "silu_affinity": selected[seed, ARMS[1]],
                  "silu_minus_linear": selected[seed, ARMS[1]]-selected[seed, ARMS[0]]} for seed in SEEDS]
        differences = [pair["silu_minus_linear"] for pair in pairs]
        mean = fmean(differences)
        if precision == PRECISIONS[0]:
            decision = "no_consistent_material_difference"
            if mean >= THRESHOLD and all(value > 0. for value in differences):
                decision = "material_higher_silu_affinity"
            elif mean <= -THRESHOLD and all(value < 0. for value in differences):
                decision = "material_lower_silu_affinity"
        else:
            decision = None
        report[precision] = {"paired_seeds": pairs, "mean_silu_minus_linear": mean, "primary_decision": decision}
    return {"block": PRIMARY_BLOCK, "ages": list(PRIMARY_AGES), "threshold": THRESHOLD,
            "decision_representation": PRECISIONS[0], **report}


def load_grid(work, authority_path):
    """Authenticate the exact original archive before carrying any up matrices forward."""
    roster, checkpoints, sites = [], {}, {block: {} for block in BLOCKS}
    for seed, fits in authority.registered_fits(work, authority_path):
        roster.append(seed)
        checkpoints[str(seed)] = {}
        for arm in ARMS:
            identity, expected = fits[arm]
            pins = expected["checkpoints"]
            checkpoints[str(seed)][arm] = {
                "checkpoint_sha256": pins, "training_receipt_sha256": expected["training_receipt_sha256"],
            }
            for age in AGES:
                archive = work / f"adapter-{seed}-{arm}-{age}.pt"
                state = authority.load_state(archive, pins[str(age)], age, identity)
                for slot, block in enumerate(BLOCKS):
                    sites[block][seed, arm, age] = state[f"{slot}.up.weight"]
                del state
    authority.require(tuple(roster) == SEEDS and all(set(weights) == set(STATES) for weights in sites.values()),
                      "archive does not cover the fixed 24 states at each block")
    return sites, checkpoints


@torch.inference_mode()
def run(work, fit_authority, protocol, protocol_sha):
    authority.require(protocol_sha == PROTOCOL_SHA256, "the independent protocol pin differs")
    authority.pinned(protocol, PROTOCOL_SHA256)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights, checkpoints = load_grid(work, fit_authority)
    measured = []
    for block in BLOCKS:
        try:
            measured.append(measure_site(block, weights.pop(block)))
        except authority.ShapeStop as error:
            raise authority.ShapeStop(f"block {block}: {error}") from error
    return {
        "study": STUDY, "protocol_sha256": PROTOCOL_SHA256,
        "implementation_sha256": authority.digest(Path(__file__).read_bytes()), "loader_sha256": LOADER_SHA256,
        "fit_authority_sha256": authority.AUTHORITY_PIN, "fit_layout_sha256": authority.FIT_LAYOUT_PIN,
        "training_sha256": authority.TRAINING_PIN, "training_archive_sha256": authority.ARCHIVE_PIN,
        "checkpoint_count": len(STATES), "checkpoint_provenance": checkpoints,
        "axes": {"seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES),
                 "blocks": list(BLOCKS), "zero_based_layers": list(LAYERS)},
        "cpu": {"torch": str(torch.__version__), "dtype": "float64", "threads": 1, "absolute_tolerance": TOLERANCE},
        "random_plane_reference": {"expected_affinity": WIDTH/AMBIENT, "rank": WIDTH, "ambient": AMBIENT,
                                   "reference_kind": "analytical_Haar_expectation_no_significance_test"},
        "model_loaded": False, "inference_run": False, "optimization_run": False, "outcomes_opened": False,
        "sites": measured, "primary": primary_summary(measured),
    }


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("work", "fit-authority", "protocol", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    authority.require(not os.path.lexists(args.out), "result output already exists")
    result = run(args.work, args.fit_authority, args.protocol, args.protocol_sha256)
    authority.write_once(args.out, result)
    print(authority.digest(args.out.read_bytes()), args.out.name)


if __name__ == "__main__":
    main()
