"""Compute a pooled finite NLL decomposition on authenticated E716 held scores."""
from argparse import ArgumentParser
from hashlib import sha256
from math import fsum
import os
from pathlib import Path

import numpy as np

PROTOCOL_PIN = "be4ff716b9d9aab46cdd94ecddefede0d149a3dbea0e2a9eba5ee5322fdef96d"
STUDY = "kam-e727-finite-output-loss-v1"
TOLERANCE = 2e-12
DRAWS = 20_000
SEED = 716119
QUANTILES = (0.05 / 12, 1 - 0.05 / 12)


def check(condition, name):
    if not condition:
        raise ValueError("e727-" + name)


def log_prob(rows):
    centered = rows - rows.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def decompose(stock, edits, labels):
    """Return the correction, cost, independently measured gain and logit change range."""
    n = len(labels)
    check(stock.shape == (6, n, 256) and edits.shape == (6, 2, n, 256)
          and labels.shape == (n,) and labels.dtype == np.dtype("u1")
          and np.isfinite(stock).all() and np.isfinite(edits).all(), "finite-full-vocabulary")
    stock = stock[:, None].astype(np.float64)
    edits = edits.astype(np.float64)
    lp0 = log_prob(stock)
    lp1 = log_prob(edits)
    p0 = np.exp(lp0)
    p1 = np.exp(lp1)
    check((p0 > 0).all() and (p1 > 0).all(), "positive-represented-probabilities")
    delta = edits - stock
    delta -= delta.mean(axis=-1, keepdims=True)
    y = np.broadcast_to(labels[None, None, :, None], delta.shape[:-1] + (1,))
    observed = np.take_along_axis(delta, y, axis=-1)[..., 0]
    correction = observed - (p0 * delta).sum(axis=-1)
    movement = (p0 * (lp0 - lp1)).sum(axis=-1)
    gain = np.take_along_axis(lp1 - lp0, y, axis=-1)[..., 0]
    osc = np.ptp(delta, axis=-1)
    max_residual = float(np.max(np.abs(correction - movement - gain)))
    same = np.all(edits == stock, axis=-1)
    check(max_residual <= TOLERANCE and movement.min() >= -TOLERANCE
          and np.all(correction[same] == 0.) and np.all(movement[same] == 0.)
          and np.all(gain[same] == 0.), "exact-loss-identity-and-stock-null")
    return correction, movement, gain, osc, max_residual


def pooled_report(stock, edits, labels, primary):
    correction, movement, gain, osc, max_residual = decompose(stock, edits, labels)
    overall = np.stack([
        correction[:, 0], movement[:, 0], correction[:, 1], movement[:, 1],
        correction[:, 1] - correction[:, 0], movement[:, 1] - movement[:, 0],
    ], axis=-1).mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = rng.integers(0, len(labels), size=(DRAWS, len(labels)))
    bounds = np.quantile(overall[indices].mean(axis=1), QUANTILES, axis=0, method="inverted_cdf").T
    names = ("affine_target_correction", "affine_movement_cost",
             "residual_target_correction", "residual_movement_cost",
             "residual_minus_affine_target_correction", "residual_minus_affine_movement_cost")
    effects = (gain[:, 1] - gain[:, 0], gain[:, 1])
    for effect, key in zip(effects, ("affine_minus_residual_nll", "stock_minus_residual_nll"), strict=True):
        samples = effect.mean(axis=0)
        recompute = np.quantile(samples[indices].mean(axis=1), (.0125, .9875), method="inverted_cdf")
        check(abs(fsum(samples) / len(samples) - primary[key]["mean_gain_nats_per_byte"]) <= TOLERANCE
              and np.allclose(recompute, primary[key]["adjusted_interval"], rtol=0., atol=TOLERANCE),
              "independent-original-paired-nll-recovery")
    return {
        "stories": len(labels), "models": 6, "paired_draws": DRAWS, "paired_seed": SEED,
        "secondary_quantiles": list(QUANTILES),
        "secondary": {name: {"mean_nats_per_byte": fsum(overall[:, j]) / len(labels),
                            "adjusted_interval": bounds[j].tolist()} for j, name in enumerate(names)},
        "original_primary": primary, "identity_max_abs_residual_nats": max_residual,
        "derived_stock_null_verified": True,
        "descriptive": {
            name: {arm: {"mean_target_correction": float(correction[inds, j].mean()),
                         "mean_movement_cost": float(movement[inds, j].mean()),
                         "mean_nll_gain": float(gain[inds, j].mean()),
                         "mean_output_logit_oscillation": float(osc[inds, j].mean())}
                   for j, arm in enumerate(("affine", "nonlinear_residual"))}
            for name, inds in (("T-KAM-F", slice(0, None, 2)), ("T-WIDE", slice(1, None, 2)))
        },
    }


def run(args):
    from source_e716 import load_labels, load_role
    from summary_e716 import _authenticate_header, _role_arrays, authenticate_held_prerequisites
    from wire_e697 import read_array, read_wire

    check(sha256(args.protocol.read_bytes()).hexdigest() == PROTOCOL_PIN, "registered-protocol-bytes")
    fit = read_wire(args.selection, args.selection_sha256)
    val = read_wire(args.validation, args.validation_sha256)
    picks = np.asarray(authenticate_held_prerequisites(fit, args.selection_sha256, val, args.validation_sha256))
    official = read_wire(args.official_grade, args.official_grade_sha256)
    att = _authenticate_header(official, args.official_grade_sha256, "held", "held-aggregates-complete", {
        "status", "selection_sha256", "development_sha256", "selected_grid_ordinals", "selected_betas",
        "physical_grid_metric_bindings", "physical_shifts_reported", "physical_validity_by_role",
        "primary_all_family_paired_nll_gains", "descriptive", "inference", "decision",
    })
    check(official["selection_sha256"] == args.selection_sha256
          and official["development_sha256"] == args.validation_sha256
          and official["selected_grid_ordinals"] == picks.tolist()
          and att["physical_stage_sha256"] == args.parent_stage_sha256
          and att["source_sha256"] == args.worker_sha256 and att["score_sha256"] == args.score_sha256,
          "official-grade-ancestry")
    physical = read_wire(args.score, args.score_sha256)
    check(physical["status"] == "owner-physical-grid-sealed" and physical["role"] == "held"
          and physical["physical_stage_sha256"] == args.parent_stage_sha256
          and physical["source_sha256"] == args.worker_sha256
          and physical["source_qualification_sha256"] == args.qualification_sha256
          and physical["model_roster_sha256"] == att["model_roster_sha256"]
          and physical["physical_scope_verified"] is True and physical["model_reads_labels"] is False,
          "original-native-physics")
    parent = args.score.parent
    pins = physical["array_sha256"]
    n = 128
    stock = read_array(parent / "stock_logits.local.npy", pins["stock_logits"], (6, n, 256), "<f4")
    logits = read_array(parent / "logits.local.npy", pins["logits"], (6, 2, 17, n, 256), "<f4")
    valid = read_array(parent / "component_valid.local.npy", pins["component_valid"], (6, 2, n), "bool")
    worker, raw = load_role(args.worker, args.worker_sha256,
                            qualification_sha256=args.qualification_sha256, role="held")
    check(worker["source_stage_sha256"] == physical["source_stage_sha256"], "held-source-stage")
    _, truth = load_labels(args.labels, args.labels_sha256, worker, args.worker_sha256, raw)
    labels = np.frombuffer(truth, dtype="u1").copy()
    _, bindings, validity = _role_arrays(logits, valid, labels, stock, att, "held")
    check(bindings == official["array_bindings"] and validity == official["physical_validity"],
          "official-grade-exact-array-join")
    selected = logits[np.arange(6)[:, None], np.arange(2)[None], picks]
    result = pooled_report(stock, selected, labels, official["primary_all_family_paired_nll_gains"])
    return {
        **result, "study": STUDY, "status": "pooled-finite-loss-decomposition", "pooled_only": True,
        "protocol_sha256": PROTOCOL_PIN, "parent_stage_sha256": args.parent_stage_sha256,
        "parent_grade_sha256": args.official_grade_sha256, "stage_sha256": args.stage_sha256,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "original_decision_unchanged": True,
    }


def main():
    from wire_e697 import room, write_wire

    parser = ArgumentParser(description=__doc__)
    for name in ("protocol", "selection", "validation", "official-grade", "score", "worker", "labels", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("stage", "parent-stage", "selection", "validation", "official-grade", "score", "worker",
                 "labels", "qualification"):
        parser.add_argument("--" + name + "-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    room(args.output.parent)
    check(not args.output.exists(), "immutable-output")
    try:
        receipt = run(args)
    except (KeyError, ValueError, OSError, TypeError, RuntimeError) as error:
        reason = str(error)
        if not reason.startswith("e727-") or not reason.replace("-", "").isalnum():
            reason = f"e727-private-{type(error).__name__.lower()}"
        print(write_wire(args.output.with_name("stop.safe.json"),
                         {"study": STUDY, "status": "typed-stop", "reason": reason}))
        return 2
    print(write_wire(args.output, receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
