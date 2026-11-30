#!/usr/bin/env python3
"""Measure what the locked full-width probe can see in its training span."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit

from audit_kam_natural_data import digest
from diagnose_kam_qasper_projection_width import PHASES, VIEWS, WIDTHS, projection_fit
from fit_kam_qasper_sufficiency import RIDGE
from kam_math_kl_protocol import write_json
from prepare_kam_qasper_sufficiency import SEEDS, read


def span_basis(rows):
    _, singular, vectors = np.linalg.svd(rows, full_matrices=False)
    tolerance = np.finfo(rows.dtype).eps * max(rows.shape) * singular[0]
    return vectors[singular > tolerance], singular


def load_panel(path, lock_path):
    lock = read(lock_path)
    assert lock["width"] == WIDTHS[-1] and lock["bias"] == 0.
    receipts, tensors = {}, []
    dense_keys = [f"{p}_{k}" for p in PHASES for k in VIEWS] + ["train_intact"]
    for seed in SEEDS:
        json_path = path/f"projection-hidden-{seed}.json"
        capture = json_path.with_suffix(".npz")
        receipt = read(json_path)
        assert lock["source_capture_receipt_sha256"][json_path.stem] == digest(json_path)
        assert receipt["seed"] == seed and receipt["captures_sha256"] == digest(capture)
        assert receipt["adapter_sha256"] == lock["checkpoint_sha256"][str(seed)]
        receipts[json_path.stem] = digest(json_path)
        with np.load(capture, allow_pickle=False) as data:
            tensors.append({k:data[k] for k in dense_keys})
    rows = {k:np.stack([block[k] for block in tensors]).astype(np.float64) for k in dense_keys}
    width = lock["width"]
    scale = np.sqrt(32/width) / np.maximum(rows["train_intact"].reshape(-1,width).std(axis=0),.1)
    fit = (rows["train_removed"] - rows["train_sham"]) * scale
    heldout = (rows["calibration_removed"] - rows["calibration_sham"]) * scale
    return fit, heldout, np.array(lock["weights"],dtype=np.float64) / scale, receipts


def run(path, lock_path):
    fit, heldout, locked, receipts = load_panel(path,lock_path)
    width = WIDTHS[-1]
    train = fit.reshape(-1, width)
    val = heldout.reshape(-1, width)
    basis, singular = span_basis(train)
    projected = (val @ basis.T) @ basis
    reconstructed = (expit(-(train @ locked)) @ train) / (len(train)*RIDGE)
    residual = locked - reconstructed
    dual_train = train @ basis.T
    before = perf_counter()
    dual, dual_residual = projection_fit(dual_train)
    dual_seconds = perf_counter()-before
    before = perf_counter()
    primal, primal_residual = projection_fit(train)
    primal_seconds = perf_counter()-before
    unfolded = dual @ basis
    locked_scores = val @ locked
    agreement = np.sign(val @ unfolded) == np.sign(locked_scores)
    assert agreement.all()
    cosine = np.sum(projected**2,axis=-1) / np.sum(val**2,axis=-1)
    null_locked_norm = float(np.linalg.norm(locked - (locked @ basis.T) @ basis))
    return {"protocol":"kam-qasper-frozen-full-width-span-v1", "lock_sha256":digest(lock_path),
        "receipt_sha256":receipts,"input_dimension":width,"training_presentations":len(train),
        "training_rank":len(basis),"checkpoint_ranks":[len(span_basis(block)[0]) for block in fit],
        "largest_singular_value":float(singular[0]),"smallest_kept_singular_value":float(singular[len(basis)-1]),
        "calibration_presentations":len(val),"calibration_direction_matches":int(agreement.sum()),
        "calibration_fit_span_energy":{"p10":float(np.quantile(cosine,.1)),"median":float(np.median(cosine)),
            "p90":float(np.quantile(cosine,.9)),"mean_by_seed":cosine.reshape(len(SEEDS),-1).mean(axis=1).tolist()},
        "locked_orthogonal_weight_norm":null_locked_norm,"locked_head_norm":float(np.linalg.norm(locked)),
        "max_locked_score_change_when_projecting_inputs":float(np.max(np.abs(locked_scores - projected @ locked))),
        "gradient_residual_l2":float(RIDGE * np.linalg.norm(residual)),
        "stationary_reconstruction_l2":float(np.linalg.norm(residual)),
        "primal_refit":{"solver_seconds":primal_seconds,"gradient_l2":primal_residual},
        "span_refit":{"solver_seconds":dual_seconds,"gradient_l2":dual_residual,
                      "primal_weight_l2_difference":float(np.linalg.norm(unfolded-primal)),
                      "max_score_delta_vs_locked":float(np.max(np.abs(val @ unfolded - locked_scores)))}}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("capture", "lock", "output"):
        cli.add_argument(key,type=Path)
    args = cli.parse_args()
    write_json(args.output, run(args.capture, args.lock))
