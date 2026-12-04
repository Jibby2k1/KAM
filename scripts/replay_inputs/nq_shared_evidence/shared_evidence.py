#!/usr/bin/env python3
"""Compute outcome-blind, article-held and fit-held shared write geometry."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

import numpy as np


STUDY = "kam-nq-shared-evidence-direction-v1"
FITS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 256)
WORLDS = ("intact", "removed", "sham")
CAPSULE_KEYS = {"up_writes", "up_effective", "up_checkpoint", "ids", "widths", "fits", "arms", "ages", "worlds"}
FOLD_DOMAIN = "kam:nq:shared-evidence:fold:v1:"
FOLDS = 4
RANKS = (4, 8)
TOL = 4096 * np.finfo(np.float64).eps
BOOTSTRAP_SEED, HAAR_SEED, SIGN_SEED = 901253, 901254, 901255
BOOTSTRAP_DRAWS, CONTROL_DRAWS = 20_000, 256
TARGET = .05
HEX = re.compile(r"[0-9a-f]{64}\Z")
BANDS = ("2k-4k", "4k-8k")


@dataclass(frozen=True)
class Dimensions:
    articles: int = 52
    hidden: int = 4096
    up_width: int = 64
    minimum_band: int = 20


@dataclass(frozen=True)
class State:
    basis: np.ndarray
    unit: np.ndarray
    usable_pair: np.ndarray
    diagnostics: dict


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def raw_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def bf16_words(fp32):
    words = np.ascontiguousarray(fp32).view(np.uint32)
    return (words + np.uint32(0x7FFF) + ((words >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)


def admit(arrays, dims):
    require(set(arrays) == CAPSULE_KEYS, "unexpected analytical capsule fields")
    for name, correct, kind in (("fits", FITS, "iu"), ("ages", AGES, "iu"),
                                ("arms", ARMS, "U"), ("worlds", WORLDS, "U")):
        values = arrays[name]
        require(values.ndim == 1 and values.dtype.kind in kind and tuple(values.tolist()) == correct,
                "changed capsule state order")
    ids, widths = arrays["ids"], arrays["widths"]
    require(ids.shape == widths.shape == (dims.articles,) and ids.dtype.kind == "U"
            and all(HEX.fullmatch(name) for name in ids.tolist())
            and ids.tolist() == sorted(set(ids.tolist())), "opaque article roster is invalid or unordered")
    require(widths.dtype.kind in "iu" and ((widths > 2048) & (widths <= 8128)).all(), "invalid native width")
    bands = (widths > 4096).astype(np.int64)
    require(min(np.bincount(bands, minlength=2)) >= dims.minimum_band, "fixed width band is incomplete")
    states = (len(FITS), len(ARMS), len(AGES))
    writes, effective, checkpoint = (arrays[name] for name in ("up_writes", "up_effective", "up_checkpoint"))
    require(writes.shape == (*states, dims.articles, len(WORLDS), dims.hidden)
            and effective.shape == checkpoint.shape == (*states, dims.hidden, dims.up_width),
            "native write or up weight geometry differs")
    require(all(x.dtype == np.float32 and np.isfinite(x).all() for x in (writes, effective, checkpoint)),
            "writes and matrices must preserve finite float32 words")
    require(((np.ascontiguousarray(writes).view(np.uint32) & np.uint32(0xFFFF)) == 0).all(),
            "saved native writes do not preserve represented BF16 words")
    require(np.array_equal(np.ascontiguousarray(effective).view(np.uint32), bf16_words(checkpoint)),
            "effective up matrix differs from the represented BF16 checkpoint matrix")
    return ids.tolist(), bands, writes, effective, checkpoint


def fixed_folds(ids, bands):
    result = np.full(len(ids), -1, dtype=np.int64)
    for band in range(len(BANDS)):
        order = sorted(np.flatnonzero(bands == band),
                       key=lambda i: sha256((FOLD_DOMAIN + ids[i]).encode("ascii")).digest())
        for nth, i in enumerate(order):
            result[i] = nth % FOLDS
    require((result >= 0).all(), "an article did not receive its locked fold")
    return result


def stat3(values):
    return {"count": int(len(values)), "minimum": float(np.min(values)) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "maximum": float(np.max(values)) if len(values) else None}


def span(matrix):
    basis, singular, _ = np.linalg.svd(matrix.astype(np.float64), full_matrices=False)
    rank = int(np.sum(singular > TOL * singular[0])) if len(singular) else 0
    return basis[:, :rank], (float(singular[0] / singular[rank - 1]) if rank else None)


def normalize(values, lower):
    length = np.linalg.norm(values, axis=-1)
    usable = length > lower
    unit = np.divide(values, length[..., None], out=np.zeros_like(values), where=usable[..., None])
    return unit, length, usable


def state_geometry(writes, effective, checkpoint):
    # Subtract represented native writes in FP64 before any normalization.
    intact, removed, sham = np.moveaxis(writes.astype(np.float64), 1, 0)
    raw = np.stack((sham - removed, intact - sham), axis=1)
    raw_unit, raw_norm, raw_valid = normalize(raw, 0.0)
    basis, condition = span(effective)
    other, condition_other = span(checkpoint)
    coordinates = raw @ basis
    unit, projected_norm, valid = normalize(coordinates, TOL * raw_norm)
    other_unit, other_norm, other_valid = normalize(raw @ other, TOL * raw_norm)
    pair = valid.all(axis=1)
    raw_pair = raw_valid.all(axis=1)
    span_cosine = np.sum((unit @ (basis.T @ other)) * other_unit, axis=-1)
    off_span = np.linalg.norm(raw - coordinates @ basis.T, axis=-1)
    diagnostics = {"effective_up_rank": basis.shape[1], "effective_up_condition": condition,
                   "checkpoint_up_rank": other.shape[1], "checkpoint_up_condition": condition_other,
                   "usable_pairs": int(pair.sum()),
                   "both_raw_directions_cosine": stat3(np.sum(raw_unit[:, 0] * raw_unit[:, 1], axis=-1)[raw_pair])}
    for j, name in enumerate(("evidence", "editorial")):
        nz = raw_valid[:, j]
        both = valid[:, j] & other_valid[:, j]
        projected_nonzero = projected_norm[:, j] > 0
        diagnostics[name] = {
            "raw_zero": int((~nz).sum()),
            "projected_zero": int((~projected_nonzero).sum()),
            "projected_numerically_unusable": int((projected_nonzero & ~valid[:, j]).sum()),
            "raw_norm": stat3(raw_norm[:, j]),
            "effective_projected_norm": stat3(projected_norm[:, j]),
            "checkpoint_projected_norm": stat3(other_norm[:, j]),
            "effective_off_span_norm_fraction": stat3(off_span[nz, j] / raw_norm[nz, j]),
            "raw_to_effective_projected_cosine": stat3(projected_norm[nz, j] / raw_norm[nz, j]),
            "effective_to_checkpoint_projected_cosine": stat3(span_cosine[both, j]),
        }
    return State(basis, unit, pair, diagnostics)


def training_vectors(recipient, donors, train):
    ambient = np.mean([donor.unit[train] @ donor.basis.T for donor in donors], axis=0)
    projected = np.mean([donor.unit[train] @ (donor.basis.T @ recipient.basis) for donor in donors], axis=0)
    return ambient, projected


def signed_projections(target, usable, axes):
    directions, axis_norm, _ = normalize(axes, TOL)
    projection = np.einsum("nsd,bd->bns", target, directions)
    projection[:, ~usable, :] = 0.0
    return projection, axis_norm


def signed_scores(target, usable, axes):
    projection, axis_norm = signed_projections(target, usable, axes)
    return projection[..., 0] - np.abs(projection[..., 1]), axis_norm


def pooled_rank_spectrum(donors, train):
    # The pooled SVD uses individual rows, not a mean of each article across fits.
    ambient = np.concatenate([donor.unit[train, 0] @ donor.basis.T for donor in donors], axis=0)
    _, singular, vh = np.linalg.svd(ambient, full_matrices=False)
    return singular, vh


def rank_basis(recipient, spectrum, rank):
    singular, vh = spectrum
    if recipient.basis.shape[1] < rank or len(singular) < rank or singular[rank - 1] <= TOL * singular[0]:
        return None
    if len(singular) > rank and singular[rank - 1] - singular[rank] <= TOL * singular[0]:
        return None
    basis, width, _ = np.linalg.svd(recipient.basis.T @ vh[:rank].T, full_matrices=False)
    if width[-1] <= TOL * width[0] or width[-1] <= TOL:
        return None
    return basis


def energy_scores(target, usable, bases):
    coefficients = np.einsum("nsd,bdk->bnsk", target, bases)
    energies = np.sum(coefficients ** 2, axis=-1)
    energies[:, ~usable, :] = 0.0
    return energies


def random_frames(recipient, donors, rng, draws):
    # QR with positive diagonal gives a Haar frame in each actual donor span.
    frames = []
    for donor in donors:
        width = donor.basis.shape[1]
        random = rng.standard_normal((draws, width, min(width, max(RANKS))))
        q, r = np.linalg.qr(random)
        signs = np.where(np.diagonal(r, axis1=-2, axis2=-1) >= 0, 1, -1)
        frames.append((recipient.basis.T @ donor.basis) @ (q * signs[:, None, :]))
    rank_one = np.mean([
        frame[..., 0] if frame.shape[-1] else np.zeros((draws, recipient.basis.shape[1]))
        for frame in frames
    ], axis=0)
    common = min(frame.shape[-1] for frame in frames)
    return rank_one, np.mean([frame[..., :common] for frame in frames], axis=0)


def draw_multiplicities(bands, folds, draws):
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    weights = np.zeros((draws, len(bands)), dtype=np.int16)
    for fold in range(FOLDS):
        for band in range(len(BANDS)):
            stratum = np.flatnonzero((bands == band) & (folds == fold))
            if len(stratum):
                indices = rng.integers(0, len(stratum), (draws, len(stratum)), dtype=np.int64)
                np.add.at(weights, (np.arange(draws)[:, None], stratum[indices]), 1)
    return weights.astype(np.float64)


def rank_rollup(pieces):
    if not pieces:
        return {"test_articles": 0, "mean_evidence_energy": None, "mean_editorial_energy": None,
                "evidence_minus_editorial": None, "haar_articles": 0, "valid_haar_draws": 0,
                "haar_mean_difference": None}
    all_values = np.concatenate([piece[0] for piece in pieces], axis=0)
    random_pieces = [piece[1] for piece in pieces if piece[1] is not None]
    random_cells = sum(value.shape[0] * value.shape[1] for value in random_pieces)
    random_sum = sum(float((value[..., 0] - value[..., 1]).sum()) for value in random_pieces)
    return {
        "test_articles": len(all_values), "mean_evidence_energy": float(all_values[:, 0].mean()),
        "mean_editorial_energy": float(all_values[:, 1].mean()),
        "evidence_minus_editorial": float((all_values[:, 0] - all_values[:, 1]).mean()),
        "haar_articles": sum(int(value.shape[1]) for value in random_pieces),
        "valid_haar_draws": sum(int(value.shape[0]) for value in random_pieces),
        "haar_mean_difference": random_sum / random_cells if random_cells else None,
    }


def mean_complete_pairs(estimates, states):
    values = []
    for i in range(len(FITS)):
        for a in range(len(ARMS)):
            pairs = states[i, a, len(AGES) - 1].usable_pair
            if pairs.any():
                values.append(float(estimates[i, a, -1, pairs, 0].mean()))
    return {"cells_with_pairs": len(values), "mean": float(np.mean(values)) if values else None}


def evaluate(states, folds, weights, sign_controls, rng, leave_fit_out):
    n = len(folds)
    estimates = np.zeros((len(FITS), len(ARMS), len(AGES), n, 2), dtype=np.float64)
    terms = np.zeros((*estimates.shape, 2), dtype=np.float64)
    haar = np.zeros_like(estimates[..., 0])
    sign = np.zeros_like(haar)
    retention = np.zeros((len(FITS), len(ARMS), len(AGES), FOLDS), dtype=np.float64)
    missing_axis = np.zeros_like(retention, dtype=bool)
    missing_donor = np.zeros_like(retention, dtype=bool)
    bootstrap = np.zeros(len(weights)) if leave_fit_out else None
    ranks = {}
    for i, f in enumerate(FITS):
        others = [j for j in range(len(FITS)) if j != i] if leave_fit_out else [i]
        for a, arm in enumerate(ARMS):
            for t, age in enumerate(AGES):
                recipient = states[i, a, t]
                donors = [states[j, a, t] for j in others]
                rank_parts = {rank: [] for rank in RANKS}
                for fold in range(FOLDS):
                    train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
                    require(len(train) and len(test), "a locked fold is empty")
                    target, usable = recipient.unit[test], recipient.usable_pair[test]
                    ambient, projected = training_vectors(recipient, donors, train)
                    axes = projected.mean(axis=0)
                    projections, axis_norm = signed_projections(target, usable, axes)
                    terms[i, a, t, test] = projections.transpose(1, 0, 2)
                    estimates[i, a, t, test] = (projections[..., 0] - np.abs(projections[..., 1])).T
                    ambient_norm = np.linalg.norm(ambient[:, 0].mean(axis=0))
                    retention[i, a, t, fold] = axis_norm[0] / ambient_norm if ambient_norm > TOL else 0.0
                    missing_donor[i, a, t, fold] = ambient_norm <= TOL
                    missing_axis[i, a, t, fold] = axis_norm[0] <= TOL

                    sign_axes = sign_controls[:, train] @ projected[:, 0] / len(train)
                    sign[i, a, t, test] = signed_scores(target, usable, sign_axes)[0].mean(axis=0)
                    random_axis, frames = random_frames(recipient, donors, rng, len(sign_controls))
                    haar[i, a, t, test] = signed_scores(target, usable, random_axis)[0].mean(axis=0)

                    if bootstrap is not None and age == AGES[-1]:
                        training = (weights[:, train] @ projected[:, 0]) / len(train)
                        scores, _ = signed_scores(target, usable, training)
                        bootstrap += np.sum(weights[:, test] * scores, axis=1)

                    spectrum = pooled_rank_spectrum(donors, train)
                    for rank in RANKS:
                        basis = rank_basis(recipient, spectrum, rank)
                        if basis is None:
                            continue
                        random_energy = None
                        if frames.shape[-1] >= rank and recipient.basis.shape[1] >= rank:
                            random_bases, s, _ = np.linalg.svd(frames[..., :rank], full_matrices=False)
                            random_valid = s[:, -1] > np.maximum(TOL * s[:, 0], TOL)
                            if random_valid.any():
                                random_energy = energy_scores(target, usable, random_bases[random_valid])
                        rank_parts[rank].append((energy_scores(target, usable, basis[None, ...])[0], random_energy))
                ranks[f"{f}/{arm}/{age}"] = {str(rank): rank_rollup(parts) for rank, parts in rank_parts.items()}
    matrix = estimates.mean(axis=3)
    summary = {
        "cells": {
            f"{f}/{arm}/{age}": {
                "evidence_axis_score": float(matrix[i, a, t, 0]),
                "editorial_axis_score": float(matrix[i, a, t, 1]),
                "evidence_axis_evidence_cosine": float(terms[i, a, t, :, 0, 0].mean()),
                "evidence_axis_absolute_editorial_cosine": float(np.abs(terms[i, a, t, :, 0, 1]).mean()),
                "editorial_axis_evidence_cosine": float(terms[i, a, t, :, 1, 0].mean()),
                "editorial_axis_editorial_cosine": float(terms[i, a, t, :, 1, 1].mean()),
                "complete_pair_evidence_axis_score": (
                    float(estimates[i, a, t, states[i, a, t].usable_pair, 0].mean())
                    if states[i, a, t].usable_pair.any() else None
                ),
                "haar_mean_score": float(haar[i, a, t].mean()),
                "sign_mean_score": float(sign[i, a, t].mean()),
                "axis_retention_in_recipient_up_span": stat3(retention[i, a, t, ~missing_donor[i, a, t]]),
                "undefined_donor_evidence_axes": int(missing_donor[i, a, t].sum()),
                "undefined_recipient_evidence_axes": int(missing_axis[i, a, t].sum()),
            }
            for i, f in enumerate(FITS) for a, arm in enumerate(ARMS) for t, age in enumerate(AGES)
        },
        "ranks": ranks,
        "endpoint_fit_scores": {str(f): float(matrix[i, :, -1, 0].mean()) for i, f in enumerate(FITS)},
        "endpoint_mean": float(matrix[:, :, -1, 0].mean()),
        "endpoint_mean_evidence_cosine": float(terms[:, :, -1, :, 0, 0].mean()),
        "endpoint_mean_absolute_editorial_cosine": float(np.abs(terms[:, :, -1, :, 0, 1]).mean()),
        "endpoint_complete_pair_equal_cell_mean": mean_complete_pairs(estimates, states),
        "endpoint_editorial_axis_score": float(matrix[:, :, -1, 1].mean()),
        "endpoint_haar_mean_score": float(haar[:, :, -1].mean()),
        "endpoint_sign_mean_score": float(sign[:, :, -1].mean()),
        "age_by_silu_interaction": float((matrix[:, 1, -1, 0] - matrix[:, 1, 0, 0]
                                          - matrix[:, 0, -1, 0] + matrix[:, 0, 0, 0]).mean()),
    }
    if bootstrap is not None:
        bootstrap /= n * len(FITS) * len(ARMS)
        summary["endpoint_ci95"] = np.quantile(bootstrap, [.025, .975], method="linear").tolist()
    return summary


def analyze(arrays, dims=Dimensions(), draws=BOOTSTRAP_DRAWS, controls=CONTROL_DRAWS):
    ids, bands, writes, effective, checkpoint = admit(arrays, dims)
    folds = fixed_folds(ids, bands)
    weights = draw_multiplicities(bands, folds, draws)
    rng = np.random.Generator(np.random.PCG64(HAAR_SEED))
    signs = np.random.Generator(np.random.PCG64(SIGN_SEED)).integers(0, 2, (controls, len(ids)), dtype=np.int8)
    sign_controls = (signs * 2 - 1).astype(np.float64)
    states = {(i, a, t): state_geometry(writes[i, a, t], effective[i, a, t], checkpoint[i, a, t])
              for i in range(len(FITS)) for a in range(len(ARMS)) for t in range(len(AGES))}
    held_fit = evaluate(states, folds, weights, sign_controls, rng, leave_fit_out=True)
    same_fit = evaluate(states, folds, weights, sign_controls, rng, leave_fit_out=False)
    decision = {
        "point_at_least_0_05": held_fit["endpoint_mean"] >= TARGET,
        "paired_lower_bound_positive": held_fit["endpoint_ci95"][0] > 0,
        "all_three_fits_positive": all(x > 0 for x in held_fit["endpoint_fit_scores"].values()),
        "above_matched_haar_mean": held_fit["endpoint_mean"] > held_fit["endpoint_haar_mean_score"],
        "above_trained_editorial_axis": held_fit["endpoint_mean"] > held_fit["endpoint_editorial_axis_score"],
    }
    return {
        "study": STUDY, "articles": len(ids), "development_only": True,
        "all_cells_fixed": True, "answer_outcomes_used": False,
        "folds_by_width": {name: np.bincount(folds[bands == i], minlength=FOLDS).tolist()
                           for i, name in enumerate(BANDS)},
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": draws, "generator": "PCG64",
                      "stratified_refit": True},
        "controls": {"haar_seed": HAAR_SEED, "paired_sign_seed": SIGN_SEED, "draws": controls},
        "diagnostics": {f"{FITS[i]}/{ARMS[a]}/{AGES[t]}": state.diagnostics
                        for (i, a, t), state in states.items()},
        "held_fit": held_fit, "same_fit": same_fit, "decision_components": decision,
        "development_direction_gate": all(decision.values()),
    }


def run_cli():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("capsule", "protocol", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("capsule-sha256", "protocol-sha256"):
        parser.add_argument(f"--{key}", required=True)
    args = parser.parse_args()
    for path, stamp in ((args.capsule, args.capsule_sha256), (args.protocol, args.protocol_sha256)):
        require(HEX.fullmatch(stamp) and raw_digest(path) == stamp, "an analytical commitment does not match")
    info = args.capsule.lstat()
    require(stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077 and info.st_uid == os.getuid(),
            "owner capsule custody changed")
    require(not args.out.exists() and not args.out.is_symlink(), "safe output already exists")
    with np.load(args.capsule, allow_pickle=False) as payload:
        require(len(payload.files) == len(CAPSULE_KEYS) and set(payload.files) == CAPSULE_KEYS,
                "unexpected capsule payload members")
        result = analyze({name: payload[name] for name in CAPSULE_KEYS})
    result.update(protocol_sha256=args.protocol_sha256, capsule_sha256=args.capsule_sha256,
                  analysis_sha256=raw_digest(Path(__file__)))
    with NamedTemporaryFile(mode="w", dir=args.out.parent, prefix=".shared-evidence-") as draft:
        draft.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
        draft.flush()
        os.fsync(draft.fileno())
        os.link(draft.name, args.out)


if __name__ == "__main__":
    run_cli()
