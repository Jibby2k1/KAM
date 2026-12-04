"""Produce and grade a held prediction without opening its future targets at fit time."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat

import numpy as np

from temporal_model import ARMS, FEATURES, SEEDS, TARGETS, fit_ridge, grade_frozen_predictions, paired_rows


PROTOCOL = "47178925125d7128fe29da303469ec3634e1fa4090ab91cdd4228c913206decc"


def pin(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("expected exact SHA-256 pin")
    return value


def digest(data):
    return sha256(data).hexdigest()


def read_owner(path, expected_sha):
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("expected a regular owner-only input")
        data = file.read()
    if digest(data) != pin(expected_sha):
        raise ValueError("input does not match its frozen SHA-256")
    return data


def json_bytes(data):
    return (json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode("ascii")


def new_owner(path, data):
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600), "wb") as file:
        file.write(data)
    return digest(data)


def npz_bytes(**fields):
    buffer = BytesIO()
    np.savez(buffer, **fields)
    return buffer.getvalue()


def joined_block(path, expected_sha, size, columns):
    with np.load(BytesIO(read_owner(path, expected_sha)), allow_pickle=False) as block:
        if len(block.files) != 3 or set(block.files) != {"values", "alignment_sha256", "folds"}:
            raise ValueError("unexpected joined-block members")
        values = paired_rows(block["values"], len(columns))
        alignment = pin(block["alignment_sha256"].item())
        folds = block["folds"]
    if values.shape[2] != size or folds.shape != (size,) or folds.dtype != np.uint8 or np.bincount(folds, minlength=2).tolist() != [size // 2] * 2:
        raise ValueError("unexpected source count or held-fold membership")
    return values, alignment, folds


def merged_alignment(first_sha, first_folds, second_sha, second_folds):
    if first_sha != second_sha or not np.array_equal(first_folds, second_folds):
        raise ValueError("features and targets are not in the same authenticated family order")


def fit(args):
    stage_manifest_sha256 = pin(args.stage_manifest_sha256)
    dev, dev_align, dev_folds = joined_block(*args.development_features, 138, FEATURES)
    targets, target_align, target_folds = joined_block(*args.development_targets, 138, TARGETS)
    held, test_align, test_folds = joined_block(*args.held_features, 148, FEATURES)
    merged_alignment(dev_align, dev_folds, target_align, target_folds)
    if dev_align == test_align:
        raise ValueError("development and test must have distinct original source alignments")
    model = fit_ridge(dev, targets)
    coefficients_sha = new_owner(args.model, npz_bytes(
        mean=model.mean, scale=model.scale,
        base_coefficients=model.base_coefficients, augmented_coefficients=model.augmented_coefficients,
    ))
    base, augmented = model.predict(held)
    prediction_sha = new_owner(args.prediction, npz_bytes(base=base, augmented=augmented))
    receipt_sha = new_owner(args.receipt, json_bytes({
        "protocol_sha256": PROTOCOL,
        "stage_manifest_sha256": stage_manifest_sha256,
        "held_features_sha256": args.held_features[1],
        "held_alignment_sha256": test_align,
        "held_families_by_fold": np.bincount(test_folds, minlength=2).tolist(),
        "development_features_sha256": args.development_features[1],
        "development_targets_sha256": args.development_targets[1],
        "fitted_model_sha256": coefficients_sha,
        "held_prediction_sha256": prediction_sha,
        "held_targets_opened": False,
    }))
    print(f"prediction_lock_sha256={receipt_sha}")


def verify_model(path, expected_sha):
    intercept_count = len(SEEDS) * len(ARMS)
    shapes = {
        "mean": (len(FEATURES),), "scale": (len(FEATURES),),
        "base_coefficients": (intercept_count + len(FEATURES) - 1, len(TARGETS)),
        "augmented_coefficients": (intercept_count + len(FEATURES), len(TARGETS)),
    }
    with np.load(BytesIO(read_owner(path, expected_sha)), allow_pickle=False) as model:
        if len(model.files) != len(shapes) or set(model.files) != set(shapes):
            raise ValueError("unexpected fitted model members")
        for member, shape in shapes.items():
            values = model[member]
            if values.dtype != np.float64 or values.shape != shape or not np.isfinite(values).all():
                raise ValueError("fitted model dimensions or numerical values differ from the lock")
        if np.any(model["scale"] < 0):
            raise ValueError("a fitted scale cannot be negative")


def grade(args):
    stage_manifest_sha256 = pin(args.stage_manifest_sha256)
    if os.path.lexists(args.output):
        raise ValueError("output must be new before any target access")
    lock = json.loads(read_owner(*args.lock))
    if (lock.get("protocol_sha256") != PROTOCOL or lock.get("stage_manifest_sha256") != stage_manifest_sha256
            or lock.get("held_targets_opened") is not False):
        raise ValueError("the fit lock did not preserve the held outcome barrier")
    verify_model(args.model, lock["fitted_model_sha256"])
    if args.held_features[1] != lock["held_features_sha256"]:
        raise ValueError("held features differ from the fit lock")
    with np.load(BytesIO(read_owner(args.prediction, lock["held_prediction_sha256"])), allow_pickle=False) as predictions:
        if len(predictions.files) != 2 or set(predictions.files) != {"base", "augmented"}:
            raise ValueError("unexpected frozen prediction members")
        base, augmented = predictions["base"], predictions["augmented"]
        for value in (base, augmented):
            if value.dtype != np.float64 or value.shape != (len(SEEDS), len(ARMS), 148, len(TARGETS)):
                raise ValueError("frozen predictions lost a fit, arm or target")
            paired_rows(value, len(TARGETS))
    held, held_align, held_folds = joined_block(*args.held_features, 148, FEATURES)
    if held_align != lock["held_alignment_sha256"] or np.bincount(held_folds, minlength=2).tolist() != lock["held_families_by_fold"]:
        raise ValueError("held role disagrees with the fit lock")
    targets, target_align, target_folds = joined_block(*args.held_targets, 148, TARGETS)
    merged_alignment(held_align, held_folds, target_align, target_folds)
    aggregate = grade_frozen_predictions(base, augmented, targets, held, held_folds)
    aggregate.update({
        "protocol_sha256": PROTOCOL,
        "stage_manifest_sha256": stage_manifest_sha256,
        "prediction_lock_sha256": args.lock[1],
        "fitted_model_sha256": pin(lock["fitted_model_sha256"]),
        "held_prediction_sha256": pin(lock["held_prediction_sha256"]),
        "held_target_block_sha256": args.held_targets[1],
    })
    result_sha = new_owner(args.output, json_bytes(aggregate))
    print(f"safe_result_sha256={result_sha}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    fit_parser = commands.add_parser("fit")
    grade_parser = commands.add_parser("grade")
    for phase in (fit_parser, grade_parser):
        phase.add_argument("--held-features", nargs=2, required=True, metavar=("NPZ", "SHA256"))
        phase.add_argument("--prediction", required=True, type=Path)
        phase.add_argument("--model", required=True, type=Path)
        phase.add_argument("--stage-manifest-sha256", required=True)
    fit_parser.add_argument("--development-features", nargs=2, required=True, metavar=("NPZ", "SHA256"))
    fit_parser.add_argument("--development-targets", nargs=2, required=True, metavar=("NPZ", "SHA256"))
    fit_parser.add_argument("--receipt", required=True, type=Path)
    fit_parser.set_defaults(operation=fit)
    grade_parser.add_argument("--held-targets", nargs=2, required=True, metavar=("NPZ", "SHA256"))
    grade_parser.add_argument("--lock", nargs=2, required=True, metavar=("JSON", "SHA256"))
    grade_parser.add_argument("--output", required=True, type=Path)
    grade_parser.set_defaults(operation=grade)
    args = parser.parse_args()
    args.operation(args)


if __name__ == "__main__":
    main()
