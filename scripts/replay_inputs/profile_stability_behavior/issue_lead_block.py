"""Write one owner-only feature or target block under the frozen temporal-lead protocol."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

import numpy as np

import archive_authority as auth
import h0_geometry
import lead_join as join
import owner_profiles as prior


PROTOCOL = "47178925125d7128fe29da303469ec3634e1fa4090ab91cdd4228c913206decc"
SIZES = {"hotpot": 138, "twowiki": 148}
LOCK_FIELDS = {
    "protocol_sha256", "held_features_sha256", "held_alignment_sha256", "held_families_by_fold",
    "development_features_sha256", "development_targets_sha256", "fitted_model_sha256",
    "held_prediction_sha256", "held_targets_opened", "stage_manifest_sha256",
}


def read_owner(path, expected):
    join.require(join._hex(expected), "an independently known file SHA-256 is required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as src:
        info = os.fstat(src.fileno())
        join.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600,
                     "joined blocks and prediction inputs require an ordinary mode-600 owner file")
        payload = src.read()
    join.require(sha256(payload).hexdigest() == expected, "owner cross-stage payload differs from its sealed SHA-256")
    return payload


def admit_feature(path, pin, archive, fold):
    payload = read_owner(path, pin)
    with np.load(BytesIO(payload), allow_pickle=False) as members:
        join.require(len(members.files) == 3 and set(members.files) == {"values", "alignment_sha256", "folds"},
                     "sealed feature container has unexpected members")
        values, alignment, old_folds = members["values"], members["alignment_sha256"], members["folds"]
    join.require(values.dtype == np.float64 and values.shape == (3, 2, len(archive.pairs), len(join.FEATURES))
                 and np.isfinite(values).all() and alignment.shape == () and alignment.dtype.kind == "U"
                 and alignment.item() == archive.alignment() and old_folds.dtype == np.uint8
                 and np.array_equal(old_folds, fold), "features and targets disagree on owner family alignment or old folds")


def admit_fitted_model(path, pin):
    payload = read_owner(path, pin)
    features, outcomes = len(join.FEATURES), len(join.TARGETS)
    intercepts = len(join.SEEDS) * len(join.ARMS)
    shapes = {
        "mean": (features,),
        "scale": (features,),
        "base_coefficients": (intercepts + features - 1, outcomes),
        "augmented_coefficients": (intercepts + features, outcomes),
    }
    with np.load(BytesIO(payload), allow_pickle=False) as members:
        join.require(len(members.files) == len(shapes) and set(members.files) == shapes.keys(),
                     "frozen fitted model has unexpected owner container fields")
        for name, shape in shapes.items():
            values = members[name]
            join.require(values.dtype == np.float64 and values.shape == shape and np.isfinite(values).all(),
                         "frozen fitted model has a malformed or non-finite coefficient array")
            if name == "scale":
                join.require(np.all(values >= 0), "frozen fitted model must use nonnegative feature scales")


def admit_prediction(lock_path, lock_pin, prediction_path, model_path, stage_pin, feature_pin, archive, folds):
    lock = json.loads(read_owner(lock_path, lock_pin))
    join.require(set(lock) == LOCK_FIELDS and lock["protocol_sha256"] == PROTOCOL
                 and join._hex(stage_pin) and lock["stage_manifest_sha256"] == stage_pin
                 and lock["held_targets_opened"] is False and lock["held_features_sha256"] == feature_pin
                 and lock["held_alignment_sha256"] == archive.alignment()
                 and lock["held_families_by_fold"] == np.bincount(folds, minlength=2).tolist()
                 and all(join._hex(lock[k]) for k in ("development_features_sha256", "development_targets_sha256",
                                                    "fitted_model_sha256", "held_prediction_sha256")),
                 "the frozen prediction lock does not bind the exact sealed features or outcome barrier")
    admit_fitted_model(model_path, lock["fitted_model_sha256"])
    prediction = read_owner(prediction_path, lock["held_prediction_sha256"])
    with np.load(BytesIO(prediction), allow_pickle=False) as members:
        join.require(len(members.files) == 2 and set(members.files) == {"base", "augmented"},
                     "frozen prediction has unexpected owner container fields")
        for name in members.files:
            values = members[name]
            join.require(values.dtype == np.float64 and values.shape == (3, 2, len(archive.pairs), len(join.TARGETS))
                         and np.isfinite(values).all(), "frozen prediction lost a complete fit, arm, or target")


def _owner_release(path):
    info = path.parent.lstat()
    join.require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077
                 and not os.path.lexists(path), "output needs a new filename in an ordinary owner-only directory")


def write_block(path, block, folds):
    _owner_release(path)
    buffer = BytesIO()
    np.savez(buffer, values=block.values, alignment_sha256=np.asarray(block.alignment_sha256, dtype="U64"), folds=folds)
    content = buffer.getvalue()
    with NamedTemporaryFile(prefix=".join-", dir=path.parent) as temporary:
        temporary.write(content)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)
    return sha256(content).hexdigest()


def _load(args):
    want_geometry = args.phase == "features"
    common = args.projection, args.native_tapes
    if args.source == "hotpot":
        necessary = (args.hotpot_inputs, args.hotpot_span_replicas, args.hotpot_null_replicas,
                     args.hotpot_canary, args.hotpot_fit_authority, args.hotpot_null_calibration)
        join.require(all(necessary) and args.twowiki_handoff_replicas is None and args.twowiki_execution is None,
                     "exact Hotpot roster and independent native/mask receipts are required")
        inputs, span, null, canary, fits, calibration = necessary
        data = auth.HotpotPaths(*common, inputs, tuple(span), tuple(null), canary, fits, calibration)
        return auth.load_hotpot(data, args.authority, geometry=want_geometry)
    join.require(args.twowiki_handoff_replicas and args.twowiki_execution
                 and all(getattr(args, f"hotpot_{name}") is None for name in (
                     "inputs", "span_replicas", "null_replicas", "canary", "fit_authority", "null_calibration")),
                 "exact twin 2Wiki source handoffs and native execution receipt are required")
    data = auth.TwowikiPaths(*common, tuple(args.twowiki_handoff_replicas), args.twowiki_execution)
    return auth.load_twowiki(data, args.authority, geometry=want_geometry)


def issue(args):
    join.require(args.protocol_sha256 == PROTOCOL, "wrong independent temporal-lead protocol pin")
    prior.signed(args.protocol, PROTOCOL)
    fit_inputs = args.prediction_lock, args.frozen_prediction, args.fitted_model, args.stage_manifest_sha256
    join.require(args.phase == "targets" or not (args.feature_block or any(fit_inputs)),
                 "feature issuance takes no downstream block, prediction, or fit authority")
    _owner_release(args.out)
    join.require(all(not args.out.parent.resolve().is_relative_to(path.resolve())
                     for path in (args.projection.parent, args.native_tapes)),
                 "join output must use a separate owner run directory")
    archive, geometry = _load(args)
    join.require(len(archive.pairs) == SIZES[args.source], "the exact preregistered source scope is required")
    folds = auth.fold_membership(archive, args.authority)
    if args.phase == "features":
        result = join.build_features(archive, geometry, h0_geometry.floyd_minimax)
    else:
        join.require(args.feature_block is not None, "the corresponding sealed feature block is required before future data")
        feature, feature_pin = args.feature_block
        admit_feature(feature, feature_pin, archive, folds)
        if args.source == "twowiki":
            join.require(all(fit_inputs), "held target issuance requires the pinned prediction, fit model and stage lock")
            admit_prediction(*args.prediction_lock, args.frozen_prediction, args.fitted_model,
                             args.stage_manifest_sha256, feature_pin, archive, folds)
        else:
            join.require(not any(fit_inputs), "Hotpot development targets take only their own sealed feature authority")
        result = join.build_targets(archive)
    return write_block(args.out, result, folds)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, choices=SIZES.keys())
    cli.add_argument("--phase", required=True, choices=("features", "targets"))
    for name in ("projection", "native-tapes", "authority", "protocol", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--protocol-sha256", required=True)
    cli.add_argument("--stage-manifest-sha256")
    for name in ("hotpot-inputs", "hotpot-canary", "hotpot-fit-authority", "hotpot-null-calibration",
                 "twowiki-execution", "frozen-prediction", "fitted-model"):
        cli.add_argument(f"--{name}", type=Path)
    for name in ("hotpot-span-replicas", "hotpot-null-replicas", "twowiki-handoff-replicas"):
        cli.add_argument(f"--{name}", nargs=2, type=Path)
    for name, kind in (("feature-block", "NPZ"), ("prediction-lock", "JSON")):
        cli.add_argument(f"--{name}", nargs=2, metavar=(kind, "SHA256"))
    print(issue(cli.parse_args()), flush=True)


if __name__ == "__main__":
    main()
