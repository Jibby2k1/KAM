"""Gate numeric recipient planes for a donor-only geometry forecast."""

from argparse import ArgumentParser
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np

import archive_authority as archive
import owner_profiles as prior


PROTOCOL_SHA256 = "8202933d7b2d31e6f2e4e9409d1459cdce2147f8fa43ac08185538d796fe1f4c"
LOCK_STUDY = "kam-profile-donor-forecast-prediction-lock-v1"
LOCK_FIELDS = {
    "study", "protocol_sha256", "stage_manifest_sha256", "prediction_job_id",
    "donor_projection_sha256", "recipient_projection_sha256", "recipient_alignment_sha256",
    "predictions_sha256", "recipient_age256_opened", "technical",
}
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
METHODS = ("identity", "full", "chord_quarter", "polar_quarter", "scrambled_matched")
PREDICTIONS_SHAPE = (len(SEEDS), len(ARMS), len(METHODS), 148, 32)
SOURCE_ROLES = (
    "authority/metric_strain.py", "authority/grade_metric_strain.py",
    "authority/hotpot-recurrence.safe.json", "authority/hotpot-strain.safe.json",
    "authority/hotpot-strain.md", "authority/twowiki-strain.safe.json",
)
SOURCE_HELPER_PINS = {
    "owner_profiles.py": "28085b151d6392e0e84c877830d7e8e535b255297abdb5d0a7f5a1e42ac7aa56",
    "archive_authority.py": "5217f7f3078763266a9cb6dba4fcac9ff60750888e0684ae3cd59fe058c5dacb",
    "lead_join.py": "da358a06ff0a931513504265d83a6d90ba8bd1dcc5729fd2eb7a997858cfa51a",
}
HEX = re.compile(r"[a-f0-9]{64}\Z")
JOB = re.compile(r"[1-9][0-9]*\Z")
require = prior.require


@dataclass(frozen=True)
class Stage:
    root: Path
    manifest_sha256: str
    protocol_sha256: str

    @property
    def authority(self):
        return self.root / "authority"


@dataclass(frozen=True)
class ForecastInputs:
    donor: np.ndarray = field(repr=False)
    donor_strata: np.ndarray = field(repr=False)
    donor_folds: np.ndarray = field(repr=False)
    recipient_192: np.ndarray = field(repr=False)
    recipient_folds: np.ndarray = field(repr=False)
    recipient_alignment_sha256: str


@dataclass(frozen=True)
class GradeInputs:
    predictions: np.ndarray = field(repr=False)
    recipient_256: np.ndarray = field(repr=False)
    recipient_folds: np.ndarray = field(repr=False)
    recipient_alignment_sha256: str
    technical: dict


def _owner_dir(path):
    # Reuse directory policy from the sealed 2Wiki source stage.
    info = path.lstat()
    require(path.is_dir() and not path.is_symlink() and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "an owner-only ordinary directory is required")


def _sealed_bytes(path, sha, *, small=False):
    require(type(sha) is str and HEX.fullmatch(sha), "independently pinned SHA-256 required")
    with archive._regular_private(path, sha) as f:
        require(not small or os.fstat(f.fileno()).st_size <= 1 << 16, "sealed authority manifest is oversized")
        return f.read()


def verify_stage(root, manifest_sha256, protocol_sha256):
    """Check exact bytes of the public payload and freeze the execution contract."""
    require(protocol_sha256 == PROTOCOL_SHA256, "the independent forecast protocol pin differs")
    root = Path(root)
    _owner_dir(root)
    _owner_dir(root / "authority")
    items = {}
    manifest = _sealed_bytes(root / "SOURCE.sha256", manifest_sha256, small=True)
    for line in manifest.decode("ascii").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)?)", line)
        require(match is not None, "invalid stage digest line")
        sha, name = match.groups()
        require(name not in items and not any(part in (".", "..") for part in name.split("/"))
                and name != "SOURCE.sha256" and ("/" not in name or name.startswith("authority/")),
                "invalid or duplicate stage member")
        items[name] = sha
    mandatory = {"PROSPECT.md", "profile_authority.py", *SOURCE_HELPER_PINS, *SOURCE_ROLES}
    require(mandatory <= items.keys() and items.get("PROSPECT.md") == protocol_sha256
            and all(items.get(name) == pin for name, pin in SOURCE_HELPER_PINS.items()),
            "source handles and protocol do not match the independently verified stage")
    for name, sha in items.items():
        with archive._regular_private(root / name, sha):
            pass
    require(Path(__file__).resolve() == (root / "profile_authority.py").resolve()
            and Path(archive.__file__).resolve() == (root / "archive_authority.py").resolve()
            and Path(prior.__file__).resolve() == (root / "owner_profiles.py").resolve()
            and Path(archive.join.__file__).resolve() == (root / "lead_join.py").resolve(),
            "authority modules must be imported from the verified stage")
    return Stage(root, manifest_sha256, protocol_sha256)


def _hotpot(stage, projection):
    authority = stage.authority
    prior.signed(authority / "hotpot-strain.md", prior.HOT_PROTOCOL)
    old = json.loads(prior.signed(authority / "hotpot-strain.safe.json", prior.HOT_STRAIN))
    with archive._hot_modules(authority, projection) as (base, old_grade, projector, _):
        old_grade.prior_recurrence(authority / "hotpot-recurrence.safe.json")
        donor, strata = projector.load_projection(projection, prior.HOT_PROJECTION)
        require((projector.SEEDS, projector.ARMS, projector.AGES) == (SEEDS, ARMS, (64, 128, 192, 256)),
                "frozen donor checkpoint identities or published order differ")
        previous = base.analyze(donor, strata, seeds=SEEDS, arms=ARMS, ages=projector.AGES)
        prior._check_old_aggregate(previous, old)
        folds = _fold_labels(len(strata), base.fixed_folds(strata))
    donor = donor[:, :, 2:].copy()
    require(donor.shape == (3, 2, 2, 138, 32), "the exact late Hotpot donor roster is required")
    require(np.array_equal(np.bincount(folds), [69, 69]), "the complete Hotpot 69/69 folds are required")
    return donor, strata, folds


def _twowiki_manifest(stage, projection):
    prior.signed(projection.parent / "SOURCE.sha256", prior.WIKI_STAGE)
    _owner_dir(projection)
    source = prior.signed_source(projection.parent / "project_twowiki_profiles.py")
    with prior.exact_modules((source,)) as modules:
        projector = modules["project_twowiki_profiles"]
        receipt = json.loads(projector.pinned_input(projection / projector.SAFE, prior.WIKI_PROJECTION, private=True))
        expected = projector.public_metadata(projector.PROTOCOL_SHA256)
        error = receipt["maximum_absolute_archived_mean_auc_error"]
        require(all(receipt.get(k) == v for k, v in expected.items())
                and type(error) is float and 0 <= error <= projector.TOLERANCE
                and (projector.SEEDS, projector.ARMS, projector.AGES) == (SEEDS, ARMS, (64, 128, 192, 256)),
                "the frozen 2Wiki projection roles, axes, or precision differ")
    old = json.loads(prior.signed(stage.authority / "twowiki-strain.safe.json", prior.WIKI_STRAIN))
    require(old["projection_receipt_sha256"] == prior.WIKI_PROJECTION and old["fold_pcg64_seed"] == 901291
            and old["families_per_fold"] == [74, 74] and old["families"] == 148,
            "fixed original unlinked 2Wiki split required")
    return receipt


def _archive_layout(arrays):
    members = arrays.namelist()
    require(len(members) == 2 and set(members) == {"profiles.npy", "strata.npy"}, "unexpected projected score cube inventory")


def _selected_plane(arrays, age_index):
    """Read exactly one [seed, arm, family, coordinate] plane across all six cells."""
    result = np.empty((3, 2, 167, 32), dtype=np.float64)
    length = 167 * 32 * np.dtype("<f8").itemsize
    with arrays.open("profiles.npy") as payload:
        version = np.lib.format.read_magic(payload)
        headers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
        require(version in headers, "unregistered projected NPY array header")
        shape, column_major, dtype = headers[version](payload)
        require(shape == (3, 2, 4, 167, 32) and not column_major and dtype == np.dtype("<f8"),
                "projected profile cube has the wrong native row ordering")
        start = payload.tell()
        require(arrays.getinfo("profiles.npy").file_size == start + 24 * length,
                "unexpected profile cube member length")
        for seed, arm in np.ndindex((3, 2)):
            offset = start + ((seed * 2 + arm) * 4 + age_index) * length
            require(payload.seek(offset) == offset, "could not skip to the permitted age plane")
            raw = payload.read(length)
            require(len(raw) == length, "required checkpoint plane is truncated")
            result[seed, arm] = np.frombuffer(raw, dtype="<f8").reshape(167, 32)
    require(np.isfinite(result).all() and np.all((result >= 0) & (result <= 1)), "invalid native score AUC profiles")
    return result


def _read_strata(arrays):
    with arrays.open("strata.npy") as payload:
        strata = np.lib.format.read_array(payload, allow_pickle=False)
        require(not payload.read(1) and strata.dtype == np.uint8 and strata.shape == (167,)
                and np.array_equal(np.bincount(strata), [19, 148]), "the exact 19/148 archived strata are required")
        return strata


def _fold_labels(size, groups):
    require(np.array_equal(np.sort(np.concatenate(groups)), np.arange(size)), "paired folds must partition the family roster")
    result = np.empty(size, dtype=np.uint8)
    for fold, positions in enumerate(groups):
        result[positions] = fold
    return result


def _alignment(strata, private_pin):
    unlinked = np.flatnonzero(strata == 1)
    rng = np.random.Generator(np.random.PCG64(901291))
    fold_members = tuple(np.sort(x) for x in np.split(rng.permutation(len(unlinked)), 2))
    folds = _fold_labels(len(unlinked), fold_members)
    require(np.array_equal(np.bincount(folds), [74, 74]), "2Wiki held fold sizes differ")
    anchor = f"kam-profile-donor-forecast-alignment-v1:{prior.WIKI_PROJECTION}:{private_pin}:".encode("ascii")
    digest = sha256(anchor + strata.tobytes() + unlinked.astype("<i8").tobytes() + folds.tobytes()).hexdigest()
    return unlinked, folds, digest


def _twowiki(projection, receipt, mode, *, expected_alignment=None):
    require(mode in ("forecast", "grade"), "unsupported recipient custody mode")
    with archive._regular_private(projection / "profiles.private.npz", receipt["profiles_private_sha256"]) as stream:
        with ZipFile(stream) as arrays:
            _archive_layout(arrays)
            selected, folds, alignment = _alignment(_read_strata(arrays), receipt["profiles_private_sha256"])
            if mode == "grade":
                require(alignment == expected_alignment, "recipient archive row and fold order differs from prediction lock")
            else:
                require(expected_alignment is None, "forecast receives no later role authority")
            payload = _selected_plane(arrays, 2 if mode == "forecast" else 3)
    return payload[:, :, selected, :], folds, alignment


def prepare_forecast_inputs(stage, hotpot_projection, twowiki_projection):
    donor, donor_strata, donor_folds = _hotpot(stage, hotpot_projection)
    manifest = _twowiki_manifest(stage, twowiki_projection)
    recipient, recipient_folds, alignment = _twowiki(twowiki_projection, manifest, mode="forecast")
    for array in (donor, donor_strata, donor_folds, recipient, recipient_folds):
        array.setflags(write=False)
    return ForecastInputs(donor, donor_strata, donor_folds, recipient, recipient_folds, alignment)


def _prediction_words(predictions, technical):
    require(isinstance(predictions, np.ndarray) and predictions.dtype == np.float64
            and predictions.shape == PREDICTIONS_SHAPE, "prediction cube axes differ")
    require(type(technical) is dict and set(technical) == {
        "methods", "alpha", "scramble_seed", "recipient_late_loaded_at_forecast_issue",
        "fitted_on", "geometry_only", "cells",
    } and technical["methods"] == list(METHODS) and technical["alpha"] == .25
        and technical["scramble_seed"] == 903641 and technical["recipient_late_loaded_at_forecast_issue"] is False
        and technical["fitted_on"] == "HotpotQA donor fits only" and technical["geometry_only"] is True
        and type(technical["cells"]) is list and len(technical["cells"]) == 6,
        "forecast method, donor scope or target barrier differs")
    unresolved = {"unresolved_donor_scale", "unresolved_paired_map", "unresolved_scrambled_map",
                  "unresolved_scrambled_direction"}
    for info, (f, a) in zip(technical["cells"], np.ndindex((3, 2)), strict=True):
        require(info.get("recipient_seed") == SEEDS[f] and info.get("arm") == ARMS[a]
                and info.get("donor_seeds") == [seed for i, seed in enumerate(SEEDS) if i != f],
                "an omitted fit differs from the registered donor selection")
        statuses = info.get("method_status")
        require(type(statuses) is dict and statuses.keys() == set(METHODS), "forecast method status is incomplete")
        for name, values in zip(METHODS, predictions[f, a], strict=True):
            status = statuses[name]
            require((status == "issued" and np.isfinite(values).all())
                    or (status in unresolved and np.isnan(values).all()),
                    "forecast lane is neither complete nor explicitly unresolved")


def _json(value):
    return (json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False) + "\n").encode("ascii")


def _write_once(path, payload):
    _owner_dir(path.parent)
    require(not os.path.lexists(path), "output must be a fresh owner artifact name")
    with NamedTemporaryFile(prefix=".donor-forecast-", dir=path.parent) as draft:
        draft.write(payload)
        draft.flush()
        os.fsync(draft.fileno())
        os.link(draft.name, path)
    return sha256(payload).hexdigest()


def seal_predictions(stage, inputs, predictions, technical, *, job_id, output, lock_output):
    """One-way phase release containing forecasts and a source/job-bound lock."""
    require(type(job_id) is str and JOB.fullmatch(job_id) and type(technical) is dict
            and HEX.fullmatch(inputs.recipient_alignment_sha256), "prediction needs a job ID, exact alignment and technical summary")
    require(output.parent.resolve() == lock_output.parent.resolve() and output.name != lock_output.name
            and output.parent.resolve() != stage.root.resolve()
            and not output.parent.resolve().is_relative_to(stage.authority.resolve())
            and not os.path.lexists(lock_output), "forecast requires a distinct fresh output directory and two separate files")
    _prediction_words(predictions, technical)
    buffer = BytesIO()
    np.savez(buffer, predictions=predictions)
    contents = buffer.getvalue()
    prediction_pin = sha256(contents).hexdigest()
    lock = {
        "study": LOCK_STUDY, "protocol_sha256": stage.protocol_sha256, "stage_manifest_sha256": stage.manifest_sha256,
        "prediction_job_id": job_id, "donor_projection_sha256": prior.HOT_PROJECTION,
        "recipient_projection_sha256": prior.WIKI_PROJECTION, "recipient_alignment_sha256": inputs.recipient_alignment_sha256,
        "predictions_sha256": prediction_pin, "recipient_age256_opened": False, "technical": technical,
    }
    lock_data = _json(lock)
    _write_once(output, contents)
    return prediction_pin, _write_once(lock_output, lock_data)


def _completed_prediction(path, sha, exact_job):
    """Check a pinned sacct -X -n -P row supplied by the independent launcher."""
    row = _sealed_bytes(path, sha, small=True).decode("ascii").splitlines()
    require(len(row) == 1, "exactly one completed prediction accounting row is required")
    fields = row[0].split("|")
    if fields[-1] == "":
        fields.pop()
    require(len(fields) == 6 and fields[:5] == [exact_job, "COMPLETED", "0:0", "uf-dsi", "hpg-default"],
            "prediction job accounting row differs or its exact CPU job failed")
    tres = fields[5].split(",")
    require(tres.count("cpu=1") == 1 and not any(re.match(r"gres/gpu[:=]", value) for value in tres),
            "prediction requires the prescribed CPU-only allocation")


def prepare_grade_inputs(stage, twowiki_projection, *, predictions, predictions_sha256, forecast_lock, forecast_lock_sha256,
                         prediction_job, grade_job, prediction_accounting, prediction_accounting_sha256):
    """Open recipient update 256 only after the separate successful forecast is authenticated."""
    require(type(prediction_job) is str and JOB.fullmatch(prediction_job)
            and type(grade_job) is str and JOB.fullmatch(grade_job) and prediction_job != grade_job,
            "distinct exact prediction and grade job IDs are required")
    _completed_prediction(prediction_accounting, prediction_accounting_sha256, prediction_job)
    lock = json.loads(_sealed_bytes(forecast_lock, forecast_lock_sha256, small=True))
    require(set(lock) == LOCK_FIELDS and lock["study"] == LOCK_STUDY and lock["protocol_sha256"] == stage.protocol_sha256
            and lock["stage_manifest_sha256"] == stage.manifest_sha256 and lock["prediction_job_id"] == prediction_job
            and lock["donor_projection_sha256"] == prior.HOT_PROJECTION and lock["recipient_projection_sha256"] == prior.WIKI_PROJECTION
            and lock["predictions_sha256"] == predictions_sha256 and type(lock["recipient_alignment_sha256"]) is str
            and HEX.fullmatch(lock["recipient_alignment_sha256"]) and lock["recipient_age256_opened"] is False
            and type(lock["technical"]) is dict, "prediction lock provenance or target barrier differs")
    raw = _sealed_bytes(predictions, predictions_sha256)
    with np.load(BytesIO(raw), allow_pickle=False) as data:
        require(data.files == ["predictions"], "unexpected private forecast container members")
        values = data["predictions"]
        _prediction_words(values, lock["technical"])
    manifest = _twowiki_manifest(stage, twowiki_projection)
    late, folds, alignment = _twowiki(twowiki_projection, manifest, mode="grade",
                                      expected_alignment=lock["recipient_alignment_sha256"])
    for array in (values, late, folds):
        array.setflags(write=False)
    return GradeInputs(values, late, folds, alignment, lock["technical"])


if __name__ == "__main__":
    cli = ArgumentParser(description="Authenticate the owner forecast stage before importing its modeling runner.")
    cli.add_argument("--stage", required=True, type=Path)
    cli.add_argument("--stage-manifest-sha256", required=True)
    cli.add_argument("--protocol-sha256", required=True)
    args = cli.parse_args()
    verify_stage(args.stage, args.stage_manifest_sha256, args.protocol_sha256)
