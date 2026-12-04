"""Authenticate historical source order and load only the three early profile planes."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import stat
from zipfile import ZipFile

import numpy as np

import lead_join as join
import owner_profiles as prior


@dataclass(frozen=True)
class HotpotPaths:
    projection: Path
    native_tapes: Path
    original_inputs: Path
    span_dirs: tuple[Path, Path]
    null_dirs: tuple[Path, Path]
    native_canary: Path
    fit_authority: Path
    null_calibration: Path


@dataclass(frozen=True)
class TwowikiPaths:
    projection: Path
    native_tapes: Path
    handoff_dirs: tuple[Path, Path]
    execution: Path


def _digest(*pins):
    return sha256(" ".join(pins).encode("ascii")).hexdigest()


def _selected_json(raw, cursor_type, ignore):
    cursor = cursor_type(raw)
    result = {}

    def visit(key):
        if key in ignore:
            cursor.skip()
        else:
            start = cursor.position
            cursor.skip()
            result[key] = json.loads(raw[start:cursor.position])

    keys = cursor.object(visit)
    join.require(ignore <= keys and not raw[cursor.position:].strip(), "old aggregate lexical inventory differs")
    return result


def _regular_private(path, expected):
    # Return the same verified file descriptor to the caller, never reopen after hashing.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    source = os.fdopen(fd, "rb")
    try:
        info = os.fstat(source.fileno())
        join.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077
                     and file_digest(source, "sha256").hexdigest() == expected,
                     "derived profile cube owner mode or digest differs")
        source.seek(0)
        return source
    except BaseException:
        source.close()
        raise


def _read_early(path, expected, families):
    """Decode only ages 64, 128 and 192 from the trusted C-order NPZ member."""
    early = np.empty((3, 2, 3, families, join.DIMENSIONS), dtype=np.float64)
    state_bytes = families * join.DIMENSIONS * np.dtype("<f8").itemsize
    with _regular_private(path, expected) as source, ZipFile(source) as arrays:
        members = arrays.namelist()
        join.require(len(members) == 2 and set(members) == {"profiles.npy", "strata.npy"},
                     "unexpected archived profile array inventory")
        with arrays.open("profiles.npy") as payload:
            version = np.lib.format.read_magic(payload)
            headers = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
            join.require(version in headers, "unregistered NPY profile header version")
            shape, column_major, dtype = headers[version](payload)
            join.require(shape == (3, 2, 4, families, join.DIMENSIONS) and not column_major
                         and dtype == np.dtype("<f8"), "exact C-order little-endian profile layout required")
            offset = payload.tell()
            for seed in range(3):
                for arm in range(2):
                    words = payload.read(3 * state_bytes)
                    join.require(len(words) == 3 * state_bytes, "early archived profile payload is incomplete")
                    early[seed, arm] = np.frombuffer(words, dtype="<f8").reshape(3, families, join.DIMENSIONS)
                    expected_end = offset + ((seed * 2 + arm) * 4 + 4) * state_bytes
                    join.require(payload.seek(state_bytes, 1) == expected_end,
                                 "the sealed fourth profile age could not be skipped")
            join.require(not payload.read(1), "archived profile NPY trailing payload")
        with arrays.open("strata.npy") as payload:
            strata = np.lib.format.read_array(payload, allow_pickle=False)
            join.require(not payload.read(1), "archived stratum NPY trailing payload")
    join.require(strata.dtype == np.uint8 and strata.shape == (families,), "archived stratum axis differs")
    return early, strata


def _old_folds(archive, prior_doc, base):
    if archive.name == "hotpot":
        return base.fixed_folds(archive.strata)
    seed, n = 901291, 148
    join.require(prior_doc["fold_pcg64_seed"] == seed and len(archive.strata) == n
                 and np.all(archive.strata == 1), "the registered unlinked 2Wiki split differs")
    rng = np.random.Generator(np.random.PCG64(seed))
    return tuple(np.sort(fold) for fold in np.split(rng.permutation(n), 2))


def _early_geometry(archive, path, individual_count, index, prior_doc, base, manifest):
    early, strata = _read_early(path / "profiles.private.npz", manifest["profiles_private_sha256"], individual_count)
    join.require(np.array_equal(strata[index], archive.strata), "naive profile and source row order disagree")
    profiles = early[:, :, :, index, :]
    folds = _old_folds(archive, prior_doc, base)
    scales = np.empty((3, 2, 2, 2), dtype=np.float64)
    errors = scales.copy()
    for s, seed in enumerate(join.SEEDS):
        for a, arm in enumerate(join.ARMS):
            history = prior_doc["by_fit"][str(seed)]["arms"][arm]
            for t, name in enumerate(("64-128", "128-192")):
                old = history[name]
                observed = base.transition(profiles[s, a, t], profiles[s, a, t + 1], folds)
                prior._parity(observed, old, "public early strain receipt")
                for f, row in enumerate(old["folds"]):
                    join.require(row["held_fold"] == f and row["scale_fit_fold"] == 1 - f,
                                 "original held and fit fold identities differ")
                    scales[s, a, t, f] = row["scale_fitted_on_opposite_fold"]
                    errors[s, a, t, f] = row["held_max_pair_residual_absolute"]
    return join.EarlyGeometry(profiles, folds, scales, errors, archive.projection_sha256)


@contextmanager
def _hot_modules(authority, projection):
    sources = tuple(prior.signed_source(authority / f"{name}.py")
                    for name in ("metric_strain", "grade_metric_strain"))
    with prior.exact_modules(sources) as modules:
        grader = modules["grade_metric_strain"]
        loader = grader.projector(projection.parent)
        # The public lexical cursor dependency is in the same frozen projector SOURCE manifest.
        roster_path = projection.parent / "roster_projection.py"
        roster_data = prior.signed(roster_path, "84975a56c467c9bb2a010b26fd725e16cae41c5f4db3af905eb71869ffa939eb")
        with prior.exact_modules(((roster_path, roster_data),)) as roster:
            yield modules["metric_strain"], grader, loader, roster["roster_projection"].Cursor


def load_hotpot(paths: HotpotPaths, authority: Path, *, geometry: bool):
    """Use the frozen Hotpot corpus, pairs, span twins and prior native worker manifests."""
    with _hot_modules(authority, paths.projection) as (base, grader, loader, Cursor):
        grader.prior_recurrence(authority / "hotpot-recurrence.safe.json")
        loader.original.owner_directory(paths.projection)
        manifest = json.loads(loader.original.signed(paths.projection / loader.SAFE, prior.HOT_PROJECTION, private=True))
        loader.require(loader.fields(manifest, loader.projection_receipt(
            {}, manifest["profiles_private_sha256"], loader.EXPECTED)), "the frozen Hotpot projection lineage differs")
        loader.original.owner_directory(paths.native_tapes)
        loader.original.signed(paths.native_tapes / "SOURCE.sha256", loader.DEVELOPMENT_MANIFEST)
        raw = loader.original.signed(paths.null_calibration, loader.NULL_CALIBRATION)
        seals = loader.claim_calibration(_selected_json(raw, Cursor, {"statistics", "variance_and_planning"}))
        canary = json.loads(loader.original.signed(paths.native_canary, loader.original.CANARY_SHA256))
        loader.require(loader.fields(canary, {"job": loader.original.CANARY_JOB, "inputs_sha256": loader.original.FROZEN.inputs,
                                              "raw_option_words_exact_off_on": True,
                                              "native_precision": loader.native.REFERENCE_PRECISION}),
                       "the independently pinned Hotpot native canary differs")
        pairs, strata, widths = loader.roster(loader.original.signed(paths.original_inputs, loader.original.FROZEN.inputs))
        span, span_rows = loader.read_mask_replicas(*paths.span_dirs, "development-spans", loader.SPAN_SAFE, loader.SPAN_MASK)
        null, null_rows = loader.read_mask_replicas(*paths.null_dirs, "development-null", loader.NULL_SAFE, loader.NULL_MASK)
        masks, selected = loader.verify_mask_lineage(span, null, widths, pairs, strata, span_rows, null_rows)
        loader.require(canary["canary_width_extremes"] == [min(widths), max(widths)]
                       and manifest["archived_fit_receipts"] == seals
                       and manifest["span_mask_sha256"] == loader.SPAN_MASK
                       and manifest["null_span_mask_sha256"] == loader.NULL_MASK,
                       "the Hotpot profile and matched source authority diverge")
        authority_fits = loader.native.fit_authority(paths.fit_authority)
        jobs = [seals[str(seed)]["job"] for seed in join.SEEDS]
        loader.require(len(set(jobs)) == len(join.SEEDS) and loader.original.CANARY_JOB not in jobs,
                       "Hotpot matched tape jobs differ")
        tapes = {}
        for seed in join.SEEDS:
            seal = seals[str(seed)]
            states = loader.read_report(paths.native_tapes, seal["sha256"], seal["job"], seed, authority_fits,
                                        widths, canary["native_precision"])
            for (arm, age), pair in states.items():
                loader.require(manifest["native_tape_sha256"][str(seed)][arm][str(age)] == pair[1],
                               "sealed Hotpot profile does not name these exact native tapes")
                tapes[seed, arm, age] = pair
        archive = join.SourceArchive("hotpot", tuple(map(int, widths)), pairs[selected], strata[selected],
                                     tuple(masks), tapes, prior.HOT_PROJECTION,
                                     _digest(loader.original.FROZEN.inputs, loader.SPAN_MASK, loader.NULL_MASK))
        if not geometry:
            return archive, None
        doc = json.loads(prior.signed(authority / "hotpot-strain.safe.json", prior.HOT_STRAIN))
        join.require(doc["owner_projection_safe_sha256"] == prior.HOT_PROJECTION
                     and doc["fold_pcg64_seed"] == 901277, "Hotpot original strain authority differs")
        return archive, _early_geometry(archive, paths.projection, len(archive.pairs), slice(None), doc, base, manifest)


def load_twowiki(paths: TwowikiPaths, authority: Path, *, geometry: bool):
    """Use the frozen 2Wiki handoff twins and preserve original gold-option order."""
    prior.signed(paths.projection.parent / "SOURCE.sha256", prior.WIKI_STAGE)
    sources = (prior.signed_source(authority / "metric_strain.py"),
               prior.signed_source(paths.projection.parent / "project_twowiki_profiles.py"))
    with prior.exact_modules(sources) as modules:
        loader = modules["project_twowiki_profiles"]
        loader.owner_dir(paths.projection)
        manifest = json.loads(loader.pinned_input(paths.projection / loader.SAFE, prior.WIKI_PROJECTION, private=True))
        expected = loader.public_metadata(loader.PROTOCOL_SHA256)
        loader.require(all(manifest[k] == v for k, v in expected.items())
                       and type(manifest["maximum_absolute_archived_mean_auc_error"]) is float
                       and 0 <= manifest["maximum_absolute_archived_mean_auc_error"] <= loader.TOLERANCE,
                       "the frozen 2Wiki projection lineage differs")
        loader.owner_dir(paths.native_tapes)
        loader.pinned_input(paths.native_tapes / "SOURCE.sha256", loader.SOURCE_SHA256, payload=False)
        contract, reducer, lexical = loader.exact_modules(paths.native_tapes, paths.projection.parent / "roster_projection.py")
        contract.check_protocol(paths.native_tapes, paths.native_tapes / "TWOWIKI_NATIVE_PROTOCOL.md",
                                contract.NATIVE_PROTOCOL_SHA256)
        fits = contract.fit_authority(paths.native_tapes / "fit-authority.json")
        execution = json.loads(loader.pinned_input(paths.execution, loader.EXECUTION_SHA256))
        handoff, wire, opaque_ids, widths = loader.admit_handoff(*paths.handoff_dirs, contract, lexical.Cursor)
        tapes = loader.admit_tape_pins(paths.native_tapes, execution, contract, reducer, fits, handoff, wire, widths)
        hidden_roles = loader.twin(*paths.handoff_dirs, "owner/orientation.private.json", handoff["owner_sha256"], private=True)
        roles = loader.mask_roster(hidden_roles, lexical.Cursor, contract, handoff, opaque_ids, widths)
        del opaque_ids, hidden_roles
        loader.require(handoff["wire_sha256"] == manifest["original_worker_wire_sha256"]
                       and handoff["owner_sha256"] == manifest["original_owner_role_sheet_sha256"]
                       and all(manifest["original_native_tape_sha256"][str(seed)][arm][str(age)] == item[1]
                               for (seed, arm, age), item in tapes.items()),
                       "the exact 2Wiki source and projection attest different original native tapes")
        unlinked = np.flatnonzero(roles.strata == 1)
        archive = join.SourceArchive("twowiki", tuple(map(int, widths)), roles.ordered_views[unlinked],
                                     roles.strata[unlinked], roles.masks_by_view, tapes, prior.WIKI_PROJECTION,
                                     _digest(handoff["wire_sha256"], handoff["owner_sha256"]))
        if not geometry:
            return archive, None
        doc = json.loads(prior.signed(authority / "twowiki-strain.safe.json", prior.WIKI_STRAIN))
        join.require(doc["projection_receipt_sha256"] == prior.WIKI_PROJECTION, "2Wiki original strain authority differs")
        return archive, _early_geometry(archive, paths.projection, loader.FAMILIES, unlinked, doc,
                                         modules["metric_strain"], manifest)


def fold_membership(archive, authority):
    """Old source folds, using only the archive role axis and published strain metadata."""
    key = archive.name
    join.require(key in ("hotpot", "twowiki"), "unsupported production source scope")
    pin = prior.HOT_STRAIN if key == "hotpot" else prior.WIKI_STRAIN
    doc = json.loads(prior.signed(authority / f"{key}-strain.safe.json", pin))
    with prior.exact_modules((prior.signed_source(authority / "metric_strain.py"),)) as module:
        folds = _old_folds(archive, doc, module["metric_strain"])
    assignment = np.empty(len(archive.pairs), dtype=np.uint8)
    join.require(np.array_equal(np.sort(np.concatenate(folds)), np.arange(len(assignment))),
                 "old fold assignment must cover the exact source families")
    for i, members in enumerate(folds):
        assignment[members] = i
    return assignment
