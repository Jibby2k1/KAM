"""Project authenticated archived 2Wiki score spans to owner-only headwise AUC profiles."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
from tempfile import mkdtemp
from types import ModuleType
from zipfile import ZipFile

import numpy as np


STUDY = "kam-2wiki-native-same-article-profile-projection-v1"
PROTOCOL_SHA256 = "1bafe747ce5b9e3c989477d66efeac97442f5fb1aed3006ebef982a23dd3ce8c"
SOURCE_SHA256 = "f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d"
EXECUTION_SHA256 = "d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d"
CALIBRATION_SHA256 = "ae45847fd24f12c396390204a1c257378770b1afe4c8f3425d5dd1f064626229"
HANDOFF_SHA256 = "ceee43bb06d01a7c8a4390c780acea67cc1299f4d0ea981c6ba3d7837ecd4210"
ROSTER_CODE_SHA256 = "84975a56c467c9bb2a010b26fd725e16cae41c5f4db3af905eb71869ffa939eb"
CONTRACT_SHA256 = "70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9"
ARCHIVED_REDUCER_SHA256 = "6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f"
SEEDS, ARMS, AGES = (731201, 731211, 731221), ("top4-linear", "top4-silu"), (64, 128, 192, 256)
LAYERS, HEADS = (7, 15, 23, 31), 4
COHORTS, COUNTS = ("linked", "unlinked"), {"linked": 19, "unlinked": 148}
JOBS = (("54126969_0", "54127061", "uf-dsi"), ("54126969_1", "54126969", "uf-dsi"),
        ("54126970_2", "54126970", "joel.harley"))
TOLERANCE = 8e-15
FAMILIES = sum(COUNTS.values())
DIMENSIONS = 2 * len(LAYERS) * HEADS
SAFE, PRIVATE = "profile-projection.safe.json", "profiles.private.npz"
HEX = re.compile(r"[0-9a-f]{64}\Z")
INTEGER = re.compile(rb"(?:0|[1-9][0-9]*)\Z")
ROLES = ("gold", "null")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pinned_input(path, pin, *, private=False, payload=True):
    require(type(pin) is str and HEX.fullmatch(pin), "an independent input SHA-256 is required")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and (not private or info.st_uid == os.geteuid() and not info.st_mode & 0o077),
                "sealed archive input custody changed")
        raw = stream.read() if payload else None
        digest = sha256(raw).hexdigest() if payload else file_digest(stream, "sha256").hexdigest()
    require(digest == pin, "independently pinned input bytes differ")
    return raw


def exact_modules(scored, roster_path):
    specs = [("native_contract", scored / "native_contract.py", CONTRACT_SHA256),
             ("reduce_native_forward", scored / "reduce_native_forward.py", ARCHIVED_REDUCER_SHA256),
             ("roster_projection", roster_path, ROSTER_CODE_SHA256)]
    payloads = [(name, path, pinned_input(path, pin)) for name, path, pin in specs]
    previous = sys.modules.get("native_contract")
    modules = []
    try:
        for name, path, raw in payloads:
            module = ModuleType(name)
            module.__file__ = str(path)
            if name == "native_contract":
                sys.modules[name] = module
            exec(compile(raw, str(path), "exec"), module.__dict__)
            modules.append(module)
    finally:
        if previous is None:
            sys.modules.pop("native_contract", None)
        else:
            sys.modules["native_contract"] = previous
    return tuple(modules)


def array(cursor, member):
    cursor.want(b"[")
    mark = cursor.position
    if cursor.atom() == b"]":
        return []
    cursor.position = mark
    rows = []
    while True:
        rows.append(member())
        tail = cursor.atom()
        if tail == b"]":
            return rows
        require(tail == b",", "invalid archive list delimiter")


def fields(cursor, readers, *, skip=(), allow_other=False):
    values = {}

    def read(name):
        if name in readers:
            values[name] = readers[name]()
        else:
            require(name in skip or allow_other, "an archived field is outside the admitted role schema")
            cursor.skip()

    keys = cursor.object(read)
    require(set(readers) | set(skip) <= keys, "an archived role field is missing")
    return values


def text_field(cursor):
    return cursor.string(cursor.atom())


def integer(cursor):
    word = cursor.atom()
    require(INTEGER.fullmatch(word), "invalid archived nonnegative position or count")
    return int(word)


def wire_metadata(raw, Cursor, spec):
    """Read opaque archive IDs and lexical prompt widths, never token ID values."""
    cursor = Cursor(raw)

    def row():
        return fields(cursor, {"id": lambda: text_field(cursor), "presentations": lambda: array(cursor, cursor.width)})

    metadata = fields(cursor, {
        **{name: lambda: text_field(cursor) for name in ("study", "preflight_sha256", "selection_lock_sha256",
                                                              "precision_protocol_sha256")},
        "option_tokens": lambda: array(cursor, lambda: integer(cursor)), "rows": lambda: array(cursor, row),
    })
    rows = metadata.pop("rows")
    require(not raw[cursor.position:].strip() and len(rows) == FAMILIES and metadata == {
        "study": spec.WIRE, "preflight_sha256": spec.PREFLIGHT_SHA256, "selection_lock_sha256": spec.SELECTION_LOCK_SHA256,
        "precision_protocol_sha256": spec.PRECISION_SHA256, "option_tokens": [32, 33],
    }, "blind wire syntax, exact original role count or lineage differs")
    ids = tuple(row["id"] for row in rows)
    require(all(HEX.fullmatch(value) for value in ids) and list(ids) == sorted(set(ids)), "blind archive ID order changed")
    require(all(len(row["presentations"]) == 2 and all(2 * len(spec.HEADER) < w <= spec.MAX_WIDTH
                for w in row["presentations"]) for row in rows), "blind archive physical width geometry changed")
    return metadata, ids, tuple(width for row in rows for width in row["presentations"])


@dataclass(frozen=True)
class MaskRoster:
    strata: np.ndarray
    ordered_views: np.ndarray
    masks_by_view: tuple


def mask_roster(raw, Cursor, spec, handoff, ids, widths):
    """Read only indispensable anonymous role fields, orientation bits, and two masks."""
    cursor = Cursor(raw)

    def view():
        def selected_masks():
            return fields(cursor, {role: lambda: array(cursor, lambda: integer(cursor)) for role in ROLES}, skip=("foil",))
        return fields(cursor, {"gold_option": lambda: integer(cursor), "mask": selected_masks})

    def row():
        return fields(cursor, {**{name: lambda: text_field(cursor) for name in ("id", "family", "cohort")},
                               "orders": lambda: array(cursor, view)})

    metadata = fields(cursor, {**{name: lambda: text_field(cursor) for name in (
        "study", "preflight_sha256", "selection_lock_sha256", "precision_protocol_sha256", "wire_sha256")},
        "rows": lambda: array(cursor, row)})
    rows = metadata.pop("rows")
    require(not raw[cursor.position:].strip() and len(rows) == len(ids) == FAMILIES and metadata == {
        "study": spec.OWNER, "preflight_sha256": handoff["preflight_sha256"],
        "selection_lock_sha256": handoff["selection_lock_sha256"], "precision_protocol_sha256": spec.PRECISION_SHA256,
        "wire_sha256": handoff["wire_sha256"],
    }, "owner role sheet does not bind the complete exact source roster")
    family_keys, masks, order, strata = set(), [], [], []
    for family, (row, expected_id) in enumerate(zip(rows, ids, strict=True)):
        require(row["id"] == expected_id and HEX.fullmatch(row["family"]) and row["family"] not in family_keys
                and row["cohort"] in COHORTS and len(row["orders"]) == 2, "component identity, linkage or mirror roster differs")
        family_keys.add(row["family"])
        strata.append(COHORTS.index(row["cohort"]))
        correct_slots = [item["gold_option"] for item in row["orders"]]
        require(sorted(correct_slots) == [0, 1], "indispensable owner mirror orientation bits do not complement")
        order.append([2 * family + correct_slots.index(slot) for slot in (0, 1)])
        for offset, item in enumerate(row["orders"]):
            width = widths[2 * family + offset]
            gold, null = (item["mask"][role] for role in ROLES)
            for positions in (gold, null):
                require(len(positions) >= 4 and positions == sorted(set(positions))
                        and all(len(spec.HEADER) <= i < width - len(spec.SUFFIX) for i in positions),
                        "a registered score mask is empty, malformed, truncated, or outside native keys")
            require(set(gold).isdisjoint(null), "registered author and same-article comparison positions overlap")
            masks.append(tuple(np.asarray(positions, dtype=np.intp) for positions in (gold, null)))
    require({name: strata.count(index) for index, name in enumerate(COHORTS)} == COUNTS,
            "sealed pure-unlinked or linked components changed")
    return MaskRoster(np.asarray(strata, dtype=np.uint8), np.asarray(order, dtype=np.intp), tuple(masks))


def twin(first, replica, relative, pin, *, private=False):
    paths = tuple(root / relative for root in (first, replica))
    require(not paths[0].samefile(paths[1]), "independently created handoff files may not be hard links")
    raw = pinned_input(paths[0], pin, private=private)
    require(raw == pinned_input(paths[1], pin, private=private), "independent original handoff replica bytes differ")
    return raw


def admit_handoff(first, replica, spec, Cursor):
    for folder in (first, replica):
        for source in (folder, folder / "worker", folder / "owner"):
            spec.owner_dir(source)
    require(not first.samefile(replica), "two independent original handoff directories required")
    handoff = json.loads(twin(first, replica, "handoff.safe.json", HANDOFF_SHA256))
    require(set(handoff) == {"study", "preflight_sha256", "selection_lock_sha256", "scope", "wire_sha256", "owner_sha256",
                             "model_executed", "worker_contains_role_or_gold_labels"}
            and handoff["study"] == spec.HANDOFF and handoff["model_executed"] is False
            and handoff["worker_contains_role_or_gold_labels"] is False
            and handoff["preflight_sha256"] == spec.PREFLIGHT_SHA256 and handoff["selection_lock_sha256"] == spec.SELECTION_LOCK_SHA256
            and all(handoff["scope"][role] == COUNTS for role in ("pure_components_before_audit", "pure_components_after_audit"))
            and all(HEX.fullmatch(handoff[role]) for role in ("wire_sha256", "owner_sha256")), "exact original source scope changed")
    wire = twin(first, replica, "worker/wire.private.json", handoff["wire_sha256"], private=True)
    meta, ids, widths = wire_metadata(wire, Cursor, spec)
    return handoff, meta, ids, widths


def admit_tape_pins(scored, executed, spec, archived_reducer, authority, handoff, meta, widths):
    expected = {"study": "kam-2wiki-native-owner-execution-v1", "source_manifest_sha256": SOURCE_SHA256,
                "panel_handoff_sha256": HANDOFF_SHA256, "native_protocol_sha256": spec.NATIVE_PROTOCOL_SHA256,
                "result_sha256": CALIBRATION_SHA256, "owner_records_exported": False}
    require(set(executed) == set(expected) | {"fits"} and all(spec.canon(executed[k]) == spec.canon(v) for k, v in expected.items())
            and set(executed["fits"]) == set(map(str, SEEDS)), "original owner scheduler execution authority changed")
    tapes = {}
    pins = ("terminal_sha256", "exact_accounting_row_sha256", "reducer_accounting_row_sha256")
    for index, (seed, (child, raw_job, account)) in enumerate(zip(SEEDS, JOBS, strict=True)):
        record = executed["fits"][str(seed)]
        require(set(record) == {"array_child", "job_id_raw", "account", *pins}
                and (record["array_child"], record["job_id_raw"], record["account"]) == (child, raw_job, account)
                and all(type(record[key]) is str and HEX.fullmatch(record[key]) for key in pins), "original native job lineage changed")
        folder = scored / f"twowiki-native-{seed}"
        spec.owner_dir(folder)
        report = json.loads(pinned_input(folder / "receipt.safe.json", record["terminal_sha256"], private=True))
        require(report.get("array_index") == index and report.get("array_job_id") == child.split("_")[0],
                "the original terminal belongs to another archived GPU child")
        admitted = archived_reducer.verify_report(report, seed, raw_job, handoff, meta, widths, authority,
                                                  spec.NATIVE_PROTOCOL_SHA256, SOURCE_SHA256)
        for (arm, age), pin in admitted.items():
            tapes[seed, arm, age] = folder / f"{arm}-{age}.private.npz", pin
    require(set(tapes) == {(seed, arm, age) for seed in SEEDS for arm in ARMS for age in AGES}
            and len({pin for _, pin in tapes.values()}) == len(tapes), "no partial or duplicated native archive panel allowed")
    return tapes


def score_fields(path, pin, widths):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "archived native score tape lost its owner-only scope")
        require(file_digest(source, "sha256").hexdigest() == pin, "independently pinned native score envelope differs")
        source.seek(0)
        with ZipFile(source) as archive:
            names = archive.namelist()
            require(len(names) == 4 and set(names) == {"offsets.npy", "scores.npy", "top.npy", "logits.npy"},
                    "native score envelope member names differ")
            data = []
            for member in ("offsets.npy", "scores.npy"):
                with archive.open(member) as payload:
                    data.append(np.lib.format.read_array(payload, allow_pickle=False))
                    require(not payload.read(1), "malformed native score member trailing bytes")
    offsets, scores = data
    expected = np.concatenate(([0], np.cumsum(widths, dtype=np.int64)))
    require(offsets.dtype == np.int32 and np.array_equal(offsets, expected)
            and scores.dtype == np.float32 and scores.shape == (expected[-1], len(LAYERS), HEADS)
            and np.isfinite(scores).all(), "native represented score array precision, complete geometry or legal width differs")
    return offsets, scores


def project_one(offsets, scores, roster):
    views = np.empty((len(roster.masks_by_view), len(LAYERS), HEADS), dtype=np.float64)
    for index, ((start, stop), (gold, null)) in enumerate(zip(zip(offsets[:-1], offsets[1:], strict=True),
                                                               roster.masks_by_view, strict=True)):
        values = scores[start:stop]
        positive, negative = values[gold][:, None], values[null][None, :]
        wins = np.count_nonzero(positive > negative, axis=(0, 1))
        ties = np.count_nonzero(positive == negative, axis=(0, 1))
        views[index] = (2 * wins + ties) / (2 * len(gold) * len(null))
    return views[roster.ordered_views].reshape(len(roster.strata), DIMENSIONS)


def calibration_values(raw, Cursor, spec, handoff):
    """Decode 48 published AUC means while lexically skipping other outcome metrics."""
    cursor = Cursor(raw)

    def number():
        value = json.loads(cursor.atom())
        require(type(value) is float and np.isfinite(value) and 0. <= value <= 1., "invalid published rank calibration")
        return value

    def cohort():
        def transitions():
            def ages():
                return fields(cursor, {str(age): lambda: fields(cursor, {"gold_vs_null_auc": number}, allow_other=True)
                                       ["gold_vs_null_auc"] for age in AGES})
            return fields(cursor, {str(seed): lambda: fields(cursor, {arm: ages for arm in ARMS})
                                   for seed in SEEDS}, skip=("paired_fits_mean",))
        return fields(cursor, {"families": lambda: integer(cursor), "trajectories": transitions}, skip=("contrasts",))

    result = fields(cursor, {**{name: lambda: text_field(cursor) for name in (
        "study", "native_protocol_sha256", "source_manifest_sha256", "handoff_sha256", "worker_wire_sha256", "owner_sheet_sha256",
        "fit_authority_sha256")}, "statistics": lambda: fields(cursor, {name: cohort for name in COHORTS})}, allow_other=True)
    stats = result.pop("statistics")
    require(not raw[cursor.position:].strip() and result == {
        "study": spec.RESULT, "native_protocol_sha256": spec.NATIVE_PROTOCOL_SHA256, "source_manifest_sha256": SOURCE_SHA256,
        "handoff_sha256": HANDOFF_SHA256, "worker_wire_sha256": handoff["wire_sha256"], "owner_sheet_sha256": handoff["owner_sha256"],
        "fit_authority_sha256": spec.FIT_AUTHORITY_SHA256,
    } and all(stats[key]["families"] == value for key, value in COUNTS.items()), "public original AUC lineage or strata differ")
    return np.asarray([[[[stats[name]["trajectories"][str(seed)][arm][str(age)] for name in COHORTS] for age in AGES]
                         for arm in ARMS] for seed in SEEDS], dtype=np.float64)


def validate_profiles(profiles, strata):
    require(profiles.dtype == np.float64 and profiles.shape == (len(SEEDS), len(ARMS), len(AGES), FAMILIES, DIMENSIONS)
            and np.isfinite(profiles).all() and ((0 <= profiles) & (profiles <= 1)).all()
            and strata.dtype == np.uint8 and strata.shape == (FAMILIES,)
            and {name: int(np.count_nonzero(strata == j)) for j, name in enumerate(COHORTS)} == COUNTS,
            "incomplete FP64 profiles or fixed linked/unlinked archive membership")


def verify_calibration(profiles, strata, calibration):
    observed = np.stack([profiles[..., strata == j, :].mean(axis=(-2, -1)) for j in range(len(COHORTS))], axis=-1)
    require(calibration.shape == observed.shape, "public rank calibration shape differs")
    error = float(np.max(np.abs(observed - calibration)))
    require(error <= TOLERANCE, "headwise AUC projection failed independently frozen original mean-rank parity")
    return error


def public_metadata(protocol_pin):
    return {"study": STUDY, "protocol_sha256": protocol_pin, "original_source_manifest_sha256": SOURCE_SHA256,
            "original_owner_execution_sha256": EXECUTION_SHA256, "original_aggregate_sha256": CALIBRATION_SHA256,
            "original_handoff_sha256": HANDOFF_SHA256, "archived_lexical_cursor_sha256": ROSTER_CODE_SHA256,
            "families": FAMILIES, "families_by_stratum": COUNTS, "seeds": list(SEEDS), "arms": list(ARMS), "ages": list(AGES),
            "layer_indices": list(LAYERS), "head_count": HEADS, "coordinate_order": "mirror_option_slot_then_layer_then_head",
            "mirror_option_slots": [0, 1], "stratum_codes": {str(i): name for i, name in enumerate(COHORTS)},
            "archived_state_count": len(SEEDS) * len(ARMS) * len(AGES), "calibration_means": len(SEEDS)*len(ARMS)*len(AGES)*len(COHORTS),
            "absolute_auc_parity_tolerance": TOLERANCE, "matched_archive_mean_auc_verified": True,
            "measure": "headwise_author_evidence_vs_unannotated_same_article_auc_half_ties",
            "old_native_member_arrays_deserialized": ["offsets", "scores"], "owner_gold_option_bits_opened": True,
            "prompt_token_values_deserialized": False, "answer_logits_deserialized": False,
            "foil_mask_positions_deserialized": False, "individual_profiles_exported": False, "new_model_executed": False}


def owner_dir(path):
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "scope requires an owner-only ordinary directory")


def save_projection(out, metadata, profiles, strata):
    owner_dir(out.parent)
    validate_profiles(profiles, strata)
    require(not os.path.lexists(out), "owner-only projection target already exists")
    draft = Path(mkdtemp(prefix=".twowiki-score-profiles-", dir=out.parent))
    try:
        fd = os.open(draft / PRIVATE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            np.savez(handle, profiles=profiles, strata=strata)
        with (draft / PRIVATE).open("rb") as handle:
            pin = file_digest(handle, "sha256").hexdigest()
        payload = json.dumps({**metadata, "profiles_private_sha256": pin}, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode() + b"\n"
        fd = os.open(draft / SAFE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
        require(not os.path.lexists(out), "owner-only projection target appeared during assembly")
        os.rename(draft, out)
    finally:
        if draft.exists():
            shutil.rmtree(draft)
    return sha256(payload).hexdigest()


def load_projection(out, manifest_pin, *, protocol_sha256):
    """Reuse only the sealed owner profile cube for a separately frozen aggregate grade."""
    require(protocol_sha256 == PROTOCOL_SHA256, "wrong separately frozen topology protocol")
    owner_dir(out)
    receipt = json.loads(pinned_input(out / SAFE, manifest_pin, private=True))
    expected = public_metadata(protocol_sha256)
    require(all(json.dumps(receipt.get(key), sort_keys=True) == json.dumps(value, sort_keys=True) for key, value in expected.items())
            and type(receipt.get("maximum_absolute_archived_mean_auc_error")) is float
            and 0 <= receipt["maximum_absolute_archived_mean_auc_error"] <= TOLERANCE,
            "projected cube role, parity or protocol receipt differs")
    pin = receipt["profiles_private_sha256"]
    fd = os.open(out / PRIVATE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077
                and HEX.fullmatch(pin) and file_digest(source, "sha256").hexdigest() == pin,
                "derived profile cube custody or pinned bytes differ")
        source.seek(0)
        with np.load(source, allow_pickle=False) as archive:
            require(len(archive.files) == 2 and set(archive.files) == {"profiles", "strata"}, "unexpected derived cube member")
            profiles, strata = archive["profiles"], archive["strata"]
    validate_profiles(profiles, strata)
    return profiles, strata


def run(args):
    require(args.protocol_sha256 == PROTOCOL_SHA256, "wrong separately frozen topology protocol")
    pinned_input(args.protocol, PROTOCOL_SHA256, payload=False)
    owner_dir(args.scored)
    owner_dir(args.out.parent)
    require(not os.path.lexists(args.out), "owner projection output already exists")
    for original in (args.scored, *args.handoff):
        require(not args.out.parent.resolve().is_relative_to(original.resolve()), "projection output must use a separate owner stage")
    pinned_input(args.scored / "SOURCE.sha256", SOURCE_SHA256, payload=False)
    spec, reducer, roster_code = exact_modules(args.scored, args.roster_code)
    spec.check_protocol(args.scored, args.scored / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    authority = spec.fit_authority(args.scored / "fit-authority.json")
    executed = json.loads(pinned_input(args.execution, EXECUTION_SHA256))
    handoff, wire, ids, widths = admit_handoff(*args.handoff, spec, roster_code.Cursor)
    tapes = admit_tape_pins(args.scored, executed, spec, reducer, authority, handoff, wire, widths)
    archive_means = calibration_values(pinned_input(args.calibration, CALIBRATION_SHA256), roster_code.Cursor, spec, handoff)
    raw_roles = twin(*args.handoff, "owner/orientation.private.json", handoff["owner_sha256"], private=True)
    roster = mask_roster(raw_roles, roster_code.Cursor, spec, handoff, ids, widths)
    del raw_roles, ids
    profiles = np.empty((len(SEEDS), len(ARMS), len(AGES), FAMILIES, DIMENSIONS), dtype=np.float64)
    for index in np.ndindex(profiles.shape[:3]):
        s, a, t = index
        path, pin = tapes[SEEDS[s], ARMS[a], AGES[t]]
        offsets, scores = score_fields(path, pin, widths)
        profiles[index] = project_one(offsets, scores, roster)
        del offsets, scores
    error = verify_calibration(profiles, roster.strata, archive_means)
    metadata = {**public_metadata(PROTOCOL_SHA256), "maximum_absolute_archived_mean_auc_error": error,
                "original_fit_authority_sha256": spec.FIT_AUTHORITY_SHA256,
                "original_worker_wire_sha256": handoff["wire_sha256"], "original_owner_role_sheet_sha256": handoff["owner_sha256"],
                "original_fit_terminals_sha256": {seed: fields["terminal_sha256"] for seed, fields in executed["fits"].items()},
                "original_native_tape_sha256": {str(seed): {arm: {str(age): tapes[seed, arm, age][1] for age in AGES}
                                                                 for arm in ARMS} for seed in SEEDS}}
    return save_projection(args.out, metadata, profiles, roster.strata)


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("scored", "execution", "calibration", "roster-code", "protocol", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--handoff", nargs=2, type=Path, required=True, metavar=("FIRST", "REPLICA"))
    parser.add_argument("--protocol-sha256", required=True)
    args = parser.parse_args()
    print(f"{run(args)}  {SAFE}", flush=True)


if __name__ == "__main__":
    main()
