"""Measure only the necessary exact-score tie ceiling on frozen 2Wiki top-four reads."""
from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile
from types import ModuleType
from zipfile import ZipFile

import numpy as np


STUDY = "kam-2wiki-native-exact-selected-score-tie-ceiling-v1"
EXECUTION_STUDY = "kam-2wiki-native-owner-execution-v1"
EXECUTION_SHA256 = "d80ee33e6a0a42edec43393f809130f274a442b4f28b044b91016e332a62228d"
SOURCE_SHA256 = "f2a78bfa05c1d985b378c100a0a915ee033eb40dde42f71b8988c4d40397b16d"
HANDOFF_SHA256 = "ceee43bb06d01a7c8a4390c780acea67cc1299f4d0ea981c6ba3d7837ecd4210"
EARLIER_GRADE_SHA256 = "ae45847fd24f12c396390204a1c257378770b1afe4c8f3425d5dd1f064626229"
MODULES = {
    "native_contract": "70b68f0eaa5ea20df3fb9c67154b4a080a1963a9f3c70ad855d8298d937507e9",
    "reduce_native_forward": "6739571cb99b19133ea72e4ef51e08bd50677669e46e30e3187dfee730e7968f",
}
JOBS = {
    731201: ("54126969_0", "54127061", "uf-dsi"),
    731211: ("54126969_1", "54126969", "uf-dsi"),
    731221: ("54126970_2", "54126970", "joel.harley"),
}
ARM, AGE = "top4-silu", 256
LAYERS, HEADS, K = (7, 15, 23, 31), 4, 4
FAMILIES, MIRRORS = 167, 2
MIN_WIDTH, MAX_WIDTH = 11, 4096
MEASURED_MEMBERS = ("offsets", "scores", "top")
HEX = re.compile(r"[0-9a-f]{64}\Z")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _stage_helpers(scored):
    # Execute only the exact original Python source bytes, avoiding import
    # caches. The old reducer imports native_contract by its original name.
    payloads = {}
    for name, pin in MODULES.items():
        path = scored / f"{name}.py"
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as handle:
            require(stat.S_ISREG(os.fstat(handle.fileno()).st_mode), "native custody helper is not a regular file")
            data = handle.read()
        require(sha256(data).hexdigest() == pin, "native custody helper changed")
        payloads[name] = path, data
    previous = sys.modules.get("native_contract")
    modules = {}
    try:
        for name, (path, data) in payloads.items():
            module = ModuleType(name)
            module.__file__ = str(path)
            if name == "native_contract":
                sys.modules[name] = module
            exec(compile(data, str(path), "exec"), module.__dict__)
            modules[name] = module
    finally:
        if previous is None:
            sys.modules.pop("native_contract", None)
        else:
            sys.modules["native_contract"] = previous
    return tuple(modules.values())


def _execution_fit(execution, spec):
    require(set(execution) == {"study", "source_manifest_sha256", "panel_handoff_sha256",
                               "native_protocol_sha256", "fits", "result_sha256", "owner_records_exported"}
            and execution["study"] == EXECUTION_STUDY
            and execution["source_manifest_sha256"] == SOURCE_SHA256
            and execution["panel_handoff_sha256"] == HANDOFF_SHA256
            and execution["native_protocol_sha256"] == spec.NATIVE_PROTOCOL_SHA256
            and execution["result_sha256"] == EARLIER_GRADE_SHA256
            and execution["owner_records_exported"] is False
            and set(execution["fits"]) == set(map(str, JOBS)), "prior scheduler attestation lineage changed")
    for seed, (array_child, raw_job, account) in JOBS.items():
        fields = execution["fits"][str(seed)]
        pins = ("terminal_sha256", "exact_accounting_row_sha256", "reducer_accounting_row_sha256")
        require(set(fields) == {"array_child", "job_id_raw", "account", *pins}
                and (fields["array_child"], fields["job_id_raw"], fields["account"]) == (array_child, raw_job, account)
                and all(type(fields[key]) is str and HEX.fullmatch(fields[key]) for key in pins),
                "the exact archived one-GPU job attestation differs")
    return execution["fits"]


def _handoff(spec, roots):
    first, replica = roots
    for root in roots:
        spec.owner_dir(root)
    require(not first.samefile(replica), "source handoff replicas must be physically separate")
    paths = [root / "handoff.safe.json" for root in roots]
    require(not paths[0].samefile(paths[1]), "safe handoff manifests may not be hard linked")
    left, right = (spec.signed(path, HANDOFF_SHA256) for path in paths)
    require(left == right, "safe handoff manifests differ")
    handoff = json.loads(left)
    require(set(handoff) == {"study", "preflight_sha256", "selection_lock_sha256", "scope", "wire_sha256",
                             "owner_sha256", "model_executed", "worker_contains_role_or_gold_labels"}
            and handoff["study"] == spec.HANDOFF and handoff["model_executed"] is False
            and handoff["worker_contains_role_or_gold_labels"] is False
            and handoff["preflight_sha256"] == spec.PREFLIGHT_SHA256
            and handoff["selection_lock_sha256"] == spec.SELECTION_LOCK_SHA256
            and handoff["scope"]["pure_components_before_audit"] == spec.FROZEN_COUNTS
            and handoff["scope"]["pure_components_after_audit"] == spec.FROZEN_COUNTS
            and sum(spec.FROZEN_COUNTS.values()) == FAMILIES
            and HEX.fullmatch(handoff["wire_sha256"]), "safe handoff lineage or fixed panel size changed")
    return handoff


def _terminal_reports(scored, spec, execution_fits):
    terminals = {}
    for index, (seed, (array_child, raw_job, _)) in enumerate(JOBS.items()):
        folder = scored / f"twowiki-native-{seed}"
        spec.owner_dir(folder)
        pin = execution_fits[str(seed)]["terminal_sha256"]
        report = spec.read_json(folder / "receipt.safe.json", pin, private=True)
        require(report.get("seed") == seed and report.get("job_id") == raw_job
                and report.get("array_job_id") == array_child.split("_")[0] and report.get("array_index") == index
                and report.get("source_manifest_sha256") == SOURCE_SHA256
                and report.get("native_protocol_sha256") == spec.NATIVE_PROTOCOL_SHA256
                and report.get("owner_orientation_opened") is False
                and report.get("private_case_scores_exported") is False,
                "an independently attested terminal receipt has different identity or blinding")
        pins = report["states"][ARM][str(AGE)]
        require(set(pins) == {"adapter_sha256", "tape_sha256"}
                and all(type(v) is str and HEX.fullmatch(v) for v in pins.values()), "structural tape commitment differs")
        terminals[seed] = (folder, report, pins)
    require(len({terminal[2]["tape_sha256"] for terminal in terminals.values()}) == len(JOBS),
            "fit-specific structural tape pins are not distinct")
    return terminals


def open_score_members(path, pin):
    """Authenticate the whole envelope, then parse only three explicitly named NPY files."""
    require(type(pin) is str and HEX.fullmatch(pin), "a sealed score tape requires its independent SHA-256")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
                "the native score tape is not an owner-only ordinary file")
        require(file_digest(source, "sha256").hexdigest() == pin, "sealed score tape SHA-256 differs")
        source.seek(0)
        with ZipFile(source) as archive:
            names = archive.namelist()
            expected = {f"{name}.npy" for name in (*MEASURED_MEMBERS, "logits")}
            require(len(names) == len(expected) and set(names) == expected, "sealed score tape member names differ")
            scores = {}
            for name in MEASURED_MEMBERS:
                with archive.open(f"{name}.npy", "r") as handle:
                    scores[name] = np.lib.format.read_array(handle, allow_pickle=False)
                    require(not handle.read(1), "a measured score member has trailing data")
    return scores


def physical_widths(arrays, presentations):
    require(set(arrays) == set(MEASURED_MEMBERS), "structural analysis received an undeclared array")
    offsets = arrays["offsets"]
    require(offsets.shape == (presentations + 1,) and offsets.dtype == np.int32 and offsets[0] == 0,
            "physical offsets changed")
    widths = np.diff(offsets.astype(np.int64))
    require(np.all(widths >= MIN_WIDTH) and np.all(widths <= MAX_WIDTH), "physical prompt widths out of bounds")
    return tuple(map(int, widths))


@dataclass(frozen=True)
class Ties:
    """Private [presentation, layer, head] counts and booleans."""

    redundant: np.ndarray
    cut_tie: np.ndarray
    duplicate_selected_classes: np.ndarray
    redundant_slots_on_cut: np.ndarray
    duplicate_selected_classes_wholly_inside: np.ndarray


def measure_ties(arrays, widths):
    """Use real selected indices and exact score equality, honoring signed zero."""
    offsets, scores, selected = (arrays[name] for name in MEASURED_MEMBERS)
    shape = (len(widths), len(LAYERS), HEADS)
    require(physical_widths(arrays, len(widths)) == widths and scores.shape == (offsets[-1], *shape[1:])
            and scores.dtype == np.float32 and np.isfinite(scores).all()
            and selected.shape == (*shape, K) and selected.dtype == np.int16,
            "structural tape widths, native precision or physical shortlist shape differ")
    redundant = np.empty(shape, dtype=np.uint8)
    cut_tie = np.empty(shape, dtype=bool)
    duplicate_classes = np.empty(shape, dtype=np.uint8)
    redundant_cut = np.empty(shape, dtype=np.uint8)
    inside_classes = np.empty(shape, dtype=np.uint8)
    for view, width in enumerate(widths):
        values = scores[offsets[view]:offsets[view + 1]].transpose(1, 2, 0)
        indices = selected[view]
        require(np.all(indices >= 0) and np.all(indices < width)
                and np.all(np.diff(np.sort(indices, axis=-1), axis=-1) > 0), "native top-four selected illegal or repeated keys")
        top = np.sort(np.take_along_axis(values, indices, axis=-1), axis=-1)
        candidates = np.partition(values, width - K - 1, axis=-1)[..., -K - 1:]
        physical_best = np.sort(candidates, axis=-1)
        require(np.array_equal(top, physical_best[..., 1:]), "native top-four membership fails exact FP32 score maximality")
        eq_neighbors = top[..., 1:] == top[..., :-1]
        run_starts = eq_neighbors.copy()
        run_starts[..., 1:] &= ~eq_neighbors[..., :-1]
        redundant[view] = eq_neighbors.sum(axis=-1)
        cut_tie[view] = top[..., 0] == physical_best[..., 0]
        duplicate_classes[view] = run_starts.sum(axis=-1)
        redundant_cut[view] = np.where(cut_tie[view], (top == top[..., :1]).sum(axis=-1) - 1, 0)
        inside_classes[view] = duplicate_classes[view] - (redundant_cut[view] > 0)
    return Ties(redundant, cut_tie, duplicate_classes, redundant_cut, inside_classes)


def _counts(redundant, cut_tie, duplicate_classes, redundant_cut, inside_classes):
    """First axis is family; preserve all occurrences on the remaining axes."""
    rows = redundant > 0
    source_axes = tuple(range(1, rows.ndim))
    families_tied = np.any(rows, axis=source_axes)
    families_cut_tie = np.any(cut_tie, axis=source_axes)
    wholly_inside = inside_classes > 0
    return {
        "families": int(len(rows)),
        "head_rows": int(rows.size),
        "selected_slots": int(K * rows.size),
        "families_with_any_selected_score_tie": int(families_tied.sum()),
        "families_with_any_cutoff_tie": int(families_cut_tie.sum()),
        "families_with_both_any_tie_types": int(np.count_nonzero(families_tied & families_cut_tie)),
        "head_rows_with_selected_score_tie": int(rows.sum()),
        "head_rows_with_cutoff_tie": int(cut_tie.sum()),
        "head_rows_with_both_tie_types": int(np.count_nonzero(rows & cut_tie)),
        "head_rows_with_wholly_selected_tie_class": int(wholly_inside.sum()),
        "head_rows_with_both_wholly_selected_tie_class_and_cutoff_tie": int(np.count_nonzero(wholly_inside & cut_tie)),
        "head_rows_by_redundant_selected_slot_ceiling": {
            str(count): int(np.count_nonzero(redundant == count)) for count in range(K)
        },
        "tied_score_classes_with_multiple_selected_members": int(duplicate_classes.sum()),
        "tied_score_classes_wholly_selected": int(inside_classes.sum()),
        "tied_score_classes_straddling_cutoff": int(cut_tie.sum()),
        "redundant_selected_slot_ceiling": int(redundant.sum()),
        "redundant_selected_slot_ceiling_wholly_selected_classes": int(redundant.sum() - redundant_cut.sum()),
        "redundant_selected_slot_ceiling_straddling_classes": int(redundant_cut.sum()),
    }


def count_nested(ties):
    """Aggregate same-family pairs within single fits and jointly over fits."""
    names = tuple(Ties.__dataclass_fields__)
    merged = []
    for name in names:
        fields = [getattr(ties[seed], name) for seed in JOBS]
        packed = np.stack(fields, axis=1)
        merged.append(packed.reshape(-1, MIRRORS, len(JOBS), len(LAYERS), HEADS))
    aggregate = _counts(*merged)
    return {
        "pooled": aggregate,
        "by_site": {str(layer): _counts(*(array[..., index, :] for array in merged))
                    for index, layer in enumerate(LAYERS)},
        "by_fit": {
            str(seed): {
                "all_sites": _counts(*(array[:, :, index] for array in merged)),
                "by_site": {str(layer): _counts(*(array[:, :, index, site, :] for array in merged))
                            for site, layer in enumerate(LAYERS)},
            }
            for index, seed in enumerate(JOBS)
        },
        "status": "zero-exact-selected-score-redundancy-ceiling" if aggregate["redundant_selected_slot_ceiling"] == 0
        else "positive-ceiling-with-payload-and-origin-unverified",
    }


def reduce(scored, handoffs, execution, protocol, protocol_pin):
    spec, archived_reducer = _stage_helpers(scored)
    spec.owner_dir(scored)
    spec.signed(protocol, protocol_pin, bytes_out=False)
    spec.signed(scored / "SOURCE.sha256", SOURCE_SHA256, bytes_out=False)
    spec.check_protocol(scored, scored / "TWOWIKI_NATIVE_PROTOCOL.md", spec.NATIVE_PROTOCOL_SHA256)
    authority = spec.fit_authority(scored / "fit-authority.json")
    recorded = _execution_fit(spec.read_json(execution, EXECUTION_SHA256), spec)
    handoff = _handoff(spec, handoffs)
    terminals = _terminal_reports(scored, spec, recorded)
    # The safe handoff binds the wire SHA and source sizes. We never open the
    # blind token wire, orientation key, raw result or answer margin objects.
    wire_metadata = {field: handoff[field] for field in ("preflight_sha256", "selection_lock_sha256")}
    measured, widths = {}, None
    for seed, (folder, report, expected_pins) in terminals.items():
        arrays = open_score_members(folder / f"{ARM}-{AGE}.private.npz", expected_pins["tape_sha256"])
        fit_widths = physical_widths(arrays, FAMILIES * MIRRORS)
        if widths is None:
            widths = fit_widths
            # Validate all three complete eight-state receipts and their adapter
            # pins before computing the first tie. The first signed offset array
            # reconstructs the common original geometry without reading tokens.
            for other, (_, other_report, other_pins) in terminals.items():
                verified = archived_reducer.verify_report(
                    other_report, other, JOBS[other][1], handoff, wire_metadata, widths, authority,
                    spec.NATIVE_PROTOCOL_SHA256, SOURCE_SHA256,
                )
                require(verified[ARM, AGE] == other_pins["tape_sha256"], "fixed structural tape admission changed")
        require(fit_widths == widths, "fit-specific physical offset alignment changed")
        measured[seed] = measure_ties(arrays, widths)
    return {"study": STUDY, "protocol_sha256": protocol_pin, "prior_execution_sha256": EXECUTION_SHA256,
            "native_source_sha256": SOURCE_SHA256, "native_protocol_sha256": spec.NATIVE_PROTOCOL_SHA256,
            "native_handoff_sha256": HANDOFF_SHA256, "native_fit_authority_sha256": spec.FIT_AUTHORITY_SHA256,
            "arm": ARM, "age": AGE, "fixed_fits": list(JOBS), "layers_zero_based": list(LAYERS),
            "query_heads_per_layer": HEADS, "views_per_family": MIRRORS, "top_k": K,
            "fit_pins": {str(seed): pins for seed, (_, _, pins) in terminals.items()},
            "deserialized_archive_members": list(MEASURED_MEMBERS), "token_wire_opened": False,
            "answer_orientations_opened": False, "answer_arrays_deserialized": False,
            "model_executed": False, "keys_or_values_verified": False, "same_origin_verified": False,
            "owner_rows_exported": False, **count_nested(measured)}


def main():
    os.umask(0o077)
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--scored", type=Path, required=True)
    ap.add_argument("--handoff", type=Path, nargs=2, required=True, metavar=("FIRST", "REPLICA"))
    ap.add_argument("--execution", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--protocol-sha256", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    destination = args.out.parent.resolve()
    origins = (args.scored.resolve(), *(root.resolve() for root in args.handoff))
    require(not any(destination.is_relative_to(origin) for origin in origins),
            "structural aggregate must occupy a separate analysis directory")
    require(not os.path.lexists(args.out), "structural aggregate already exists")
    result = reduce(args.scored, args.handoff, args.execution, args.protocol, args.protocol_sha256)
    # Destination was requested independently and is never an archived directory.
    info = args.out.parent.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "structural aggregate requires a separate owner-only directory")
    payload = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    with NamedTemporaryFile(prefix=".tie-ceiling-", dir=args.out.parent) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        os.link(handle.name, args.out)
    print(f"{args.out.name}  {sha256(payload).hexdigest()}", flush=True)


if __name__ == "__main__":
    main()
