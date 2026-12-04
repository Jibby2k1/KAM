"""Separate provenance and aggregate grading for an immutable endpoint replay."""

from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import reader_metric_custody as base
import reader_metric_statistics as stats
import value_direction_custody as original

STUDY = "kam-nq-value-direction-stored-words-v2"
GEOMETRY_TAPE, SCORE_TAPE, TENSOR_TAPE = "design.private.json", "scores.private.json", "design-words.private.pt"
require = stats.require


def header(phase, job, meta, roster):
    value = original._header(phase, job, meta, roster)
    return {**value, "study": STUDY}


def fit_header(phase, job, meta, roster, seal_pin):
    value = original._fit_header(phase, job, meta, roster, seal_pin)
    return {**value, "study": STUDY}


def split_geometry(rows):
    normalized = base._normalize(rows)
    parent, extended = [], []
    for row in normalized:
        need = {"bank_rows", "position_sha256", "shadow_stock_sha256"}
        require(need <= set(row), "missing exact source bank or stock custody")
        extra = {k: row[k] for k in need}
        require(stats.exact_keys(extra["bank_rows"], stats.BANKS)
                and all(type(n) is int and 0 < n <= 8128 for n in extra["bank_rows"].values())
                and stats.exact_keys(extra["position_sha256"], stats.BANKS)
                and base._count_digests(extra["position_sha256"]) == len(stats.BANKS)
                and stats.exact_keys(extra["shadow_stock_sha256"], stats.HOSTS)
                and base._count_digests(extra["shadow_stock_sha256"]) == len(stats.HOSTS),
                "wrong source positions or stock word digest")
        parent.append({k: v for k, v in row.items() if k not in need})
        extended.append(row)
    return parent, extended


def tensor_receipt(value, completed):
    if not completed:
        require(value is None, "a failed fit cannot seal an edited tensor tape")
        return
    required = {"tensor_tape_sha256", "tensor_tape_bytes", "articles", "tensors", "basis_words_sha256"}
    require(stats.exact_keys(value, required) and base._pin(value["tensor_tape_sha256"])
            and base._pin(value["basis_words_sha256"]) and value["articles"] == 16
            and type(value["tensor_tape_bytes"]) is int and value["tensor_tape_bytes"] > 0
            and type(value["tensors"]) is int and value["tensors"] == 961,
            "unregistered tensor-tape receipt")


def write_fit(root, phase, job, roster, meta, rows, seal_pin, *, tensor_writer=None, designs=None,
              tensor_source=None):
    binding = fit_header(phase, job, meta, roster, seal_pin)
    if phase == "geometry":
        source, full = split_geometry(rows)
    else:
        require(tensor_source is not None and base._pin(tensor_source), "a score job needs the frozen words")
        source = full = base._normalize(rows)
    directory = original._folder(root, phase, meta["seed"])
    require(not os.path.lexists(directory), "worker receipts already exist")
    diagnostics = original._rows_summary(phase, source, roster)
    with TemporaryDirectory(prefix=".stored-value-words-", dir=directory.parent) as tmp:
        pending = Path(tmp) / "receipt"
        pending.mkdir(mode=0o700)
        tape_name = GEOMETRY_TAPE if phase == "geometry" else SCORE_TAPE
        tape = {**binding, "authority": meta, "rows": full, "frozen_tensor_input_sha256": tensor_source}
        tape_pin = base._write(pending / tape_name, tape)
        auxiliary = None
        if phase == "geometry":
            complete = all(row["passed"] for row in full)
            require(complete == (designs is not None), "exact frozen words must cover only a complete fit")
            if complete:
                auxiliary = tensor_writer(pending / TENSOR_TAPE, tape_pin, binding["fit_authority_sha256"], full, designs)
            tensor_receipt(auxiliary, complete)
        ready = {**binding, **diagnostics, "tape_sha256": tape_pin,
                 "frozen_tensor": auxiliary, "frozen_tensor_input_sha256": tensor_source}
        base._write(pending / "execution.safe.json", ready)
        os.rename(pending, directory)
    return directory / "execution.safe.json"


def read_fit(root, phase, receipt, roster, meta, seal_pin=None, *, tensor_source=None):
    entry = base._checked_receipt(receipt)
    require(entry.seed == meta["seed"], "wrong owner fit")
    expected = fit_header(phase, entry.job_id, meta, roster, seal_pin)
    folder = base._dir(original._folder(root, phase, entry.seed))
    observed = base._read(folder / "execution.safe.json", entry.execution_sha256)
    name = GEOMETRY_TAPE if phase == "geometry" else SCORE_TAPE
    tape = base._read(folder / name, entry.tape_sha256)
    require(tape == {**expected, "authority": meta, "rows": tape["rows"], "frozen_tensor_input_sha256": tensor_source},
            "owner tape changed its role or authorized inputs")
    diagnostics = original._rows_summary(phase, split_geometry(tape["rows"])[0] if phase == "geometry" else tape["rows"], roster)
    frozen = observed["frozen_tensor"]
    if phase == "geometry":
        tensor_receipt(frozen, all(row["passed"] for row in tape["rows"]))
    else:
        require(frozen is None and base._pin(tensor_source), "a score receipt cannot change frozen words")
    require(observed == {**expected, **diagnostics, "tape_sha256": entry.tape_sha256,
                        "frozen_tensor": frozen, "frozen_tensor_input_sha256": tensor_source},
            "worker execution metadata did not replay")
    return tape["rows"], frozen, folder


def verify_receipt_path(path, receipt):
    from value_direction_exact_tape import verify_file

    verify_file(path, expected_sha256=receipt["tensor_tape_sha256"], expected_bytes=receipt["tensor_tape_bytes"])


def write_seal(root, job, roster, by_seed, receipts):
    metas, _ = base._all_metadata(by_seed)
    fits = base._fit_receipts(receipts, excluded_jobs=(job,))
    holders, auxiliary = {}, {}
    for seed, fit in fits.items():
        rows, extra, folder = read_fit(root, "geometry", fit, roster, metas[seed])
        holders[seed] = rows
        if extra is not None:
            verify_receipt_path(folder / TENSOR_TAPE, extra)
            auxiliary[str(seed)] = extra
    coverage = {width: sum(all(rows[i]["passed"] for rows in holders.values()) and (row["width"] > 4096) == bool(k)
                           for i, row in enumerate(roster)) for k, width in enumerate(stats.WIDTHS)}
    full = all(n == 8 for n in coverage.values())
    require(not full or set(auxiliary) == set(map(str, stats.SEEDS)), "a full seal lacks an immutable tensor set")
    report = {**header("seal", job, metas[stats.SEEDS[0]], roster),
              "geometry_seed_jobs": {str(seed): asdict(fit) for seed, fit in fits.items()},
              "frozen_tensor_by_seed": auxiliary, "common_by_width": coverage,
              "all_16_in_all_3_fits": full, "edited_answer_scores_opened": False}
    path = base._dir(root) / f"geometry-seal-{job}.safe.json"
    base._write(path, report)
    return path


def open_seal(root, job, sha, meta, roster):
    require(base._job(job) and base._pin(sha), "invalid independent geometry job and hash")
    safe = base._read(base._dir(root) / f"geometry-seal-{job}.safe.json", sha)
    expected = header("seal", job, meta, roster)
    require(all(safe[k] == v for k, v in expected.items())
            and safe["edited_answer_scores_opened"] is False and safe["all_16_in_all_3_fits"] is True
            and safe["common_by_width"] == dict.fromkeys(stats.WIDTHS, 8)
            and stats.exact_keys(safe["frozen_tensor_by_seed"], map(str, stats.SEEDS)),
            "seal lacks the entire immutable geometry roster")
    fits = base._fit_receipts(safe["geometry_seed_jobs"].values(), excluded_jobs=(job,))
    require(all(safe["geometry_seed_jobs"][str(seed)]["seed"] == seed for seed in stats.SEEDS),
            "swapped geometry receipt seed")
    for extra in safe["frozen_tensor_by_seed"].values():
        tensor_receipt(extra, True)
    return fits, safe["frozen_tensor_by_seed"]


def write_grade(root, job, roster, by_seed, receipts, seal_job, seal_pin):
    from engineering_statistics import reduce_engineering

    metas, _ = base._all_metadata(by_seed)
    first = metas[stats.SEEDS[0]]
    sources, frozen = open_seal(root, seal_job, seal_pin, first, roster)
    fits = base._fit_receipts(receipts, excluded_jobs=(job, seal_job, *(r.job_id for r in sources.values())))
    scored = {}
    for seed in stats.SEEDS:
        conditions, extra, folder = read_fit(root, "geometry", sources[seed], roster, metas[seed])
        require(extra == frozen[str(seed)], "sealed tensor receipt changed")
        verify_receipt_path(folder / TENSOR_TAPE, extra)
        scores, _, _ = read_fit(root, "score", fits[seed], roster, metas[seed], seal_pin,
                                tensor_source=extra["tensor_tape_sha256"])
        require(all(c["passed"] and c["geometry"] == s["geometry"] for c, s in zip(conditions, scores, strict=True)),
                "a score tape changes the sealed direction geometry")
        scored[seed] = scores
    result = {**header("grade", job, first, roster), "geometry_seal_sha256": seal_pin,
              "score_seed_jobs": {str(seed): asdict(fit) for seed, fit in fits.items()},
              "analysis": reduce_engineering(scored), "individual_scores_exported": False,
              "individual_directions_exported": False, "frozen_words_used": True}
    value = base._dir(root) / f"value-direction-{job}.safe.json"
    base._write(value, result)
    return value
