"""Independently seal the complete engineering design and its exact score replay."""

from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import reader_metric_custody as parent
import reader_metric_statistics as stats

STUDY = "kam-nq-value-direction-engineering-v1"
FOLDER = {"geometry": "geometry", "score": "score"}
TAPES = {"geometry": "design.private.json", "score": "scores.private.json"}
GEOMETRY_KEYS = {"id", "width", "passed", "reason_codes", "target_rms",
                 "geometry", "audit", "gradient_words", "endpoint_words"}
SCORE_KEYS = {"id", "width", "arms", "geometry", "controls"}
ARMS = ("natural_x", "learned_u", "projected_x", "projected_u", "random_span", "oracle_span", "oracle_full")
require = stats.require


def _header(phase, job, meta, roster):
    require(parent._job(job) and phase in ("geometry", "score", "seal", "grade"), "invalid independent job")
    stats.checked_roster(roster)
    lineage = parent._lineage(meta)
    require(all(parent._pin(value) for value in lineage.values()), "wrong direction study authority")
    return {"study": STUDY, "phase": phase, "job_id": job, **lineage,
            "opaque_roster_sha256": stats.commitment(roster), "held_role_opened": False}


def _folder(root, phase, seed):
    require(phase in FOLDER and seed in stats.SEEDS, "invalid experiment worker folder")
    return parent._dir(root) / f"{FOLDER[phase]}-{seed}"


def _rows_summary(phase, rows, roster):
    require(type(rows) is list and len(rows) == len(roster), "the full engineering roster cannot be reduced")
    keys = GEOMETRY_KEYS if phase == "geometry" else SCORE_KEYS
    for row, authority in zip(rows, roster, strict=True):
        require(type(row) is dict and set(row) == keys and all(row[k] == authority[k] for k in ("id", "width")),
                "unexpected row shape, identity, order, or width")
    if phase == "score":
        return {"articles": len(rows), "all_original_articles": True, "individual_scores_exported": False}

    for row in rows:
        reasons = row["reason_codes"]
        require(type(reasons) is list and reasons == sorted(set(reasons))
                and all(parent.REASON.fullmatch(reason) for reason in reasons)
                and row["passed"] is (not reasons) and stats.finite(row["target_rms"]) and row["target_rms"] > 0.,
                "invalid new endpoint qualification")
        require(parent._audit_tree(row["geometry"]) and parent._audit_tree(row["audit"]),
                "endpoint descriptions may only contain approved scalar metadata")
        gradients, endpoints = row["gradient_words"], row["endpoint_words"]
        require(stats.exact_keys(gradients, stats.HOSTS)
                and all(stats.exact_keys(bank, stats.BANKS) for bank in gradients.values())
                and parent._count_digests(gradients) == 4, "missing a frozen host-bank covector")
        if row["passed"]:
            require(stats.exact_keys(endpoints, stats.BANKS)
                    and all(stats.exact_keys(bank, ARMS) for bank in endpoints.values())
                    and all(stats.exact_keys(arm, stats.HOSTS) for bank in endpoints.values() for arm in bank.values())
                    and all(stats.exact_keys(host, stats.SIGNS) for bank in endpoints.values()
                            for arm in bank.values() for host in arm.values())
                    and parent._count_digests(endpoints) == 56, "incomplete qualified endpoint commitment")
        else:
            require(endpoints == {}, "a failed row cannot authorize endpoint words")
    counts = {width: sum(row["passed"] and (row["width"] > 4096) == bool(i) for row in rows)
              for i, width in enumerate(stats.WIDTHS)}
    return {"articles": len(rows), "passed_by_width": counts,
            "reason_counts": dict(Counter(code for row in rows for code in row["reason_codes"])),
            "edited_answer_scores_opened": False, "stock_gradient_objective_evaluated": True}


def _fit_header(phase, job, meta, roster, seal_pin):
    require((seal_pin is None and phase == "geometry") or (parent._pin(seal_pin) and phase == "score"),
            "a score phase needs the exact seal")
    return {**_header(phase, job, meta, roster), "seed": meta["seed"],
            "fit_authority_sha256": sha256(parent.canonical_json(meta)).hexdigest(),
            "geometry_seal_sha256": seal_pin}


def write_fit(root, phase, job, roster, meta, rows, seal_pin):
    header = _fit_header(phase, job, meta, roster, seal_pin)
    rows = parent._normalize(rows)
    diagnostics = _rows_summary(phase, rows, roster)
    folder = _folder(root, phase, meta["seed"])
    require(not os.path.lexists(folder), "these fit receipts already exist")
    with TemporaryDirectory(prefix=".value-direction-fit-", dir=folder.parent) as current:
        pending = Path(current) / "receipts"
        pending.mkdir(mode=0o700)
        tape_digest = parent._write(pending / TAPES[phase], {**header, "authority": meta, "rows": rows})
        parent._write(pending / "execution.safe.json", {**header, **diagnostics, "tape_sha256": tape_digest})
        os.rename(pending, folder)
    return folder / "execution.safe.json"


def read_fit(root, phase, receipt, roster, meta, seal_pin=None):
    entry = parent._checked_receipt(receipt)
    require(entry.seed == meta["seed"], "wrong fit receipt seed")
    header = _fit_header(phase, entry.job_id, meta, roster, seal_pin)
    folder = _folder(root, phase, entry.seed)
    execution = parent._read(folder / "execution.safe.json", entry.execution_sha256)
    tape = parent._read(folder / TAPES[phase], entry.tape_sha256)
    require(tape == {**header, "authority": meta, "rows": tape["rows"]},
            "private execution lost its exact authority")
    diagnostics = _rows_summary(phase, tape["rows"], roster)
    require(execution == {**header, **diagnostics, "tape_sha256": entry.tape_sha256},
            "the signed execution does not authorize the attached worker tape")
    return tape["rows"]


def write_seal(root, job, roster, by_seed, receipts):
    metas, _ = parent._all_metadata(by_seed)
    fits = parent._fit_receipts(receipts, excluded_jobs=(job,))
    validations = {seed: read_fit(root, "geometry", fits[seed], roster, metas[seed]) for seed in stats.SEEDS}
    covered = {width: sum(all(rows[i]["passed"] for rows in validations.values())
                          and (row["width"] > 4096) == bool(k) for i, row in enumerate(roster))
               for k, width in enumerate(stats.WIDTHS)}
    header = _header("seal", job, metas[stats.SEEDS[0]], roster)
    safe = parent._dir(root) / f"geometry-seal-{job}.safe.json"
    parent._write(safe, {**header, "geometry_seed_jobs": {str(seed): asdict(fit) for seed, fit in fits.items()},
                        "common_by_width": covered, "all_16_in_all_3_fits": all(n == 8 for n in covered.values()),
                        "edited_answer_scores_opened": False})
    return safe


def open_seal(root, job, sha, meta):
    require(parent._job(job), "invalid common geometry seal job")
    safe = parent._read(parent._dir(root) / f"geometry-seal-{job}.safe.json", sha)
    require(all(safe[key] == value for key, value in parent._lineage(meta).items())
            and safe["study"] == STUDY and safe["phase"] == "seal" and safe["job_id"] == job
            and safe["held_role_opened"] is safe["edited_answer_scores_opened"] is False
            and safe["all_16_in_all_3_fits"] is True
            and safe["common_by_width"] == dict.fromkeys(stats.WIDTHS, 8),
            "the seal does not admit the full engineering roster")
    parent._fit_receipts(safe["geometry_seed_jobs"].values(), excluded_jobs=(job,))
    return safe


def write_grade(root, job, roster, by_seed, receipts, seal_job, seal_pin):
    from engineering_statistics import reduce_engineering

    metas, _ = parent._all_metadata(by_seed)
    meta = metas[stats.SEEDS[0]]
    seal = open_seal(root, seal_job, seal_pin, meta)
    require(seal["opaque_roster_sha256"] == stats.commitment(roster), "geometry seal from a different roster")
    prior = parent._fit_receipts(seal["geometry_seed_jobs"].values(), excluded_jobs=(job, seal_job))
    fits = parent._fit_receipts(receipts, excluded_jobs=(job, seal_job, *(r.job_id for r in prior.values())))
    rows = {}
    for seed in stats.SEEDS:
        conditions = read_fit(root, "geometry", prior[seed], roster, metas[seed])
        scores = read_fit(root, "score", fits[seed], roster, metas[seed], seal_pin)
        require(all(a["passed"] and a["geometry"] == b["geometry"] for a, b in zip(conditions, scores, strict=True)),
                "score tape changed the qualified ray geometry")
        rows[seed] = scores
    summary = reduce_engineering(rows)
    result = {**_header("grade", job, meta, roster), "geometry_seal_sha256": seal_pin,
              "score_seed_jobs": {str(seed): asdict(fit) for seed, fit in fits.items()},
              "analysis": summary, "individual_scores_exported": False,
              "individual_directions_exported": False}
    safe = parent._dir(root) / f"value-direction-{job}.safe.json"
    parent._write(safe, result)
    return safe
