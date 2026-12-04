"""Owner custody for the frozen-suffix reader metric, without a model runtime."""

from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

import reader_metric_statistics as stats


STUDY = "kam-nq-frozen-suffix-reader-metric-custody-v1"
JOB = re.compile(r"[1-9][0-9]*\Z", re.ASCII)
REASON = re.compile(r"[a-z][a-z0-9_]{0,79}\Z", re.ASCII)
CHECK_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./:+-]{0,127}\Z", re.ASCII)
METRIC = re.compile(r"[a-z][a-z0-9_]{0,47}\Z", re.ASCII)
MAX_JSON_BYTES = 16_000_000
TAPES = {"physical": "geometry.private.json", "score": "scores.private.json"}
PHYSICAL_FIELDS = ("id", "width", "admission", "targets", "geometry", "word_commitments", "reason_codes")


@dataclass(frozen=True)
class FitReceipt:
    seed: int
    job_id: str
    execution_sha256: str
    tape_sha256: str


@dataclass(frozen=True)
class SealReceipt:
    job_id: str
    safe_sha256: str
    private_sha256: str
    safe_path: Path


@dataclass(frozen=True, repr=False)
class ScoreBinding:
    root: Path
    seed: int
    metadata: dict = field(repr=False)
    roster: list = field(repr=False)
    admission: dict = field(repr=False)
    physical_rows: list = field(repr=False)
    receipt: SealReceipt
    physical_receipt: FitReceipt
    physical_jobs: tuple[str, ...]
    authority_sha256: str
    admission_sha256: str


@dataclass(frozen=True, repr=False)
class ReplayBinding:
    binding: ScoreBinding = field(repr=False)
    canonical_physical_sha256: str


def _pin(value):
    return type(value) is str and stats.HEX.fullmatch(value) is not None


def _job(value):
    return type(value) is str and JOB.fullmatch(value) is not None


def _seed(value):
    return type(value) is int and value in stats.SEEDS


def _normalize(value):
    """Convert keys before sorting and reject ambiguous integer/string aliases."""
    if type(value) is dict:
        result = {}
        for key, item in value.items():
            stats.require(type(key) in (int, str), "custody keys must be strings or archive integers")
            key = str(key)
            stats.require(key not in result, "ambiguous normalized custody keys")
            result[key] = _normalize(item)
        return result
    if type(value) in (list, tuple):
        return [_normalize(item) for item in value]
    stats.require(type(value) in (str, int, bool, float, type(None))
                  and (type(value) is not float or math.isfinite(value)), "only finite JSON values enter owner custody")
    return value


def canonical_json(value):
    return (json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _sha(payload):
    return sha256(payload).hexdigest()


def _keys_once(items):
    out = {}
    for key, value in items:
        stats.require(key not in out, "duplicate keys in signed owner JSON")
        out[key] = value
    return out


def _dir(path):
    path = Path(path).absolute()
    info = path.lstat()
    stats.require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
                  and stat.S_IMODE(info.st_mode) in (0o700, 0o2700), "expected a 0700 or 2700 owner directory")
    return path


def _read(path, sha):
    stats.require(_pin(sha), "an independent signed JSON digest is required")
    _dir(path.parent)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        stats.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and stat.S_IMODE(info.st_mode) == 0o600
                      and 0 < info.st_size <= MAX_JSON_BYTES, "expected a bounded 0600 owner JSON file")
        payload = handle.read(MAX_JSON_BYTES + 1)
    stats.require(len(payload) == info.st_size and _sha(payload) == sha, "signed owner JSON failed its exact digest")
    value = json.loads(payload, object_pairs_hook=_keys_once)
    stats.require(canonical_json(value) == payload, "signed owner JSON is not canonical")
    return value


def _write(path, value):
    _dir(path.parent)
    payload = canonical_json(value)
    stats.require(len(payload) <= MAX_JSON_BYTES, "owner JSON exceeds its sealed size bound")
    with NamedTemporaryFile(prefix=".nq-metric-owner-", dir=path.parent) as pending:
        os.fchmod(pending.fileno(), 0o600)
        pending.write(payload)
        pending.flush()
        os.fsync(pending.fileno())
        os.link(pending.name, path, follow_symlinks=False)
    return _sha(payload)


def _fit_metadata(metadata, seed):
    stats.require(_seed(seed) and type(metadata) is dict, "one fixed original fit is required")
    value = _normalize(metadata)
    stats.require(all(_pin(value.get(key)) for key in ("stage_sha256", "protocol_sha256"))
                  and value.get("seed", seed) == seed and value.get("held_role_opened", False) is False,
                  "fit authority omits its stage, protocol or original seed binding")
    return value


def _lineage(metadata):
    return {key: metadata[key] for key in ("stage_sha256", "protocol_sha256")}


def _base_header(phase, job, roster, lineage):
    stats.require(_job(job), "expected an exact Slurm task job ID")
    stats.checked_roster(roster)
    return {"study": STUDY, "phase": phase, "job_id": job, **lineage,
            "opaque_roster_sha256": stats.commitment(roster), "held_role_opened": False}


def _fit_header(phase, job, roster, seed, metadata):
    return {**_base_header(phase, job, roster, _lineage(metadata)), "seed": seed,
            "fit_authority_sha256": _sha(canonical_json(metadata))}


def _count_digests(value):
    if type(value) is dict:
        return sum(map(_count_digests, value.values()))
    stats.require(_pin(value), "physical word commitments must contain only SHA-256 leaves")
    return 1


def _audit_tree(value, strings=REASON):
    if type(value) is dict:
        return len(value) <= 48 and all(_audit_tree(item, strings) for item in value.values())
    if type(value) is list:
        return len(value) <= 8 and all(type(item) not in (list, dict) and _audit_tree(item, strings) for item in value)
    return value is None or type(value) in (bool, int, float) or (type(value) is str and strings.fullmatch(value) is not None)


def physical_row(*, article, width, admission, targets, geometry, word_commitments, reason_codes):
    """Construct one owner row from scalar physical metadata and digest leaves only."""
    value = _normalize({"id": article, "width": width, "admission": admission, "targets": targets,
                        "geometry": geometry, "word_commitments": word_commitments, "reason_codes": reason_codes})
    _physical_row(value)
    return value


def _physical_row(row):
    stats.require(stats.exact_keys(row, PHYSICAL_FIELDS) and _pin(row["id"]) and type(row["width"]) is int
                  and stats.exact_keys(row["admission"], stats.DOSES)
                  and all(type(v) is bool for v in row["admission"].values())
                  and stats.exact_keys(row["targets"], stats.DOSES) and all(stats.finite(v) and v >= 0 for v in row["targets"].values())
                  and type(row["geometry"]) is dict and _audit_tree(row["geometry"])
                  and type(row["word_commitments"]) is dict and _count_digests(row["word_commitments"]) > 0
                  and stats.exact_keys(row["reason_codes"], stats.DOSES), "invalid physical scalar row or word commitments")
    targets = row["targets"]
    stats.require(stats.same_float(targets["low"], targets["high"] / 2.)
                  and (targets["high"] >= .25 or not any(row["admission"].values())), "physical targets changed the registered two-dose scale")
    for dose in stats.DOSES:
        reasons = row["reason_codes"][dose]
        stats.require(type(reasons) is list and all(type(r) is str and REASON.fullmatch(r) for r in reasons)
                      and len(reasons) == len(set(reasons)) and row["admission"][dose] is (not reasons),
                      "invalid physical admission or reason codes")


def _physical_fields(rows, roster):
    stats.require(type(rows) is list and len(rows) == len(roster), "every original physical row is required")
    for row, wanted in zip(rows, roster, strict=True):
        _physical_row(row)
        stats.require(row["id"] == wanted["id"] and row["width"] == wanted["width"], "physical rows changed the original order or width")
    return {"articles": len(rows), "answer_head_calls": 0, "edited_model_forwards": 0,
            "eligible_by_width": {dose: {width: sum(row["admission"][dose] and (row["width"] > 4096) == bool(i) for row in rows)
                                         for i, width in enumerate(stats.WIDTHS)} for dose in stats.DOSES},
            "reason_counts": {dose: dict(Counter(reason for row in rows for reason in row["reason_codes"][dose]))
                              for dose in stats.DOSES}, "individual_geometry_exported": False}


def _fit_folder(root, phase, seed):
    stats.require(phase in TAPES and _seed(seed), "unknown custody fit phase or seed")
    return _dir(root) / f"{phase}-{seed}"


def _publish_fit(root, header, metadata, rows, diagnostics, *, checks=None):
    phase, seed, job = (header[key] for key in ("phase", "seed", "job_id"))
    folder = _fit_folder(root, phase, seed)
    tape = {**header, "authority": metadata, "rows": rows}
    if checks is not None:
        tape["checks"] = checks
    # Claim the fit directory exclusively. The signed execution receipt is the commit marker.
    folder.mkdir(mode=0o700, exist_ok=False)
    tape_sha = _write(folder / TAPES[phase], tape)
    exec_sha = _write(folder / "execution.safe.json", {**header, **diagnostics, "tape_sha256": tape_sha})
    return FitReceipt(seed, job, exec_sha, tape_sha)


def write_physical(root, *, seed, job_id, metadata, roster, rows):
    meta = _fit_metadata(metadata, seed)
    header = _fit_header("physical", job_id, roster, seed, meta)
    rows = _normalize(rows)
    fields = _physical_fields(rows, roster)
    return _publish_fit(root, header, meta, rows, fields)


def _checked_receipt(entry):
    if stats.exact_keys(entry, ("seed", "job_id", "execution_sha256", "tape_sha256")):
        entry = FitReceipt(**entry)
    stats.require(type(entry) is FitReceipt and _seed(entry.seed) and _job(entry.job_id)
                  and _pin(entry.execution_sha256) and _pin(entry.tape_sha256), "invalid independent fit receipt")
    return entry


def _fit_receipts(receipts, *, excluded_jobs=()):
    receipts = [_checked_receipt(item) for item in receipts]
    stats.require(len(receipts) == len(stats.SEEDS) and {item.seed for item in receipts} == set(stats.SEEDS)
                  and len({item.job_id for item in receipts}) == len(stats.SEEDS)
                  and not {item.job_id for item in receipts}.intersection(excluded_jobs), "invalid exact matched fit job roster")
    return {item.seed: item for item in receipts}


def _read_fit(root, entry, header, metadata, diagnostics_reader):
    phase = header["phase"]
    folder = _dir(_fit_folder(root, phase, entry.seed))
    execution = _read(folder / "execution.safe.json", entry.execution_sha256)
    stats.require(type(execution) is dict and all(execution.get(key) == val for key, val in header.items())
                  and execution.get("tape_sha256") == entry.tape_sha256, "execution receipt did not authorize that tape")
    tape = _read(folder / TAPES[phase], entry.tape_sha256)
    body = ("rows", "authority") if phase == "physical" else ("rows", "authority", "checks")
    stats.require(stats.exact_keys(tape, (*header, *body)) and all(tape[key] == val for key, val in header.items())
                  and canonical_json(tape["authority"]) == canonical_json(metadata), "private tape lost its fit or source authority")
    fields = diagnostics_reader(tape)
    stats.require(canonical_json(execution) == canonical_json({**header, **fields, "tape_sha256": entry.tape_sha256}),
                  "per-fit execution fields differ from its private tape")
    return tape


def _read_physical(root, entry, metadata, roster):
    header = _fit_header("physical", entry.job_id, roster, entry.seed, metadata)
    return _read_fit(root, entry, header, metadata, lambda tape: _physical_fields(tape["rows"], roster))["rows"]


def _all_metadata(metadata_by_seed):
    metadata = stats.checked_fits(metadata_by_seed)
    result = {seed: _fit_metadata(metadata[seed], seed) for seed in stats.SEEDS}
    lineage = _lineage(result[stats.SEEDS[0]])
    stats.require(all(_lineage(value) == lineage for value in result.values()), "matched fits disagree on stage or protocol")
    return result, lineage


def _seal_names(root, job):
    stats.require(_job(job), "invalid physical seal job ID")
    root = _dir(root)
    return root / f"physical-grade-{job}.safe.json", root / f"physical-roster-{job}.private.json"


def _receipt_sheet(fits):
    return {str(seed): asdict(fits[seed]) for seed in stats.SEEDS}


def seal_physical(root, *, job_id, roster, metadata_by_seed, receipts):
    metadata, lineage = _all_metadata(metadata_by_seed)
    fits = _fit_receipts(receipts, excluded_jobs=(job_id,))
    header = _base_header("physical_seal", job_id, roster, lineage)
    flags = {seed: {row["id"]: row["admission"] for row in _read_physical(root, entry, metadata[seed], roster)}
             for seed, entry in fits.items()}
    admission = stats.seal_rosters(roster, flags)
    common = {**header, "physical_seed_jobs": _receipt_sheet(fits), "scores_opened": False,
              "capacity": stats.capacity_summary(roster, admission)}
    safe_file, private_file = _seal_names(root, job_id)
    private_sha = _write(private_file, {**common, "admission": admission})
    safe_sha = _write(safe_file, {**common, "private_seal_sha256": private_sha})
    return SealReceipt(job_id, safe_sha, private_sha, safe_file)


def _open_seal(root, job, sha, roster, lineage):
    header = _base_header("physical_seal", job, roster, lineage)
    safe_file, private_file = _seal_names(root, job)
    safe = _read(safe_file, sha)
    stats.require(stats.exact_keys(safe, (*header, "physical_seed_jobs", "scores_opened", "capacity", "private_seal_sha256"))
                  and all(safe[key] == value for key, value in header.items()) and safe["scores_opened"] is False,
                  "unexpected engineering physical seal or lineage")
    private_sha = safe["private_seal_sha256"]
    private = _read(private_file, private_sha)
    common = {key: value for key, value in safe.items() if key != "private_seal_sha256"}
    stats.require(stats.exact_keys(private, (*common, "admission")) and all(private[key] == val for key, val in common.items())
                  and stats.capacity_summary(roster, private["admission"]) == safe["capacity"], "physical seal capacity or private membership differs")
    admission = private["admission"]
    stats.require(admission["passed"]["high"] is True, "the authenticated high physical gate authorizes no scoring")
    sheet = stats.checked_fits(safe["physical_seed_jobs"])
    fits = _fit_receipts(sheet.values(), excluded_jobs=(job,))
    stats.require(all(_checked_receipt(sheet[seed]).seed == seed for seed in stats.SEEDS), "physical seed report labels disagree")
    return admission, fits, SealReceipt(job, sha, private_sha, safe_file)


def read_for_score(root, *, seal_job_id, seal_sha256, roster, seed, metadata):
    meta = _fit_metadata(metadata, seed)
    root = _dir(root)
    admission, fits, receipt = _open_seal(root, seal_job_id, seal_sha256, roster, _lineage(meta))
    old = _read_physical(root, fits[seed], meta, roster)
    stats.require(all(row["admission"][dose] for row in old for dose in stats.DOSES
                      if row["id"] in admission["admitted_ids"][dose]), "private roster includes a failed fit geometry")
    return ScoreBinding(root, seed, meta, _normalize(roster), admission, old, receipt, fits[seed],
                        tuple(fits[fit].job_id for fit in stats.SEEDS), _sha(canonical_json(meta)), _sha(canonical_json(admission)))


def _check_binding(binding):
    stats.require(type(binding) is ScoreBinding and binding.authority_sha256 == _sha(canonical_json(binding.metadata))
                  and binding.admission_sha256 == _sha(canonical_json(binding.admission)), "scoring authority or admission changed after read")
    stats.checked_seal(binding.roster, binding.admission)


def verify_physical_replay(binding, recomputed_rows):
    """Call before any new scores or VJP. Original and fresh key types normalize first."""
    _check_binding(binding)
    rows = _normalize(recomputed_rows)
    _physical_fields(rows, binding.roster)
    data = canonical_json(rows)
    stats.require(data == canonical_json(binding.physical_rows), "recomputed physical words, doses or admission differ")
    return ReplayBinding(binding, _sha(data))


def _score_header(job_id, seal, physical, replay_sha, metadata, roster):
    return {**_fit_header("score", job_id, roster, physical.seed, metadata), "physical_seal_sha256": seal.safe_sha256,
            "physical_job_id": physical.job_id, "physical_tape_sha256": physical.tape_sha256,
            "physical_rows_canonical_sha256": replay_sha}


def _score_fields(rows, admission, checks):
    high = admission["admitted_ids"]["high"]
    low = set(admission["admitted_ids"]["low"]) if admission["passed"]["low"] else set()
    stats.require(type(rows) is list and len(rows) == len(high), "scores omitted a sealed high-dose source")
    for item, article in zip(rows, high, strict=True):
        stats.require(stats.exact_keys(item, ("id", "doses", "full_control")) and item["id"] == article
                      and stats.exact_keys(item["doses"], stats.DOSES if article in low else ("high",))
                      and stats.exact_keys(item["full_control"], stats.BANKS), "scores changed the sealed articles or dose roster")
        for bank in item["full_control"].values():
            stats.require(stats.exact_keys(bank, stats.HOSTS), "wrong full-dose control host roster")
            for score in bank.values():
                stats.logp(score)
        for direction in item["doses"].values():
            stats.require(stats.exact_keys(direction, stats.DIRECTIONS), "wrong signed treatment directions")
            for banks in direction.values():
                stats.require(stats.exact_keys(banks, stats.BANKS), "wrong score bank roster")
                for host in banks.values():
                    stats.require(stats.exact_keys(host, stats.HOSTS), "wrong score host roster")
                    for cell in host.values():
                        stats._cell(cell)
    stats.require(type(checks) is dict and _audit_tree(checks, CHECK_WORD), "score checks must contain scalar audit metadata")
    return {"high_articles": len(high), "low_articles": len(low), "individual_scores_exported": False,
            "checks_sha256": _sha(canonical_json(checks))}


def write_scores(root, *, job_id, replay, rows, checks=None):
    stats.require(type(replay) is ReplayBinding and type(replay.binding) is ScoreBinding, "missing exact physical replay")
    bound = replay.binding
    _check_binding(bound)
    stats.require(_dir(root) == bound.root and job_id not in (bound.receipt.job_id, *bound.physical_jobs)
                  and _sha(canonical_json(bound.physical_rows)) == replay.canonical_physical_sha256,
                  "score writer changed its job, replay or protected root")
    header = _score_header(job_id, bound.receipt, bound.physical_receipt, replay.canonical_physical_sha256, bound.metadata, bound.roster)
    rows = _normalize(rows)
    checks = {} if checks is None else _normalize(checks)
    fields = _score_fields(rows, bound.admission, checks)
    return _publish_fit(root, header, bound.metadata, rows, fields, checks=checks)


def _descriptive_checks(checks, admission):
    allowed_doses = tuple(dose for dose in stats.DOSES if admission["passed"][dose])
    value = checks.get("descriptive_up_space")
    stats.require(stats.exact_keys(value, allowed_doses), "descriptive space checks changed the admitted dose roster")
    metric_roster = None
    for by_bank in value.values():
        stats.require(stats.exact_keys(by_bank, stats.BANKS), "descriptive space checks require both registered banks")
        for hosts in by_bank.values():
            stats.require(stats.exact_keys(hosts, stats.HOSTS), "descriptive space checks require both native hosts")
            for measures in hosts.values():
                stats.require(type(measures) is dict and 0 < len(measures) <= 24
                              and all(METRIC.fullmatch(key) and (val is None or stats.finite(val)) for key, val in measures.items()),
                              "descriptive space checks require named scalar aggregates")
                metric_roster = set(measures) if metric_roster is None else metric_roster
                stats.require(set(measures) == metric_roster, "descriptive space checks changed the metric roster")
    return value


def grade_scores(root, *, job_id, seal_job_id, seal_sha256, roster, metadata_by_seed, receipts, release_checks=()):
    stats.require(type(release_checks) is tuple and release_checks in ((), ("descriptive_up_space",)),
                  "only prespecified aggregate score checks can be released")
    metadata, lineage = _all_metadata(metadata_by_seed)
    admitted, physical_fits, seal = _open_seal(root, seal_job_id, seal_sha256, roster, lineage)
    prior_jobs = (seal_job_id, *(entry.job_id for entry in physical_fits.values()))
    stats.require(job_id not in prior_jobs, "grading requires an independent job ID")
    fits = _fit_receipts(receipts, excluded_jobs=(*prior_jobs, job_id))
    source_by_seed = {seed: _read_physical(root, physical_fits[seed], metadata[seed], roster) for seed in stats.SEEDS}
    rebuilt = stats.seal_rosters(roster, {seed: {row["id"]: row["admission"] for row in source_by_seed[seed]}
                                        for seed in stats.SEEDS})
    stats.require(canonical_json(rebuilt) == canonical_json(admitted), "sealed roster did not replay from the three physical tapes")
    rows_by_seed, safe_descriptive = {}, {}
    for seed, entry in fits.items():
        exact = _sha(canonical_json(source_by_seed[seed]))
        header = _score_header(entry.job_id, seal, physical_fits[seed], exact, metadata[seed], roster)
        tape = _read_fit(root, entry, header, metadata[seed], lambda tape: _score_fields(tape["rows"], admitted, tape["checks"]))
        rows_by_seed[seed] = tape["rows"]
        if release_checks:
            safe_descriptive[str(seed)] = {"descriptive_up_space": _descriptive_checks(tape["checks"], admitted)}
    analysis = stats.summarize(roster, admitted, rows_by_seed)
    output = _dir(root) / f"reader-metric-{job_id}.safe.json"
    result = {**_base_header("grade", job_id, roster, lineage), "physical_seal_sha256": seal_sha256,
              "score_seed_jobs": _receipt_sheet(fits), "analysis": analysis, "individual_scores_exported": False}
    if release_checks:
        result["fit_descriptive_checks"] = safe_descriptive
    _write(output, result)
    return output
