"""Verify complete natural-role shard coverage and recompute pooled intervals on HPG."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from stat import S_ISREG

import numpy as np

from natural_trial import (ARMS, FIELDS, PHASES, PRIVATE_TRACE_SCHEMA, add_diagnostics,
                           diagnostic_means, new_diagnostics, require_private_parent, summarize)

ISSUE_FIELDS = {"queries", "parent_dose", "parent_cap_active", "zero_parent_dose", "score_rms",
                "score_oscillation", "empty_rare_group", "stock_rare_mass", "edited_rare_mass",
                "requested_head_linf", "bf16_issued_head_linf", "bf16_zero_issued_write",
                "native_write_reconstruction_linf"}
RECEIPT_ONLY = {"strata", "issued_write_diagnostics", "private_trace_sha256"}


def read_private(path):
    require_private_parent(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as source:
        info = os.fstat(source.fileno())
        if not S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise ValueError("source and trace files must be regular and owner-only")
        return source.read()


def verify_diagnostics(record, max_answer):
    if set(record) != set(PHASES):
        raise ValueError("invalid issue diagnostic phases")
    for phase, arms in record.items():
        if set(arms) != set(ARMS):
            raise ValueError("invalid issue diagnostic arms")
        for arm, sums in arms.items():
            if phase != "support" and arm == "stock":
                if sums:
                    raise ValueError("unexpected stock-only diagnostic for untracked phase")
                continue
            if set(sums) != ISSUE_FIELDS:
                raise ValueError("invalid issue diagnostic fields")
            if not all(type(v) in (float, int) and np.isfinite(v) for v in sums.values()):
                raise ValueError("invalid issue diagnostic values")
            count = sums["queries"]
            if (type(count) is not int or count < 2
                    or phase == "support" and count != 2
                    or phase == "greedy_answer" and count > 2 * max_answer
                    or phase == "teacher_nll" and (count > 64 or count % 2)):
                raise ValueError("invalid issue diagnostic query count")
    teacher = record["teacher_nll"]
    if len({teacher[arm]["queries"] for arm in ARMS if arm != "stock"}) != 1:
        raise ValueError("teacher-forced arms used different token denominators")


def verify_shard(trace_path, receipt_path, source_ids, source_pin, role):
    raw = read_private(trace_path)
    trace = json.loads(raw)
    receipt = json.loads(receipt_path.read_bytes())
    if set(trace) != {"schema", "metadata", "rows"} or trace["schema"] != PRIVATE_TRACE_SCHEMA:
        raise ValueError("invalid private shard schema")
    digest = sha256(raw).hexdigest()
    if receipt.get("private_trace_sha256") != digest:
        raise ValueError("private trace differs from its committed shard receipt")
    meta = trace["metadata"]
    expected = {name: value for name, value in receipt.items() if name not in RECEIPT_ONLY}
    expected["arms"] = list(ARMS)
    if meta != expected or meta.get("metrics") != list(FIELDS):
        raise ValueError("shard receipt and trace metadata disagree")
    if meta.get("study") != "kam-musique-rare-key-mass-v2":
        raise ValueError("unsupported study")
    if meta.get("source_commitment") != source_pin or meta.get("role") != role:
        raise ValueError("mixed source commitment or trial role")
    scope = meta["role_range"]
    offset, stop = scope["start"], scope["stop_exclusive"]
    if (type(offset) is not int or type(stop) is not int
            or set(scope) != {"start", "stop_exclusive", "source_size"}
            or not 0 <= offset < stop <= len(source_ids) == scope["source_size"]):
        raise ValueError("invalid declared role range")
    chosen = trace["rows"]
    if len(chosen) != stop - offset or [row["source_id"] for row in chosen] != source_ids[offset:stop]:
        raise ValueError("trace IDs differ from the pinned source in the declared range")

    metrics, flags, diagnostic = [], [], new_diagnostics()
    max_answer = meta["maximum_answer_tokens"]
    if type(max_answer) is not int or max_answer < 1:
        raise ValueError("invalid maximum answer length")
    for row in chosen:
        if set(row) != {"source_id", "metrics", "strata", "diagnostic_sums"}:
            raise ValueError("unexpected row fields in a private trace")
        values = np.asarray(row["metrics"], dtype=np.float64)
        if (values.shape != (len(ARMS), len(FIELDS)) or np.any(~np.isfinite(values))
                or np.any(values < 0) or np.any(values[:, :3] > 1)):
            raise ValueError("invalid row metric vector")
        if len(row["strata"]) != 2 or any(type(flag) is not bool for flag in row["strata"]):
            raise ValueError("invalid row strata")
        verify_diagnostics(row["diagnostic_sums"], max_answer)
        add_diagnostics(diagnostic, row["diagnostic_sums"])
        metrics.append(values)
        flags.append(row["strata"])
    if receipt["strata"] != summarize(metrics, flags) or receipt["issued_write_diagnostics"] != diagnostic_means(diagnostic):
        raise ValueError("pooled shard receipt does not replay from its committed private trace")
    return meta, metrics, flags, diagnostic, digest


def merge(source_path, source_pin, role, shards):
    source = read_private(source_path)
    if sha256(source).hexdigest() != source_pin:
        raise ValueError("role source differs from its commitment")
    source_ids = [row["id"] for row in json.loads(source)["rows"]]
    if not source_ids or any(not isinstance(i, str) or not i for i in source_ids) or len(set(source_ids)) != len(source_ids):
        raise ValueError("qualified source must have unique ordered string identifiers")
    parts = sorted((verify_shard(*part, source_ids, source_pin, role) for part in shards),
                   key=lambda part: part[0]["role_range"]["start"])
    expected, next_start = None, 0
    rows, strata, witnesses = [], [], []
    diagnostic = new_diagnostics()
    for meta, metrics, flags, issued, digest in parts:
        scope = meta["role_range"]
        if scope["start"] != next_start:
            raise ValueError("shards overlap, repeat, or leave a gap")
        next_start = scope["stop_exclusive"]
        fixed = {name: value for name, value in meta.items() if name not in ("slurm_job_id", "role_range")}
        if expected is None:
            expected = fixed
        elif expected != fixed:
            raise ValueError("shards differ in fixed model or intervention parameters")
        rows.extend(metrics)
        strata.extend(flags)
        add_diagnostics(diagnostic, issued)
        witnesses.append({"start": scope["start"], "stop_exclusive": next_start,
                          "slurm_job_id": meta["slurm_job_id"], "private_trace_sha256": digest})
    if expected is None or next_start != len(source_ids):
        raise ValueError("shards do not cover the complete pinned role")
    return {**expected, "role_range": {"start": 0, "stop_exclusive": next_start, "source_size": len(source_ids)},
            "shards": witnesses, "strata": summarize(rows, strata),
            "issued_write_diagnostics": diagnostic_means(diagnostic)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--role", choices=("development", "held"), required=True)
    parser.add_argument("--shard", nargs=2, action="append", type=Path, metavar=("PRIVATE_TRACE", "SAFE_RECEIPT"),
                        required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    result = merge(args.source, args.pin, args.role, args.shard)
    with args.out.open("x") as out:
        json.dump(result, out, sort_keys=True, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
