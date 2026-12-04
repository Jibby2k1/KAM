"""Independently recompute exact Texas labels and publish only the aggregate grade."""

from argparse import ArgumentParser
from itertools import product
import os
from pathlib import Path
import re
from types import FunctionType, SimpleNamespace

import numpy as np

import grade_ohio_stock as baseline
import reduce_numerical_formats as ohio
import score_texas as worker


OWNER_STUDY = "kam-census-texas-answer-prefill-held-orientation-v1"
STUDY = "kam-census-texas-answer-prefill-held-grade-v1"
POSITIONS = tuple(range(4))
REQUIRED = (40, 9, 1642)
DRAWS, SEED = 20_000, 913979
require = worker.require


def owner_views(orientation):
    """Apply the independent typed Ohio projector with the prospective Texas constants."""
    routine = baseline.source_role
    globals_for_texas = routine.__globals__ | {
        "STUDY": OWNER_STUDY,
        "FAMILIES": worker.FAMILIES,
        "VIEWS": worker.VIEWS,
        "FOUR_POSITION_COUNTS": (12, 12, 12, 12),
        "COUNTY": re.compile(r"48[0-9]{3}\Z", re.ASCII),
        "TRACT": re.compile(r"48[0-9]{9}\Z", re.ASCII),
        "OPTIONS": worker.CHOICES,
    }
    exact_texas_projector = FunctionType(routine.__code__, globals_for_texas, "exact_texas_projector")
    return exact_texas_projector(orientation)


def intervals(complete, joint_counts, positions):
    rng = np.random.Generator(np.random.PCG64(SEED))
    sampled_complete = np.zeros(DRAWS, dtype=np.int64)
    sampled_views = np.zeros(DRAWS, dtype=np.int64)
    positions = np.asarray(positions)
    for position in POSITIONS:
        members = np.flatnonzero(positions == position)
        require(members.shape == (12,), "Texas resampling strata changed")
        picks = members[rng.integers(0, len(members), size=(DRAWS, len(members)))]
        sampled_complete += np.asarray(complete)[picks].sum(axis=1)
        sampled_views += np.asarray(joint_counts)[picks].sum(axis=1)
    return {"complete_joint_families": np.quantile(sampled_complete / worker.FAMILIES, (.025, .975)).tolist(),
            "joint_view_macro": np.quantile(sampled_views / worker.VIEWS, (.025, .975)).tolist()}


def summarize(records, orientation):
    by_id = owner_views(orientation)
    require(list(by_id) == [row["id"] for row in records],
            "the score and orientation tapes differ in issued handles or order")
    cells, family_positions = {}, {}
    for record in records:
        require(baseline.shape(record, "id choice_logits top1_token_id"), "a native score record has extra fields")
        family, assignment, order, gold, position = by_id[record["id"]]
        score = {field: record[field] for field in ("choice_logits", "top1_token_id")}
        cells[family, assignment, order] = ohio.letter_response(score, ohio.fmt.PREFILL,
                                                               SimpleNamespace(gold_index=gold))
        family_positions[family] = position
    families = tuple(sorted(family_positions))
    by_family = {family: sum(cells[family, assignment, order].exact and cells[family, assignment, order].constrained
                             for assignment, order in product(range(6), ohio.ORDERS))
                 for family in families}
    complete = {family: count == 36 for family, count in by_family.items()}
    by_position = []
    for position in POSITIONS:
        position_families = [family for family in families if family_positions[family] == position]
        per_view = ohio.format_summary(cells, ohio.fmt.PREFILL, position_families)["all_views"]
        by_position.append({"position": position, "joint_complete": baseline.tally(complete[f] for f in position_families),
                            "views": per_view})
    full = ohio.format_summary(cells, ohio.fmt.PREFILL, families)
    joint = sum(by_family.values())
    total_complete = sum(complete.values())
    passing = (total_complete >= REQUIRED[0] and joint >= REQUIRED[2]
               and all(row["joint_complete"]["correct"] >= REQUIRED[1] for row in by_position))
    return full | {"joint_complete": baseline.tally(complete.values()),
                   "joint_correct_views": {"correct": joint, "total": worker.VIEWS},
                   "by_position": by_position,
                   "county_stratified_pointwise_95": intervals([complete[f] for f in families],
                                                              [by_family[f] for f in families],
                                                              [family_positions[f] for f in families]),
                   "stock_reference_passed": passing,
                   "minimums": dict(zip(("joint_complete", "joint_complete_at_each_position", "joint_views"),
                                        REQUIRED, strict=True))}


def exact_entries(metadata, receipt, extra_fields):
    return set(receipt) == set(metadata) | set(extra_fields) and all(receipt[k] == v for k, v in metadata.items())


def run(args):
    stock = worker.ohio.load_stock_helper(args.stock_helper)
    native = stock.load_native_helper(args.native_helper)
    issuance = worker.admit_issuance(args, stock)
    require(stock.owner_directory(args.wire.parent) and stock.owner_directory(args.worker_output)
            and stock.owner_directory(args.orientation.parent) and stock.owner_directory(args.out.parent),
            "grade requires separate private wire, scoring and label directories")
    rows = worker.validate_wire(worker.load_json(stock, args.wire, args.wire_sha256, private=True), stock)
    metadata = worker.receipt(args, stock, native, args.score_job, rows)
    safe = worker.load_json(stock, args.worker_output / worker.SAFE_NAME, args.worker_receipt_sha256)
    require(exact_entries(metadata, safe, ("study", "score_tape_sha256")) and safe["study"] == worker.WORKER_STUDY
            and stock.is_digest(safe["score_tape_sha256"]), "worker receipt does not confirm the exact native tape")
    tape = worker.load_json(stock, args.worker_output / worker.TAPE_NAME, safe["score_tape_sha256"], private=True)
    require(exact_entries(metadata, tape, ("study", "records")) and tape["study"] == worker.TAPE_STUDY
            and type(tape["records"]) is list and len(tape["records"]) == worker.VIEWS
            and [record["id"] for record in tape["records"]] == [row["id"] for row in rows],
            "worker tape does not cover the exact issued blind role")
    orientation = worker.load_json(stock, args.orientation, issuance["artifacts"]["owner_orientation_sha256"],
                                   private=True)
    value = summarize(tape["records"], orientation)
    grade_job = os.environ.get("SLURM_JOB_ID", "")
    require(stock.JOB.fullmatch(grade_job), "independent CPU grade requires a registered job ID")
    report = {"study": STUDY, "scope": worker.SCOPE, "grade_job_id": grade_job, "score_job_id": args.score_job,
              "role_job_id": args.role_job, "protocol_sha256": args.protocol_sha256,
              "issuance_sha256": args.issuance_sha256, "role_stage_sha256": args.role_stage_sha256,
              "score_stage_sha256": args.stage_sha256, "worker_receipt_sha256": args.worker_receipt_sha256,
              "worker_tape_sha256": safe["score_tape_sha256"],
              "model": metadata["model"], "native_precision": metadata["native_precision"],
              "position_stratified_bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole_county", "strata": 4},
              "fixed_row_complete_ceiling": {"correct": 12, "total": 48},
              "static_factual_and_options_only_complete_ceiling": {"correct": 0, "total": 48},
              "individual_records_exported": False, "causal_role_authorized": False, "analysis": value}
    pin = native.write_once(args.out, report)
    print(pin, args.out.name)


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    worker.add_role_arguments(cli)
    for name in ("orientation", "worker-output", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("score-job", "worker-receipt-sha256"):
        cli.add_argument(f"--{name}", required=True)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
