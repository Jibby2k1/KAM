"""Verify all fixed-fit opportunity bits and release only family-level aggregates."""

from argparse import ArgumentParser
from pathlib import Path
import os
import re

import opportunity_contract as spec


def check_accounting(path, pin, job):
    lines = spec.old.signed(path, pin).decode().splitlines()
    spec.require(len(lines) == 1 and spec.old.JOB.fullmatch(job), "one external Slurm row is required")
    fields = lines[0].strip().split("|")
    spec.require(len(fields) == 6, "wrong Slurm accounting fields")
    actual, status, exit_code, tres, account, partition = fields
    entries = [item.split("=", 1) for item in tres.split(",")]
    spec.require(all(len(item) == 2 for item in entries) and len(dict(entries)) == len(entries), "invalid GPU allocation")
    gpu = {key: value for key, value in entries if key == "gres/gpu" or key.startswith("gres/gpu:")}
    spec.require(actual == job and status == "COMPLETED" and exit_code == "0:0" and bool(gpu) and len(gpu) <= 2
                 and all(x == "1" for x in gpu.values())
                 and all(re.fullmatch(r"[A-Za-z0-9_.-]+", item) for item in (account, partition)),
                 "the committed task is not one completed GPU job")
    return {"job_id": job, "account": account, "partition": partition, "accounting_sha256": pin}


def check_fit(receipt, tape, lineage, ids, canary_pin, job):
    seed = lineage["seed"]
    basis = {"study": spec.WORKER, "phase": "fit", **lineage, "job_id": job, "array_index": spec.SEEDS.index(seed),
             "families": len(ids), "presentations": len(ids) * 2, "stock_passes": 2, "guards": spec.GUARDS,
             "canary_sha256": canary_pin}
    spec.require(type(receipt) is dict and set(receipt) == set(basis) | {"summary", "dose", "heads_without_background", "tape_sha256"}
                 and all(spec.old.canon(receipt[key]) == spec.old.canon(expected) for key, expected in basis.items())
                 and spec.is_pin(receipt["tape_sha256"]), "wrong fit provenance or incomplete score-closure assertions")
    tape_base = {"study": spec.TAPE, **lineage, "job_id": job}
    spec.require(type(tape) is dict and set(tape) == set(tape_base) | {"rows"}
                 and all(spec.old.canon(tape[key]) == spec.old.canon(expected) for key, expected in tape_base.items()),
                 "opportunity tape and worker do not bind the same frozen inputs")
    summary, eligible = spec.summarize_bits(tape["rows"], ids)
    spec.require(spec.old.canon(receipt["summary"]) == spec.old.canon(summary), "worker funnel and private bits disagree")
    admitted_sites = sum(values[spec.STAGES[-1]] for values in summary["by_site"].values())
    spec.check_metrics(receipt["dose"], admitted_sites)
    background = receipt["heads_without_background"]
    spec.require(type(background) is dict and set(background) == set(map(str, spec.LAYERS))
                 and all(type(x) is int and 0 <= x <= len(ids) * spec.CELLS * spec.old.HEADS
                         for x in background.values()), "head background count escaped its denominator")
    return summary, eligible


def cross_fit(tapes, identifiers):
    """Aggregate the nested site rules without treating fit repetitions as independent."""
    spec.require(set(tapes) == set(spec.SEEDS), "all three fixed pairs are needed")
    stage_count = dict.fromkeys(spec.STAGES, 0)
    fit_count = dict.fromkeys(map(str, range(len(spec.SEEDS) + 1)), 0)
    for i, identifier in enumerate(identifiers):
        rows = [tapes[seed]["rows"][i] for seed in spec.SEEDS]
        spec.require(all(row["id"] == identifier for row in rows), "fit tapes use a different family order")
        for column, rule in enumerate(spec.STAGES):
            stage_count[rule] += all(any(site[column] for site in row["sites"]) for row in rows)
        fit_count[str(sum(row["nominated_site"] is not None for row in rows))] += 1
    complete = stage_count[spec.STAGES[-1]]
    spec.require(complete == fit_count["3"] and sum(fit_count.values()) == len(identifiers),
                 "fixed-fit dose counts do not close")
    return {"all_fits_any_site": stage_count, "fits_with_complete_site_histogram": fit_count,
            "eligible_families": complete, "families": len(identifiers)}


def run(args):
    spec.check_stage(args.stage, args.protocol, args.protocol_sha256, args.source_manifest_sha256, (Path(__file__),))
    authority = spec.old.fit_authority(args.fit_authority)
    wire, widths = spec.wire_rows(args.wire, args.wire_sha256, args.protocol_sha256)
    ids = [row["id"] for row in wire["rows"]]
    lineages = {seed: spec.lineage(wire, args.wire_sha256, args.protocol_sha256, args.source_manifest_sha256,
                                  authority, seed) for seed in spec.SEEDS}
    canary_path = args.stage / f"opportunity-canary-{spec.SEEDS[0]}.safe.json"
    canary = spec.old.read_json(canary_path, args.canary_sha256, private=True)
    spec.check_canary(canary, lineages[spec.SEEDS[0]], widths)
    spec.require(canary["job_id"] == args.canary_job, "wrong committed canary allocation")
    canary_account = check_accounting(args.canary_accounting, args.canary_accounting_sha256, args.canary_job)
    spec.require(len(args.fit) == len(spec.SEEDS), "exactly three completed fit jobs are required")
    fit_safe, tapes, jobs = {}, {}, {args.canary_job}
    for seed, receipt_pin, job, accounting_path, accounting_pin in args.fit:
        spec.require(seed in set(map(str, spec.SEEDS)) and seed not in fit_safe and job not in jobs,
                     "duplicated or foreign fit identity")
        accounting = check_accounting(Path(accounting_path), accounting_pin, job)
        number = int(seed)
        folder = args.stage / f"opportunity-{seed}"
        spec.old.owner_dir(folder)
        receipt = spec.old.read_json(folder / "receipt.safe.json", receipt_pin, private=True)
        tape = spec.old.read_json(folder / "families.private.json", receipt["tape_sha256"], private=True)
        summary, eligible = check_fit(receipt, tape, lineages[number], ids, args.canary_sha256, job)
        fit_safe[seed] = {"accounting": accounting, "receipt_sha256": receipt_pin, "tape_sha256": receipt["tape_sha256"],
                          "checkpoint_sha256": lineages[number]["checkpoint_sha256"], "summary": summary,
                          "dose": receipt["dose"], "heads_without_background": receipt["heads_without_background"]}
        spec.require(summary["eligible_families"] == len(eligible), "reported eligibility disagrees with sealed tape")
        tapes[number] = tape
        jobs.add(job)
    result = cross_fit(tapes, ids)
    spec.old.owner_dir(args.out.parent)
    spec.old.write_once(args.out, {
        "study": spec.RESULT, "protocol_sha256": args.protocol_sha256, "source_manifest_sha256": args.source_manifest_sha256,
        "wire_sha256": args.wire_sha256, "prior_handoff_sha256": spec.PRIOR_HANDOFF,
        "fit_authority_sha256": spec.old.FIT_AUTHORITY_SHA256, "runtime_sha256": spec.old.ARCHIVED_RUNTIME_SHA256,
        "canary": {"sha256": args.canary_sha256, "accounting": canary_account},
        "fit_results": fit_safe, "cross_fit": result, "required_families": spec.ADVANCE,
        "fresh_source_review_eligible": result["eligible_families"] >= spec.ADVANCE, **spec.GUARDS,
    })


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("stage", "wire", "protocol", "fit-authority", "canary-accounting", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("wire-sha256", "protocol-sha256", "source-manifest-sha256",
                "canary-sha256", "canary-job", "canary-accounting-sha256"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--fit", required=True, action="append", nargs=5,
                        metavar=("SEED", "RECEIPT_SHA", "JOB", "ACCOUNTING_PATH", "ACCOUNTING_SHA"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
