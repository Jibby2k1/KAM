"""Reobserve terminal readout on the exact completed four-scale secant subset."""

from dataclasses import asdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from final_rms_bend import RMSShadow, TICKS, stock_readout, trace_tick
import reduce_rms_bend as grade
import run_stored_secants as parent
from secant_path import ARMS, BANKS, HOSTS, TICKS as ANCESTOR_TICKS, prepare_path


ENV = "KAM_NQ_RMS_"
ANTECEDENT_JOB = "54258017"
ANTECEDENT_SHA = "69011890f908983289177a16a1b0c7b1975b966f881ce2289baafe8c3c8502ae"
ANTECEDENT_SOURCE = "866d80bbd0c6769503c3cb13f24b99613c86592649c91ed338254b7d60a0b534"
ANTECEDENT_PROTOCOL = "bd9f2dabb74d2487af1040cbece38bf6801b4fad6af8cee8007890e71bba9624"
PRIVATE_TAPE = "rms.private.json"
base, stats, metric, ancestor, original = parent.base, parent.stats, parent.metric, parent.ancestor, parent.original
require = stats.require


def env(name):
    return os.environ[ENV+name]


def roots():
    older = parent.roots()
    stage, output = (base._dir(Path(env(key))) for key in ("STAGE", "OUTPUT"))
    require(stage.resolve() != output.resolve() and all(output.resolve() != path.resolve() for path in older[:3])
            and parent.env("STAGE_SHA256") == ANTECEDENT_SOURCE and parent.env("PROSPECT_SHA256") == ANTECEDENT_PROTOCOL
            and env("PROSPECT_SHA256") != ANTECEDENT_PROTOCOL, "new RMS custody must stay separate")
    original.native.signed(stage/"SOURCE.sha256", env("STAGE_SHA256"), bytes_out=False)
    original.native.signed(stage/"PROSPECT.md", env("PROSPECT_SHA256"), bytes_out=False)
    return (output, *older)


def prior_aggregate(older_results, roster):
    safe = base._read(older_results/f"secant-aggregate-{ANTECEDENT_JOB}.safe.json", ANTECEDENT_SHA)
    header = parent.header("aggregate", ANTECEDENT_JOB, roster)
    require(all(safe.get(key) == value for key, value in header.items())
            and safe["individual_scores_exported"] is False and safe["scoring_authorized_for_fresh_role"] is False
            and safe["analysis"]["articles_by_width"] == dict.fromkeys(stats.WIDTHS, 8)
            and safe["analysis"]["fixed_fits"] == list(stats.SEEDS)
            and safe["analysis"]["ticks"] == list(ANCESTOR_TICKS), "original complete secant result changed")
    fits = base._fit_receipts(safe["secant_seed_jobs"].values(), excluded_jobs=(ANTECEDENT_JOB, parent.GRADE_JOB, parent.SEAL_JOB))
    return safe, fits


def perform(runtime, cases, binding, geometry_rows, archived, frozen):
    model, stack, mixed = runtime
    ids = [case.row["id"] for case in cases]
    require(len(ids) == 16 and all(binding.admission["admitted_ids"][dose] == ids for dose in ("low", "high")),
            "the original engineering roster lost native admission")
    shadow = RMSShadow(model, metric.CUT)
    validated = []
    for i, (case, geometry, past, old) in enumerate(zip(cases, geometry_rows, archived, binding.physical_rows, strict=True)):
        article = case.row["id"]
        states = metric.prefix_states(model, stack, mixed, case, i)
        stocks = metric.passive_banks(states, case)
        commits = old["word_commitments"]
        require(old["id"] == past["id"] == geometry["id"] == article
                and metric.full_context_commitments(states) == commits["full_native_context"]
                and ancestor.word_commitment(stocks) == commits["stocks"]
                and old["targets"]["low"] == geometry["target_rms"], "original physical state or dose did not replay")
        per_host = past["cells"][ARMS[0]][BANKS[0]]
        stock_rms = {host: stock_readout(shadow, states[host], geometry["shadow_stock_sha256"][host],
                                         ancestor.word_commitment, per_host[host][0]["endpoint_components"]["stock"])
                     for host in HOSTS}
        validated.append((case, states, stocks, stock_rms, past["cells"], frozen[article]))

    prepared = []
    for case, states, stocks, stock_rms, archived_cells, tapes in validated:
        geometry = {bank: tuple(metric.source_rows(case, bank)) for bank in BANKS}
        paths, observed = {}, {}
        for arm in ARMS:
            paths[arm], observed[arm] = {}, {}
            for bank in BANKS:
                paths[arm][bank], observed[arm][bank] = {}, {}
                for host in HOSTS:
                    path = prepare_path(stocks[bank][host], tapes["endpoints"][bank][arm][host],
                                        tapes["gradients"][host][bank])
                    points = archived_cells[arm][bank][host]
                    endpoints = {item["tick"]: item for item in points}
                    unit = trace_tick(shadow, states[host], geometry[bank], path, stock_rms[host], endpoints[256])
                    paths[arm][bank][host] = (path, endpoints)
                    observed[arm][bank][host] = [unit]
        prepared.append((case, states, stock_rms, geometry, paths, observed))
    del validated

    result = []
    for case, states, stock_rms, geometry, paths, observed in prepared:
        for arm in ARMS:
            for bank in BANKS:
                for host in HOSTS:
                    path, endpoints = paths[arm][bank][host]
                    interior = [trace_tick(shadow, states[host], geometry[bank], path, stock_rms[host], endpoints[tick])
                                for tick in TICKS[1:-1]]
                    observed[arm][bank][host] = interior + observed[arm][bank][host]
        result.append({"id": case.row["id"], "width": case.row["prompt_width"], "cells": observed})
    shadow.verify_frozen()
    return result


def header(phase, job, roster):
    require(phase in ("rms", "aggregate") and base._job(job), "invalid RMS output identity")
    stats.checked_roster(roster)
    return {"study": grade.STUDY, "phase": phase, "job_id": job, "stage_sha256": env("STAGE_SHA256"),
            "protocol_sha256": env("PROSPECT_SHA256"), "prior_secant_aggregate_sha256": ANTECEDENT_SHA,
            "roster_sha256": stats.commitment(roster), "held_role_opened": False, "gradient_recomputed": False}


def fit_header(job, roster, seed, past):
    return {**header("rms", job, roster), "seed": seed, "secant_worker": asdict(past), "articles": 16,
            "ticks": list(TICKS), "all_readout_anchors_exact": True, "unit_state_words_exact": True,
            "registered_RMS_formula_verified": True, "individual_scores_exported": False}


def write_fit(root, job, roster, seed, past, rows):
    grade.read_fit(rows, roster)
    common = fit_header(job, roster, seed, past)
    target = root/f"rms-{seed}"
    require(not os.path.lexists(target), "RMS fit output must be newly issued")
    with TemporaryDirectory(dir=root, prefix=".rms-") as scratch:
        pending = Path(scratch)/"signed"
        pending.mkdir(mode=0o700)
        tape_pin = base._write(pending/PRIVATE_TAPE, {**common, "rows": rows})
        base._write(pending/"execution.safe.json", {**common, "tape_sha256": tape_pin})
        os.rename(pending, target)
    return target/"execution.safe.json"


def read_fit(root, receipt, roster, previous):
    folder = base._dir(root/f"rms-{receipt.seed}")
    execution = base._read(folder/"execution.safe.json", receipt.execution_sha256)
    tape = base._read(folder/PRIVATE_TAPE, receipt.tape_sha256)
    expected = fit_header(receipt.job_id, roster, receipt.seed, previous)
    require(execution == {**expected, "tape_sha256": receipt.tape_sha256} and tape == {**expected, "rows": tape["rows"]},
            "RMS fit lost exact prior secant source and private custody")
    return tape["rows"]


def phase_gpu(args, context, material, _unused):
    require(args.seed in stats.SEEDS and args.state is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "only the original fixed three fits are admissible")
    output, prior, replay_results, metric_results, metric_pin, metric_protocol = roots()
    cases, roster = parent.parent.registered_roster(args, context, material)
    _, prior_fits = prior_aggregate(prior, roster)
    meta = parent.replay.authority(args, context, material, metric_pin, metric_protocol, args.seed)
    old = parent.old_authorization(replay_results, meta, roster)[args.seed]
    old_points = parent.read_fit(prior, prior_fits[args.seed], roster, old)
    parent.check_scalars(old_points, roster)
    rows, _, frozen = parent.fit_geometry(replay_results, meta, roster, cases, args.seed, old)
    old_meta = parent.parent.metadata(args, context, material, metric_pin, metric_protocol, args.seed)
    original_bound = base.read_for_score(metric_results, seal_job_id=original.PARENT_PHYSICAL_JOB,
                                        seal_sha256=original.PARENT_PHYSICAL_SHA, roster=roster, seed=args.seed,
                                        metadata=old_meta)
    with ancestor.frozen_recipient(args, context) as runtime:
        measured = perform(runtime, cases, original_bound, rows, old_points, frozen)
    return write_fit(output, args.job_id, roster, args.seed, prior_fits[args.seed], measured)


def phase_cpu(args, context, material, _unused):
    require(args.seed is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "only the original fixed role can be reduced")
    output, prior, _old, _metric, _pin, _protocol = roots()
    _, roster = parent.parent.registered_roster(args, context, material)
    safe, prior_fits = prior_aggregate(prior, roster)
    receipts = base._fit_receipts(parent.parent.receipts(args.state),
                                  excluded_jobs=(args.job_id, ANTECEDENT_JOB, *(r.job_id for r in prior_fits.values())))
    rows = {seed: read_fit(output, receipts[seed], roster, prior_fits[seed]) for seed in stats.SEEDS}
    report = grade.reduce_complete(roster, rows)
    grade.aggregate_parity(report, safe["analysis"])
    result = {**header("aggregate", args.job_id, roster), "rms_seed_jobs": {str(seed): asdict(receipts[seed])
                                                                          for seed in stats.SEEDS},
              "matches_prior_gold_logit_secant_aggregate": True, "individual_scores_exported": False,
              "fresh_role_authorized": False, "analysis": report}
    path = output/f"rms-aggregate-{args.job_id}.safe.json"
    base._write(path, result)
    return path


def main():
    runtime = parent.parent.previous
    with patch.object(runtime, "score_seed", phase_gpu), patch.object(runtime, "grade", phase_cpu):
        runtime.main()


if __name__ == "__main__":
    main()
