"""Run the preregistered residual telescope with exact RMS and secant anchors."""

from dataclasses import asdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from final_rms_bend import TICKS
import reduce_upstream_cuts as grade
from residual_telescope import LAYERS, ResidualShadow, anchor_stock, trace_tick
import run_rms_bend as rms
from secant_path import ARMS, BANKS, HOSTS, prepare_path


ENV = "KAM_NQ_RMS_UPSTREAM_"
PARENT_JOB = "54263134"
PARENT_SHA = "0173cbf2d970f62ec32d1e4fbc191a837edbdd6a34304fdecd50b81072242cc7"
PARENT_SOURCE = "7115be80aa0d857a5bf2ed4b34f1e708ff03a97747d239de1c939d73f9ba30ab"
PARENT_PROTOCOL = "a65ec63edd9a2a046d80bd8ab5aae797b25620ca8bc7d4b74687e5ab7dd56e83"
PRIVATE_TAPE = "upstream.private.json"
secant = rms.parent
base, stats, metric, ancestor, original = rms.base, rms.stats, rms.metric, rms.ancestor, rms.original
require = stats.require


def env(name):
    return os.environ[ENV+name]


def roots():
    previous = rms.roots()
    stage, output = (base._dir(Path(env(key))) for key in ("STAGE", "OUTPUT"))
    require(stage.resolve() != output.resolve() and all(output.resolve() != directory.resolve() for directory in previous[:4])
            and rms.env("STAGE_SHA256") == PARENT_SOURCE and rms.env("PROSPECT_SHA256") == PARENT_PROTOCOL
            and env("PROSPECT_SHA256") != PARENT_PROTOCOL, "new upstream custody must stay separate")
    original.native.signed(stage/"SOURCE.sha256", env("STAGE_SHA256"), bytes_out=False)
    original.native.signed(stage/"PROSPECT.md", env("PROSPECT_SHA256"), bytes_out=False)
    return (output, *previous)


def prior_aggregate(folder, roster):
    number, digest = PARENT_JOB, PARENT_SHA
    safe = base._read(folder/f"rms-aggregate-{number}.safe.json", digest)
    expected = rms.header("aggregate", number, roster)
    require(all(safe.get(key) == value for key, value in expected.items())
            and safe["matches_prior_gold_logit_secant_aggregate"] is True and safe["individual_scores_exported"] is False
            and safe["fresh_role_authorized"] is False and safe["analysis"]["articles_by_width"] == dict.fromkeys(stats.WIDTHS, 8)
            and safe["analysis"]["fixed_fits"] == list(stats.SEEDS) and safe["analysis"]["ticks"] == list(TICKS),
            "the exact prior complete RMS grade changed")
    receipts = base._fit_receipts(safe["rms_seed_jobs"].values(), excluded_jobs=(PARENT_JOB, rms.ANTECEDENT_JOB,
                                                                            secant.GRADE_JOB, secant.SEAL_JOB))
    return safe, receipts


def capture_stock(runtime, cases, bound, geometry_rows, original_secants, original_rms, frozen):
    model, stack, mixed = runtime
    expected = [case.row["id"] for case in cases]
    require(len(expected) == 16 and all(bound.admission["admitted_ids"][dose] == expected for dose in ("low", "high"))
            and metric.CUT == LAYERS[0]-1 and len(model.model.layers) == LAYERS[-1],
            "the source roster or post-block-16 intervention boundary changed")
    shadow = ResidualShadow(model, metric.CUT)
    require(len(shadow.layers) == len(LAYERS), "the exact decoder suffix length differs")
    cache = []
    for i, (case, geometry, older, later, physical) in enumerate(zip(cases, geometry_rows, original_secants, original_rms,
                                                                     bound.physical_rows, strict=True)):
        article = case.row["id"]
        states = metric.prefix_states(model, stack, mixed, case, i)
        stocks = metric.passive_banks(states, case)
        commits = physical["word_commitments"]
        require(physical["id"] == older["id"] == later["id"] == geometry["id"] == article
                and metric.full_context_commitments(states) == commits["full_native_context"]
                and ancestor.word_commitment(stocks) == commits["stocks"]
                and physical["targets"]["low"] == geometry["target_rms"], "exact original geometry or model context changed")
        older_cells, later_cells = older["cells"], later["cells"]
        anchor_rows = older_cells[ARMS[0]][BANKS[0]]
        anchors = {host: anchor_stock(shadow, states[host], ancestor.word_commitment, geometry["shadow_stock_sha256"][host],
                                       anchor_rows[host][0]["endpoint_components"]["stock"]) for host in HOSTS}
        cache.append((case, states, stocks, anchors, older_cells, later_cells, frozen[article]))
    return shadow, cache


def representatives(cache):
    for case, states, stocks, anchors, old, late, frozen in cache:
        positions = {bank: tuple(metric.source_rows(case, bank)) for bank in BANKS}
        cells = {}
        for arm in ARMS:
            cells[arm] = {}
            for bank in BANKS:
                cells[arm][bank] = {}
                for host in HOSTS:
                    path = prepare_path(stocks[bank][host], frozen["endpoints"][bank][arm][host], frozen["gradients"][host][bank])
                    old_points = {row["tick"]: row for row in old[arm][bank][host]}
                    late_points = {row["tick"]: row for row in late[arm][bank][host]}
                    cells[arm][bank][host] = (states[host], positions[bank], path, anchors[host], old_points, late_points)
        yield case, cells


def measure(shadow, cells, ticks):
    output = {}
    for arm in ARMS:
        output[arm] = {}
        for bank in BANKS:
            output[arm][bank] = {}
            for host in HOSTS:
                state, pos, path, anchor, earlier, later = cells[arm][bank][host]
                output[arm][bank][host] = [trace_tick(shadow, state, pos, path, anchor, earlier[tick], later[tick])
                                           for tick in ticks]
    return output


def perform(runtime, cases, bound, geometry_rows, original_secants, original_rms, frozen):
    shadow, cache = capture_stock(runtime, cases, bound, geometry_rows, original_secants, original_rms, frozen)
    prepared = [(case, state, measure(shadow, state, (256,))) for case, state in representatives(cache)]
    del cache
    results = []
    for case, state, endpoints in prepared:
        interior = measure(shadow, state, TICKS[1:-1])
        for arm in ARMS:
            for bank in BANKS:
                for host in HOSTS:
                    interior[arm][bank][host].extend(endpoints[arm][bank][host])
        results.append({"id": case.row["id"], "width": case.row["prompt_width"], "cells": interior})
    shadow.verify_frozen()
    return results


def header(phase, job, roster):
    require(phase in ("upstream", "aggregate") and base._job(job), "invalid upstream output identity")
    stats.checked_roster(roster)
    return {"study": grade.STUDY, "phase": phase, "job_id": job, "stage_sha256": env("STAGE_SHA256"),
            "protocol_sha256": env("PROSPECT_SHA256"), "prior_rms_aggregate_sha256": PARENT_SHA,
            "roster_sha256": stats.commitment(roster), "held_role_opened": False, "gradient_recomputed": False}


def fit_header(job, roster, seed, previous):
    return {**header("upstream", job, roster), "seed": seed, "rms_worker": asdict(previous), "articles": 16,
            "ticks": list(TICKS), "layers_one_based": list(LAYERS), "all_prior_readout_anchors_exact": True,
            "all_residual_merges_bitwise": True, "terminal_input_words_exact": True,
            "initial_target_rows_exact": True, "individual_scores_exported": False}


def write_fit(root, job, roster, seed, previous, rows):
    grade.read_fit(rows, roster)
    common = fit_header(job, roster, seed, previous)
    target = root/f"upstream-{seed}"
    require(not os.path.lexists(target), "upstream worker output must be newly issued")
    with TemporaryDirectory(dir=root, prefix=".upstream-") as temporary:
        pending = Path(temporary)/"signed"
        pending.mkdir(mode=0o700)
        tape_pin = base._write(pending/PRIVATE_TAPE, {**common, "rows": rows})
        base._write(pending/"execution.safe.json", {**common, "tape_sha256": tape_pin})
        os.rename(pending, target)
    return target/"execution.safe.json"


def read_fit(root, receipt, roster, previous):
    folder = base._dir(root/f"upstream-{receipt.seed}")
    execution = base._read(folder/"execution.safe.json", receipt.execution_sha256)
    tape = base._read(folder/PRIVATE_TAPE, receipt.tape_sha256)
    wanted = fit_header(receipt.job_id, roster, receipt.seed, previous)
    require(execution == {**wanted, "tape_sha256": receipt.tape_sha256} and tape == {**wanted, "rows": tape["rows"]},
            "upstream fit lost its exact predecessor and roster custody")
    return tape["rows"]


def phase_gpu(args, context, material, _unused):
    require(args.seed in stats.SEEDS and args.state is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "only the original three fixed fits are admissible")
    output, rms_root, secant_root, replay_root, metric_root, metric_pin, metric_protocol = roots()
    cases, roster = secant.parent.registered_roster(args, context, material)
    _, rms_fits = prior_aggregate(rms_root, roster)
    _, secant_fits = rms.prior_aggregate(secant_root, roster)
    old_metadata = secant.replay.authority(args, context, material, metric_pin, metric_protocol, args.seed)
    old = secant.old_authorization(replay_root, old_metadata, roster)[args.seed]
    prior_secants = secant.read_fit(secant_root, secant_fits[args.seed], roster, old)
    secant.check_scalars(prior_secants, roster)
    prior_rms = rms.read_fit(rms_root, rms_fits[args.seed], roster, secant_fits[args.seed])
    rms.grade.read_fit(prior_rms, roster)
    geometry, _, frozen = secant.fit_geometry(replay_root, old_metadata, roster, cases, args.seed, old)
    original_meta = secant.parent.metadata(args, context, material, metric_pin, metric_protocol, args.seed)
    original_bound = base.read_for_score(metric_root, seal_job_id=original.PARENT_PHYSICAL_JOB,
                                        seal_sha256=original.PARENT_PHYSICAL_SHA, roster=roster, seed=args.seed,
                                        metadata=original_meta)
    with ancestor.frozen_recipient(args, context) as runtime:
        rows = perform(runtime, cases, original_bound, geometry, prior_secants, prior_rms, frozen)
    return write_fit(output, args.job_id, roster, args.seed, rms_fits[args.seed], rows)


def phase_cpu(args, context, material, _unused):
    require(args.seed is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "only the frozen engineering roster can be reduced")
    output, rms_root, *_unused_roots = roots()
    _, roster = secant.parent.registered_roster(args, context, material)
    previous, rms_fits = prior_aggregate(rms_root, roster)
    receipts = base._fit_receipts(secant.parent.receipts(args.state),
                                  excluded_jobs=(args.job_id, PARENT_JOB, *(r.job_id for r in rms_fits.values())))
    rows = {seed: read_fit(output, receipts[seed], roster, rms_fits[seed]) for seed in stats.SEEDS}
    report = grade.reduce_complete(roster, rows)
    grade.aggregate_parity(report, previous["analysis"])
    result = {**header("aggregate", args.job_id, roster), "upstream_seed_jobs": {str(seed): asdict(receipts[seed])
                                                                               for seed in stats.SEEDS},
              "matches_prior_fixed_denominator_aggregate": True, "individual_scores_exported": False,
              "fresh_role_authorized": False, "analysis": report}
    path = output/f"upstream-aggregate-{args.job_id}.safe.json"
    base._write(path, result)
    return path


def main():
    runtime = secant.parent.previous
    with patch.object(runtime, "score_seed", phase_gpu), patch.object(runtime, "grade", phase_cpu):
        runtime.main()


if __name__ == "__main__":
    main()
