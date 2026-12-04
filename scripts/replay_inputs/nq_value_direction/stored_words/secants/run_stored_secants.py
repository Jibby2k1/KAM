"""Run the separate held-closed FP32 diagnostics from the completed stored-word study."""

from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reader_metric_custody as base
import reader_metric_native as metric
import reader_metric_statistics as stats
import run_reader_metric as parent
import run_recipient_age as ancestor
import run_value_direction as original
import run_value_replay as replay
from reduce_secants import STUDY, read_fit as check_scalars, reduce_complete
from secant_path import (ARMS, BANKS, HOSTS, TICKS, ComponentShadow, endpoint_cell, prepare_path,
                         stock_component, trace_cell)
from value_direction_exact_tape import load_tape
import value_replay_custody as custody


ENV = "KAM_NQ_SECANT_"
GRADE_JOB, GRADE_SHA = "54252394", "fabc13c877840ce04869b9914ce1701f192e6cad15b098577a15f70e5784fc46"
SEAL_JOB, SEAL_SHA = "54249681", "64585c712afe00d9171f2e17fd207de75998235127cab487b63172f1d15047d9"
REPLAY_SOURCE = "0956baa441644bd968511de21735754bb52a4b8db3e383d0aa4157d9f091515e"
REPLAY_PROTOCOL = "6f6c39441e2d51959ec6f3ee576f0cfe1467c12f55b9ed2cbde084028c9dbdc1"
PRIVATE_TAPE = "secants.private.json"
require = stats.require


def env(name):
    return os.environ[ENV+name]


def roots():
    stage, output = (Path(env(name)) for name in ("STAGE", "OUTPUT"))
    replay_results, metric_results, _age, parent_pin, parent_protocol = replay.roots()
    stage, output = base._dir(stage), base._dir(output)
    require(all(output.resolve() != path.resolve() for path in (stage, replay_results, metric_results))
            and replay.env("STAGE_SHA256") == REPLAY_SOURCE and replay.env("AMENDMENT_SHA256") == REPLAY_PROTOCOL,
            "new secant output must stay separate from the completed owner stages")
    original.native.signed(stage/"SOURCE.sha256", env("STAGE_SHA256"), bytes_out=False)
    original.native.signed(stage/"PROSPECT.md", env("PROSPECT_SHA256"), bytes_out=False)
    require(env("PROSPECT_SHA256") != REPLAY_PROTOCOL, "the secant diagnostic requires a separate fixed prospect")
    return output, replay_results, metric_results, parent_pin, parent_protocol


def old_authorization(results, meta, roster):
    sealed = base._read(results/f"value-direction-{GRADE_JOB}.safe.json", GRADE_SHA)
    expected = custody.header("grade", GRADE_JOB, meta, roster)
    require(all(sealed.get(key) == value for key, value in expected.items())
            and sealed["geometry_seal_sha256"] == SEAL_SHA and sealed["frozen_words_used"] is True
            and sealed["held_role_opened"] is False and sealed["individual_scores_exported"] is False
            and sealed["analysis"]["development_only"] is True
            and sealed["analysis"]["decision"]["native_assay_calibrated"] is True
            and sealed["analysis"]["decision"]["held_confirmation_authorized"] is False,
            "the exact completed ancestor grade did not authorize this closed engineering replay")
    return base._fit_receipts(sealed["score_seed_jobs"].values(), excluded_jobs=(GRADE_JOB, SEAL_JOB))


def fit_geometry(replay_results, meta, roster, cases, seed, old_score):
    jobs, frozen = custody.open_seal(replay_results, SEAL_JOB, SEAL_SHA, meta, roster)
    geom = jobs[seed]
    rows, aux, folder = custody.read_fit(replay_results, "geometry", geom, roster, meta)
    require(aux == frozen[str(seed)], "original protected tensor file differs from the CPU seal")
    archive, _, _ = custody.read_fit(replay_results, "score", old_score, roster, meta, SEAL_SHA,
                                     tensor_source=aux["tensor_tape_sha256"])
    counts = {}
    for case, row, old in zip(cases, rows, archive, strict=True):
        sizes, positions_sha = replay.positions(case)
        require(case.row["id"] == row["id"] == old["id"] and old["geometry"] == row["geometry"]
                and row["passed"] is True and row["bank_rows"] == sizes and row["position_sha256"] == positions_sha,
                "sealed geometry, archive outcome controls or physical positions changed")
        counts[row["id"]] = sizes
    _, frozen_rows = load_tape(folder/custody.TENSOR_TAPE, expected_sha256=aux["tensor_tape_sha256"],
                              expected_bytes=aux["tensor_tape_bytes"], expected_basis_sha256=aux["basis_words_sha256"],
                              seed=seed, job_id=geom.job_id, geometry_tape_sha256=geom.tape_sha256,
                              fit_authority_sha256=sha256(base.canonical_json(meta)).hexdigest(),
                              geometry_rows=custody.split_geometry(rows)[0], bank_rows=counts,
                              word_commitment=ancestor.word_commitment)
    require(tuple(frozen_rows) == tuple(row["id"] for row in roster), "the complete pinned engineering tensor order changed")
    return rows, archive, frozen_rows


def perform(runtime, cases, binding, geometry_rows, archived_score, frozen):
    model, stack, mixed = runtime
    low, high = (binding.admission["admitted_ids"][dose] for dose in ("low", "high"))
    require(low == high == [case.row["id"] for case in cases] and len(low) == 16,
            "the closed engineering roster lost original complete physical admission")
    shadow = ComponentShadow(model, metric.CUT)
    staged = []
    # Authenticate every original native boundary and every t=0 likelihood word before issuing an edit.
    for i, (case, sealed, past, measured) in enumerate(zip(cases, geometry_rows, archived_score, binding.physical_rows,
                                                          strict=True)):
        article = case.row["id"]
        states = metric.prefix_states(model, stack, mixed, case, i)
        stock_rows = metric.passive_banks(states, case)
        commits = measured["word_commitments"]
        require(measured["id"] == article == sealed["id"] == past["id"]
                and metric.full_context_commitments(states) == commits["full_native_context"]
                and ancestor.word_commitment(stock_rows) == commits["stocks"]
                and measured["targets"]["low"] == sealed["target_rms"],
                "full native stock context, bank words or original dose did not replay")
        stock = {host: stock_component(shadow, states[host], sealed["shadow_stock_sha256"][host],
                                        ancestor.word_commitment) for host in HOSTS}
        staged.append((case, states, stock_rows, stock, past, frozen[article]))

    # Reproduce every t=1 archived scalar before evaluating an interior secant.
    prepared = []
    for case, states, stock_rows, stock, past, tensors in staged:
        cells = {}
        for arm in ARMS:
            cells[arm] = {}
            for bank in BANKS:
                loc = tuple(metric.source_rows(case, bank))
                cells[arm][bank] = {}
                for host in HOSTS:
                    path = prepare_path(stock_rows[bank][host], tensors["endpoints"][bank][arm][host],
                                        tensors["gradients"][host][bank])
                    cells[arm][bank][host] = endpoint_cell(
                        shadow, states[host], loc, stock[host], path, past["arms"][arm][bank][host],
                    )
        prepared.append((case, states, cells))
    del staged

    report = []
    for case, states, cells in prepared:
        arms = {arm: {bank: {host: trace_cell(shadow, states[host], cells[arm][bank][host]) for host in HOSTS}
                      for bank in BANKS} for arm in ARMS}
        report.append({"id": case.row["id"], "width": case.row["prompt_width"], "cells": arms})
    shadow.verify_frozen()
    return report


def header(phase, job, roster):
    require(phase in ("secant", "aggregate") and base._job(job), "invalid secant output identity")
    stats.checked_roster(roster)
    return {"study": STUDY, "phase": phase, "job_id": job, "stage_sha256": env("STAGE_SHA256"),
            "protocol_sha256": env("PROSPECT_SHA256"), "original_grade_sha256": GRADE_SHA,
            "original_geometry_seal_sha256": SEAL_SHA, "roster_sha256": stats.commitment(roster),
            "held_role_opened": False, "gradient_recomputed": False}


def write_fit(root, phase_job, roster, seed, old_score, rows):
    check_scalars(rows, roster)
    common = {**header("secant", phase_job, roster), "seed": seed, "old_score_receipt": asdict(old_score),
              "articles": 16, "ticks": list(TICKS), "arms": list(ARMS),
              "stock_word_anchors_exact": True, "unit_endpoint_tensors_exact": True,
              "unit_archived_score_means_exact": True, "individual_scores_exported": False}
    target = root/f"secant-{seed}"
    require(not os.path.lexists(target), "secant fit output must be newly issued")
    with TemporaryDirectory(dir=root, prefix=".secant-") as scratch:
        pending = Path(scratch)/"signed"
        pending.mkdir(mode=0o700)
        tape_pin = base._write(pending/PRIVATE_TAPE, {**common, "rows": rows})
        base._write(pending/"execution.safe.json", {**common, "tape_sha256": tape_pin})
        os.rename(pending, target)
    return target/"execution.safe.json"


def read_fit(root, receipt, roster, old_score):
    folder = base._dir(root/f"secant-{receipt.seed}")
    execution = base._read(folder/"execution.safe.json", receipt.execution_sha256)
    tape = base._read(folder/PRIVATE_TAPE, receipt.tape_sha256)
    expected = {**header("secant", receipt.job_id, roster), "seed": receipt.seed,
                "old_score_receipt": asdict(old_score), "articles": 16, "ticks": list(TICKS), "arms": list(ARMS),
                "stock_word_anchors_exact": True, "unit_endpoint_tensors_exact": True,
                "unit_archived_score_means_exact": True, "individual_scores_exported": False}
    require(execution == {**expected, "tape_sha256": receipt.tape_sha256} and
            tape == {**expected, "rows": tape["rows"]}, "secant fit changed original custody or authorized scope")
    return tape["rows"]


def phase_gpu(args, context, material, _unused):
    require(args.seed in stats.SEEDS and args.state is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "only the fixed three original engineering fits can run")
    output, replay_results, metric_results, parent_pin, parent_proto = roots()
    cases, roster = parent.registered_roster(args, context, material)
    meta = replay.authority(args, context, material, parent_pin, parent_proto, args.seed)
    old_score = old_authorization(replay_results, meta, roster)[args.seed]
    rows, score, frozen = fit_geometry(replay_results, meta, roster, cases, args.seed, old_score)
    old_meta = parent.metadata(args, context, material, parent_pin, parent_proto, args.seed)
    original_bound = base.read_for_score(metric_results, seal_job_id=original.PARENT_PHYSICAL_JOB,
                                        seal_sha256=original.PARENT_PHYSICAL_SHA, roster=roster,
                                        seed=args.seed, metadata=old_meta)
    with ancestor.frozen_recipient(args, context) as runtime:
        measured = perform(runtime, cases, original_bound, rows, score, frozen)
    return write_fit(output, args.job_id, roster, args.seed, old_score, measured)


def phase_cpu(args, context, material, _unused):
    require(args.seed is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "only the original fixed source role can be reduced")
    output, replay_results, _, parent_pin, parent_proto = roots()
    _, roster = parent.registered_roster(args, context, material)
    meta = replay.authority(args, context, material, parent_pin, parent_proto, stats.SEEDS[0])
    old = old_authorization(replay_results, meta, roster)
    new = base._fit_receipts(parent.receipts(args.state), excluded_jobs=(args.job_id, GRADE_JOB, SEAL_JOB,
                                                                         *(fit.job_id for fit in old.values())))
    rows = {seed: read_fit(output, new[seed], roster, old[seed]) for seed in stats.SEEDS}
    result = {**header("aggregate", args.job_id, roster),
              "secant_seed_jobs": {str(seed): asdict(new[seed]) for seed in stats.SEEDS},
              "analysis": reduce_complete(roster, rows), "individual_scores_exported": False,
              "scoring_authorized_for_fresh_role": False}
    path = output/f"secant-aggregate-{args.job_id}.safe.json"
    base._write(path, result)
    return path


def main():
    with patch.object(parent.previous, "score_seed", phase_gpu), patch.object(parent.previous, "grade", phase_cpu):
        parent.previous.main()


if __name__ == "__main__":
    main()
