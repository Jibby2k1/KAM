"""Run exact held-closed edit replay from immutable captured native words."""

from functools import partial
import os
from pathlib import Path
from unittest.mock import patch

import torch

import reader_metric_custody as base
import reader_metric_native as metric
import reader_metric_statistics as stats
import run_reader_metric as parent
import run_recipient_age as ancestor
import run_value_direction as inherited
from value_direction_exact_tape import load_tape, write_tape
import value_replay_custody as custody

ENV = "KAM_NQ_VALUE_REPLAY_"
require = inherited.require


def env(key):
    return os.environ[ENV + key]


def authority(args, context, material, legacy_pin, legacy_protocol, seed):
    meta = inherited.identity(args, context, material, legacy_pin, legacy_protocol, seed)
    return {**meta, "study": custody.STUDY, "stage_sha256": env("STAGE_SHA256"),
            "protocol_sha256": env("AMENDMENT_SHA256"), "original_direction_protocol_sha256": inherited.env("PROSPECT_SHA256"),
            "original_direction_stage_sha256": inherited.env("STAGE_SHA256"),
            "issued_single_capture": True}


def roots():
    stage, results = Path(env("STAGE")), Path(env("OUTPUT"))
    legacy, original, age, parent_pin, protocol = inherited.paths()
    for path in (stage, results):
        inherited.native.owner_dir(path)
    require(results not in (legacy, original, age), "new frozen-word custody must use an independent root")
    inherited.native.signed(stage / "SOURCE.sha256", env("STAGE_SHA256"), bytes_out=False)
    inherited.native.signed(stage / "AMENDMENT.md", env("AMENDMENT_SHA256"), bytes_out=False)
    return results, original, age, parent_pin, protocol


def positions(case):
    rows = {bank: tuple(metric.source_rows(case, bank)) for bank in stats.BANKS}
    return {bank: len(value) for bank, value in rows.items()}, {bank: stats.commitment(value) for bank, value in rows.items()}


def model_context(*, runtime, cases, old, captured, matrix, original_bound):
    physical, cache = parent.physical_rows(*runtime, cases, old, captured, matrix, True)
    base.verify_physical_replay(original_bound, physical)
    expected = original_bound.admission["admitted_ids"][inherited.DOSE]
    require(tuple(cache) == tuple(expected) and len(cache) == 16
            and len(original_bound.admission["admitted_ids"]["high"]) == 16, "original complete low/high source role changed")
    return physical, cache


def capture_words(runtime, physical, cache, donors, matrix, seed):
    model, stack, mixed = runtime
    basis = metric.up_basis(matrix)
    rows, records = [], []
    with metric.frozen_shadow(model) as shadow:
        for article, (i, case, stock, plan) in cache.items():
            state = metric.prefix_states(model, stack, mixed, case, i)
            require(metric.full_context_commitments(state) == physical[i]["word_commitments"]["full_native_context"],
                    "captured source context differs from the exact parent")
            row, design = inherited.make_design(donors[i], state, stock, plan, case, i, shadow, basis, seed)
            bank_rows, bank_pin = positions(case)
            stock_pin = {host: ancestor.word_commitment(shadow.score_native_state(boundary).cpu())
                         for host, boundary in state.items()}
            rows.append({**row, "bank_rows": bank_rows, "position_sha256": bank_pin, "shadow_stock_sha256": stock_pin})
            if row["passed"]:
                records.append({"id": article, "gradients": design[0], "endpoints": design[2]})
            del state, design
    return rows, (basis, records) if len(records) == len(cache) else None


def check_basis_matrix(basis, matrix):
    wanted = matrix.double()
    projected = basis @ (basis.T @ wanted)
    require(basis.shape == wanted.shape and basis.shape[1] == 64
            and torch.linalg.vector_norm(wanted - projected) <= 2e-11 * torch.linalg.vector_norm(wanted),
            "frozen FP64 basis does not span the exact represented write matrix")


def row_positions_cache(cache, rows):
    require(tuple(cache) == tuple(row["id"] for row in rows), "frozen user rows changed before preflight")
    for row, (_, (_, case, _, _)) in zip(rows, cache.items(), strict=True):
        sizes, pin = positions(case)
        require(row["passed"] and row["bank_rows"] == sizes and row["position_sha256"] == pin,
                "source-bank membership or ordinal positions changed")
    return {row["id"]: row["bank_rows"] for row in rows}


def score_words(runtime, physical, cache, matrix, rows, basis, stored):
    model, stack, mixed = runtime
    check_basis_matrix(basis, matrix)
    require(tuple(cache) == tuple(stored), "the whole protected tensor roster must authenticate before scoring")
    ordered = sorted(cache, key=lambda article: (cache[article][1].width, cache[article][0]))
    canaries = {ordered[0], ordered[-1]}
    validated, scores = [], []
    with metric.frozen_shadow(model) as shadow:
        # Entire-roster context, bank and stock validation precedes any edited model outcome.
        for row, (article, (i, case, stock, plan)) in zip(rows, cache.items(), strict=True):
            state = metric.prefix_states(model, stack, mixed, case, i)
            require(metric.full_context_commitments(state) == physical[i]["word_commitments"]["full_native_context"]
                    and row["target_rms"] == plan.targets[inherited.DOSE],
                    "protected analysis did not replay the source context and dose")
            raw = {host: shadow.score_native_state(boundary).cpu() for host, boundary in state.items()}
            require({host: ancestor.word_commitment(words) for host, words in raw.items()} == row["shadow_stock_sha256"],
                    "stock FP32 readout words differ from those at covector capture")
            stock_score = {host: metric.score_mean(words, len(case.row["target"])) for host, words in raw.items()}
            endpoints = stored[article]["endpoints"]
            exact_base = {new: {bank: endpoints[bank][new] for bank in stats.BANKS}
                          for new in ("natural_x", "learned_u")}
            require(all(ancestor.word_commitment(exact_base[new]) ==
                        ancestor.word_commitment(plan.doses[inherited.DOSE].endpoints[arm])
                        for new, arm in (("natural_x", "X"), ("learned_u", "U"))),
                    "the sealed endpoints changed the original native control words")
            validated.append((article, state, stock, plan, case,
                              (stored[article]["gradients"], stock_score, endpoints, row["geometry"])))
        for article, state, stock, plan, case, design in validated:
            if article in canaries:
                inherited.active_canary(model, stack, mixed, state, case, design)
            scores.append(inherited.score_design(model, stack, mixed, state, stock, plan, case, shadow, basis, design))
    return scores


def phase_gpu(args, context, material, _ignored):
    require(args.seed in stats.SEEDS and args.state is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "wrong replay worker phase or seed")
    results, parent_root, age, parent_pin, protocol = roots()
    seed, mode = args.seed, inherited.env("PHASE")
    require(mode in ("geometry", "score"), "unexpected frozen replay GPU mode")
    cases, roster = parent.registered_roster(args, context, material)
    original_meta = parent.metadata(args, context, material, parent_pin, protocol, seed)
    original_bound = base.read_for_score(parent_root, seal_job_id=inherited.PARENT_PHYSICAL_JOB,
                                         seal_sha256=inherited.PARENT_PHYSICAL_SHA,
                                         roster=roster, seed=seed, metadata=original_meta)
    meta = authority(args, context, material, parent_pin, protocol, seed)
    if mode == "score":
        seal_pin = inherited.env("SEAL_SHA256")
        jobs, frozen = custody.open_seal(results, inherited.env("SEAL_JOB"), seal_pin, meta, roster)
        source_job = jobs[seed]
        rows, aux, folder = custody.read_fit(results, "geometry", source_job, roster, meta)
        require(aux == frozen[str(seed)], "score preflight differs from the CPU-sealed tape")
        by_article = {case.row["id"]: case for case in cases}
        bank_sizes = {row["id"]: positions(by_article[row["id"]])[0] for row in rows}
        basis, exact = load_tape(folder / custody.TENSOR_TAPE, seed=seed, job_id=source_job.job_id,
                                 expected_sha256=aux["tensor_tape_sha256"], expected_bytes=aux["tensor_tape_bytes"],
                                 expected_basis_sha256=aux["basis_words_sha256"], geometry_tape_sha256=source_job.tape_sha256,
                                 fit_authority_sha256=base._sha(base.canonical_json(meta)),
                                 geometry_rows=custody.split_geometry(rows)[0], bank_rows=bank_sizes,
                                 word_commitment=ancestor.word_commitment)
    old = metric.old_physical_rows(args, age, parent.OLD_PHYSICAL_JOB, parent.OLD_PHYSICAL_SHA)
    donors, matrix = metric.capture_donors(args, context, material, cases)
    with ancestor.frozen_recipient(args, context) as runtime:
        physical, cache = model_context(runtime=runtime, cases=cases, old=old, captured=donors,
                                        matrix=matrix, original_bound=original_bound)
        if mode == "geometry":
            measured, designs = capture_words(runtime, physical, cache, donors, matrix, seed)
        else:
            require(row_positions_cache(cache, rows) == bank_sizes, "exact source positions changed before native score")
            scores = score_words(runtime, physical, cache, matrix, rows, basis, exact)
    if mode == "geometry":
        writer = partial(write_exact_words, seed=seed, job=args.job_id)
        return custody.write_fit(results, mode, args.job_id, roster, meta, measured, None,
                                 tensor_writer=writer, designs=designs)
    return custody.write_fit(results, mode, args.job_id, roster, meta, scores, seal_pin,
                             tensor_source=aux["tensor_tape_sha256"])


def write_exact_words(path, json_digest, fit_digest, rows, designs, *, seed, job):
    basis, records = designs
    bank_sizes = {row["id"]: row["bank_rows"] for row in rows}
    return write_tape(path, seed=seed, job_id=job, geometry_tape_sha256=json_digest,
                      fit_authority_sha256=fit_digest, basis=basis, records=records,
                      geometry_rows=custody.split_geometry(rows)[0],
                      bank_rows=bank_sizes, word_commitment=ancestor.word_commitment)


def phase_cpu(args, context, material, _ignored):
    require(args.seed is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "wrong replay CPU mode")
    out, _, _, parent_pin, protocol = roots()
    _, roster = parent.registered_roster(args, context, material)
    identity = {seed: authority(args, context, material, parent_pin, protocol, seed) for seed in stats.SEEDS}
    receipts = parent.receipts(args.state)
    mode = inherited.env("PHASE")
    if mode == "seal":
        return custody.write_seal(out, args.job_id, roster, identity, receipts)
    require(mode == "grade", "unexpected replay CPU mode")
    return custody.write_grade(out, args.job_id, roster, identity, receipts,
                               inherited.env("SEAL_JOB"), inherited.env("SEAL_SHA256"))


def main():
    with patch.object(parent.previous, "score_seed", phase_gpu), patch.object(parent.previous, "grade", phase_cpu):
        parent.previous.main()


if __name__ == "__main__":
    main()
