"""Owner-only interventions at the registered untouched Llama boundary."""

import os
from pathlib import Path
from unittest.mock import patch

import torch

from age_dose_planner import NORM_TOLERANCE
from frozen_suffix import edit_rows, native_words, same_words
import reader_metric_native as metric
from reader_metric_physical import decompose_cell, represented_components
import run_reader_metric as parent
import run_recipient_age as ancestor
from value_direction_custody import open_seal, read_fit, write_fit, write_grade, write_seal
from value_rays import ARMS, direction_summary, plan_endpoints, shared_rays

STUDY = "kam-nq-value-direction-engineering-v1"
PARENT_PHYSICAL_JOB = "54240954"
PARENT_PHYSICAL_SHA = "a6adf7610d371c46619edec4f70585801f272a94684c181835df3168787b82ca"
PARENT_RESULT_JOB = "54243555"
PARENT_RESULT_SHA = "7445a8097daac9111eaf0bc39d3b10e7d68e5e90e1a518e1ed3808384ac3a654"
DOSE = "low"
ENV = "KAM_NQ_VALUE_DIRECTION_"
native, require = parent.native, parent.require
HOSTS, BANKS, SEEDS = metric.HOSTS, metric.GROUPS, parent.previous.SEEDS


def env(name):
    return os.environ[f"{ENV}{name}"]


def paths():
    stage, output = (Path(env(key)) for key in ("STAGE", "OUTPUT"))
    native.owner_dir(stage)
    native.owner_dir(output)
    native.signed(stage / "SOURCE.sha256", env("STAGE_SHA256"), bytes_out=False)
    native.signed(stage / "PROSPECT.md", env("PROSPECT_SHA256"), bytes_out=False)
    parent_results, age, parent_stage, parent_prospect = parent.roots()
    require(output != parent_results and output != age, "owner outputs need distinct roots")
    old = parent.custody._read(parent_results / f"reader-metric-{PARENT_RESULT_JOB}.safe.json", PARENT_RESULT_SHA)
    require(old["job_id"] == PARENT_RESULT_JOB and old["physical_seal_sha256"] == PARENT_PHYSICAL_SHA
            and old["held_role_opened"] is False and old["individual_scores_exported"] is False,
            "wrong historical reader result")
    return output, parent_results, age, parent_stage, parent_prospect


def identity(args, context, material, parent_stage, parent_prospect, seed):
    authority = parent.metadata(args, context, material, parent_stage, parent_prospect, seed)
    return {**authority, "study": STUDY, "protocol_sha256": env("PROSPECT_SHA256"),
            "stage_sha256": env("STAGE_SHA256"), "parent_stage_sha256": parent_stage,
            "parent_protocol_sha256": parent_prospect, "parent_physical_sha256": PARENT_PHYSICAL_SHA,
            "parent_safe_result_sha256": PARENT_RESULT_SHA}


def donor_difference(capture, name, bank):
    by_host = capture[0 if name == "X" else 1][bank]
    return by_host[HOSTS[1]].double() - by_host[HOSTS[0]].double()


def make_design(donors, states, stock, plan, case, index, shadow, basis, seed):
    positions = {bank: metric.source_rows(case, bank) for bank in BANKS}
    gradients, shadow_stock = {}, {}
    for host, state in states.items():
        words, gains = shadow.gradients(state, positions)
        require(same_words(words, shadow.score_native_state(state)), "frozen differentiable stock did not replay")
        shadow_stock[host] = metric.score_mean(words, len(case.row["target"]))
        gradients[host] = {bank: gains[bank].detach().cpu() for bank in BANKS}

    directions, edits, checks, reasons, radii = {}, {}, {}, set(), []
    target = plan.targets[DOSE]
    for number, bank in enumerate(BANKS):
        g_by_host = {host: gradients[host][bank] for host in HOSTS}
        rays = shared_rays(basis, g_by_host, donor_difference(donors, "X", bank),
                           donor_difference(donors, "U", bank), seed * 64 + index * 2 + number)
        directions[bank] = direction_summary(rays, basis, target)
        old = {name: plan.doses[DOSE].endpoints[arm][bank]
               for name, arm in (("natural_x", "X"), ("learned_u", "U"))}
        edits[bank], checks[bank], failures, achieved = plan_endpoints(
            rays, basis, stock[bank], old, target, high=False)
        reasons.update(failures)
        radii.extend(achieved)
    if len(radii) != len(ARMS) * len(BANKS) * len(HOSTS) * 2 or (max(radii) - min(radii)) > NORM_TOLERANCE * target:
        reasons.add("all_banks_common_dose_mismatch")
    words = ancestor.word_commitment
    physical = {
        "id": case.row["id"], "width": case.row["prompt_width"], "passed": not reasons,
        "reason_codes": sorted(reasons), "target_rms": target, "geometry": directions,
        "audit": checks, "gradient_words": words(gradients),
        "endpoint_words": words(edits) if not reasons else {},
    }
    return physical, (gradients, shadow_stock, edits, directions)


def leakage(stock, words, gradient, basis):
    odd, _ = represented_components(stock, words["plus"], words["minus"])
    grad = gradient.double()
    inside = (odd @ basis) @ basis.T
    outside = odd - inside
    grad_outside = grad - (grad @ basis) @ basis.T
    return {
        "inside_signed_vjp": float((grad * inside).sum()),
        "outside_signed_vjp": float((grad * outside).sum()),
        "outside_bound": float(torch.linalg.vector_norm(grad_outside) * torch.linalg.vector_norm(outside)),
    }


def active_canary(model, stack, mixed, states, case, design):
    """Reenter the actual native model at its cut with a new represented oracle endpoint."""
    host = HOSTS[0]
    state = states[host]
    endpoint = design[2]["W"]["oracle_span"][host]["plus"]
    edited = edit_rows(state.stock, metric.source_rows(case, "W"), endpoint)
    calls = 0

    def replace_output(_module, _args, output):
        nonlocal calls
        require(calls == 0 and type(output) is torch.Tensor and same_words(output, state.stock),
                "direct native canary source words changed")
        calls += 1
        return edited

    hook = model.model.layers[metric.CUT - 1].register_forward_hook(replace_output)
    try:
        result = metric.common.answer_likelihood(model, stack, case.row["views"][host],
                                                case.row["target"], mixed)
    finally:
        hook.remove()
    require(calls == 1 and same_words(result.words, native_words(model, mixed, metric.CUT, state, edited)),
            "an active oracle endpoint disagrees when replayed through the native cut")


def score_design(model, stack, mixed, states, stock, original, case, shadow, basis, design):
    gradients, shadow_stock, endpoints, geometry = design
    target = case.row["target"]
    controls = {name: {bank: {} for bank in BANKS} for name in ("full", "matched_high")}
    arms = {arm: {bank: {} for bank in BANKS} for arm in ARMS}
    positions = {bank: metric.source_rows(case, bank) for bank in BANKS}
    for index, host in enumerate(HOSTS):
        state = states[host]
        native_words_stock = native_words(model, mixed, metric.CUT, state)
        direct = metric.common.answer_likelihood(model, stack, case.row["views"][host], target, mixed)
        require(same_words(native_words_stock, direct.words), "native reentry changed the stock target words")
        native_stock = metric.score_mean(native_words_stock, len(target))
        for bank, loc in positions.items():
            source = stock[bank][host]
            copy = edit_rows(state.stock, loc, source)
            require(same_words(copy, state.stock) and same_words(native_words(model, mixed, metric.CUT, state, copy),
                                                                  native_words_stock),
                    "untouched native stock self-copy differs")
            upward = "plus" if index == 0 else "minus"
            for name, edit in (("full", original.full_control[bank][host]),
                               ("matched_high", original.doses["high"].endpoints["B"][bank][host][upward])):
                patched = edit_rows(state.stock, loc, edit)
                logp = metric.score_mean(native_words(model, mixed, metric.CUT, state, patched), len(target))
                controls[name][bank][host] = logp - native_stock
            for arm in ARMS:
                words = endpoints[bank][arm][host]
                raw, lifted = {"stock": native_stock}, {"stock": shadow_stock[host]}
                for sign, endpoint in words.items():
                    issued = edit_rows(state.stock, loc, endpoint)
                    raw[sign] = metric.score_mean(native_words(model, mixed, metric.CUT, state, issued), len(target))
                    lifted[sign] = metric.score_mean(shadow.score_native_state(state, issued), len(target))
                gradient = gradients[host][bank]
                measured = decompose_cell(source, words["plus"], words["minus"], gradient, raw, lifted)
                arms[arm][bank][host] = {**measured, **leakage(source, words, gradient, basis)}
    return {"id": case.row["id"], "width": case.row["prompt_width"], "arms": arms,
            "geometry": geometry, "controls": controls}


def execute_native(runtime, cases, capture, matrix, originals, original_bound, seed, sealed_rows):
    model, stack, mixed = runtime
    original_rows, cache = parent.physical_rows(*runtime, cases, originals, capture, matrix, True)
    parent.custody.verify_physical_replay(original_bound, original_rows)
    require(all(len(original_bound.admission["admitted_ids"][dose]) == 16 for dose in ("high", "low")),
            "the parent's complete engineering roster changed")
    basis = metric.up_basis(matrix)
    expected = original_bound.admission["admitted_ids"][DOSE]
    require(tuple(cache) == tuple(expected), "original native item order changed")
    qualification, scored = [], []
    ordered_width = sorted(expected, key=lambda article: (cache[article][1].width, cache[article][0]))
    canaries = {ordered_width[0], ordered_width[-1]}
    with metric.frozen_shadow(model) as shadow:
        for article in expected:
            index, case, stock, plan = cache[article]
            states = metric.prefix_states(model, stack, mixed, case, index)
            require(metric.full_context_commitments(states) == original_rows[index]["word_commitments"]["full_native_context"],
                    "frozen boundary context changed across scoring passes")
            row, design = make_design(capture[index], states, stock, plan, case, index, shadow, basis, seed)
            qualification.append(row)
            if sealed_rows is not None:
                require(parent.custody.canonical_json(row) == parent.custody.canonical_json(sealed_rows[index])
                        and row["passed"], "new ray words, covectors or endpoint geometry failed exact replay")
                if article in canaries:
                    active_canary(model, stack, mixed, states, case, design)
                scored.append(score_design(model, stack, mixed, states, stock, plan, case, shadow, basis, design))
            del states, design
    return qualification, scored


def gpu_phase(args, context, material, _unused):
    require(args.seed in SEEDS and args.state is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "unexpected frozen value-direction GPU role")
    output, original, age, parent_stage, parent_prospect = paths()
    seed, mode = args.seed, env("PHASE")
    require(mode in ("geometry", "score"), "unexpected GPU phase")
    cases, roster = parent.registered_roster(args, context, material)
    parent_meta = parent.metadata(args, context, material, parent_stage, parent_prospect, seed)
    original_bound = parent.custody.read_for_score(original, seal_job_id=PARENT_PHYSICAL_JOB,
                                                   seal_sha256=PARENT_PHYSICAL_SHA, roster=roster, seed=seed, metadata=parent_meta)
    meta = identity(args, context, material, parent_stage, parent_prospect, seed)
    stored, pin = None, None
    if mode == "score":
        pin = env("SEAL_SHA256")
        sealed = open_seal(output, env("SEAL_JOB"), pin, meta)
        entry = sealed["geometry_seed_jobs"][str(seed)]
        stored = read_fit(output, "geometry", entry, roster, meta)
    original_size = metric.old_physical_rows(args, age, parent.OLD_PHYSICAL_JOB, parent.OLD_PHYSICAL_SHA)
    capture, matrix = metric.capture_donors(args, context, material, cases)
    with ancestor.frozen_recipient(args, context) as runtime:
        new, scored = execute_native(runtime, cases, capture, matrix, original_size, original_bound, seed, stored)
    return write_fit(output, mode, args.job_id, roster, meta, new if mode == "geometry" else scored, pin)


def cpu_phase(args, context, material, _unused):
    require(args.seed is None and args.dose_stage_sha256 == ancestor.geometry.BEHAVIOR_STAGE,
            "unexpected frozen value-direction CPU role")
    output, _, _, parent_stage, parent_prospect = paths()
    _, roster = parent.registered_roster(args, context, material)
    by_seed = {seed: identity(args, context, material, parent_stage, parent_prospect, seed) for seed in SEEDS}
    items = parent.receipts(args.state)
    mode = env("PHASE")
    if mode == "seal":
        return write_seal(output, args.job_id, roster, by_seed, items)
    require(mode == "grade", "unexpected CPU phase")
    return write_grade(output, args.job_id, roster, by_seed, items, env("SEAL_JOB"), env("SEAL_SHA256"))


def main():
    with patch.object(parent.previous, "score_seed", gpu_phase), patch.object(parent.previous, "grade", cpu_phase):
        parent.previous.main()


if __name__ == "__main__":
    main()
