"""Owner-local observations at the registered frozen reader cut."""

import math
from contextlib import contextmanager

import torch

import common_recipient_case as common
import run_recipient_age as ancestor
from frozen_suffix import FrozenShadow, edit_rows, native_words, same_words, take_boundary
from reader_metric_physical import decompose_cell, plan_article_fit, represented_components


native, require = ancestor.native, ancestor.require
BANDS = ancestor.BANDS
GROUPS, HOSTS = common.GROUPS, common.HOSTS
CUT = common.BLOCK + 1
AGE, SILU, LINEAR = 256, "top4-silu", "top4-linear"


def source_rows(case, group):
    return case.positions.within(group)[0]


def old_physical_rows(args, owner_root, job, digest):
    safe = native.read_json(owner_root / f"physical-grade-{job}.safe.json", digest, private=True)
    require(safe["job_id"] == job and safe["stage_sha256"] == "0f399155990d0bceeacad524fa4873deb6fcb4c0b5fba86412f2e8dba4ec3920"
            and safe["held_role_opened"] is safe["scores_opened"] is False and safe["articles_considered"] == 16,
            "the matched-size authority differs")
    record = safe["seed_jobs"][str(args.seed)]
    owner = owner_root / f"physical-{args.seed}"
    native.owner_dir(owner)
    tape = native.read_json(owner / "geometry.private.json", record["tape_sha256"], private=True)
    require(tape["phase"] == "physical" and tape["job_id"] == record["job_id"] and tape["seed"] == args.seed
            and tape["stage_sha256"] == safe["stage_sha256"] and tape["held_role_opened"] is False,
            "wrong original physical receipt for the native high target")
    return tape["rows"]


def capture_donors(args, context, material, cases):
    old = ancestor.geometry.frozen
    prepared = [old.project_engineering_case(case, material, ordinal=i) for i, case in enumerate(cases)]
    fitted_x, fitted_u, linear_u, response_space = [], [], [], None
    for arm in (SILU, LINEAR):
        with ancestor.base.previous.native_model(args, context, (args.seed, arm, AGE)) as runtime:
            for item in prepared:
                endpoints, preadd = ancestor.geometry.capture_with_preadd(runtime, item)
                require(endpoints.checks["edited_forwards"] == endpoints.checks["answer_head_calls"] == 0
                        and endpoints.checks["downstream_blocks_executed"] == 0
                        and endpoints.checks["same_host_diagonals_bitwise"] is True, "fitted donor capture must remain answer-blind")
                up = {group: {host: preadd[group][host]["u"] for host in HOSTS} for group in GROUPS}
                if arm == SILU:
                    fitted_u.append(up)
                    fitted_x.append({group: {host: preadd[group][host]["x"] for host in HOSTS} for group in GROUPS})
                    require(up["W"][HOSTS[0]].dtype == torch.bfloat16, "subspace audit requires a BF16 native up output")
                else:
                    linear_u.append(up)
            if arm == SILU:
                _, stack, _ = runtime
                require(ancestor.native.LAYERS[1] + 1 == CUT, "the donor output projection must be at the original cut")
                response_space = stack.modules[1].up.weight.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        del runtime
    require(response_space is not None and torch.isfinite(response_space).all(), "missing bound adapter output matrix")
    return list(zip(fitted_x, fitted_u, linear_u, strict=True)), response_space


def matched_plan(stock, donors, previous):
    x, u, linear = donors
    old = previous["donor_words_sha256"]
    words = ancestor.word_commitment
    require(words(stock) == previous["stock_words_sha256"] and words(u) == old[SILU][str(AGE)]
            and words(linear) == old[LINEAR][str(AGE)], "donor or receiver words differ from the previous geometry")
    plan = plan_article_fit(stock, x, u, linear, expected_high=previous["targets"]["high"])
    require(words(plan.full_control) == previous["full_control_words_sha256"], "the full residual control changed")
    high = plan.doses["high"]
    if high.passed and previous["high_control_words_sha256"]:
        control = {name: {host: high.endpoints["B"][name][host]["plus" if index == 0 else "minus"]
                          for index, host in enumerate(HOSTS)} for name in GROUPS}
        require(words(control) == previous["high_control_words_sha256"], "the previous matched-size native control changed")
    return plan


def prefix_states(model, stack, mixed, case, ordinal, *, device="cuda"):
    common._check_case(case, ordinal, False)
    common._require_module_free(stack)
    result = {host: take_boundary(model, stack, mixed, case.row["views"][host], case.row["target"],
                                  first_suffix=CUT, device=device) for host in HOSTS}
    common._require_module_free(stack)
    return result


def passive_banks(states, case):
    stock = {name: {} for name in GROUPS}
    for name in GROUPS:
        locations = source_rows(case, name)
        for host in HOSTS:
            stock[name][host] = states[host].stock[0, locations, :].detach().cpu()
    return stock


def full_context_commitments(states):
    words = ancestor.word_commitment
    return {host: {"hidden": words(boundary.stock.cpu()),
                   "cos": words(boundary.kwargs["position_embeddings"][0].cpu()),
                   "sin": words(boundary.kwargs["position_embeddings"][1].cpu())}
            for host, boundary in states.items()}


def describe_plan(case, states, stock, donors, subspace, plan):
    x, u, linear = donors
    hash_words = ancestor.word_commitment
    state_commitments = full_context_commitments(states)
    return {
        "id": case.row["id"], "width": case.row["prompt_width"], "admission": plan.admission(),
        "targets": plan.targets,
        "geometry": {dose: result.geometry for dose, result in plan.doses.items()},
        "reason_codes": {dose: list(result.reason_codes) for dose, result in plan.doses.items()},
        "word_commitments": {"full_native_context": state_commitments,
                             "stocks": hash_words(stock), "fitted_x": hash_words(x),
                             "fitted_u": hash_words(u), "linear_u": hash_words(linear),
                             "up_matrix": hash_words(subspace), "base_full": hash_words(plan.full_control),
                             "issued": {dose: hash_words(result.endpoints) for dose, result in plan.doses.items()}},
    }


def up_basis(represented):
    require(represented.ndim == 2 and represented.dtype == torch.bfloat16 and represented.device.type == "cpu",
            "the trained up-projection must be bound before the gold oracle")
    left, singular, _ = torch.linalg.svd(represented.double(), full_matrices=False)
    threshold = max(represented.shape) * torch.finfo(torch.float64).eps * singular[0]
    columns = left[:, singular > threshold]
    require(columns.shape[1] > 0 and torch.isfinite(columns).all(), "entire represented up-projection collapsed")
    return columns


def subspace_row(vjp, plan, stock, basis, bank, host, dose):
    grad = vjp.double()
    projection = (grad @ basis) @ basis.T
    endpoints = plan.doses[dose].endpoints["U"][bank][host]
    odd, _ = represented_components(stock, endpoints["plus"], endpoints["minus"])
    parallel = (odd @ basis) @ basis.T
    ideal_gain = torch.linalg.vector_norm(projection).item()
    all_gain = torch.linalg.vector_norm(grad).item()
    within = float((projection * parallel).sum())
    outside = float(((grad - projection) * (odd - parallel)).sum())
    issued = float((grad * odd).sum())
    require(math.isclose(within + outside, issued, rel_tol=1e-10, abs_tol=1e-12),
            "the rowwise projection and rounding complement must reconstruct the entire VJP")
    odd_rms = torch.linalg.vector_norm(odd).item()
    require(odd_rms > 0., "the admitted host needs a nonzero odd move")
    return {
        "full_oracle_norm": all_gain, "output_subspace_oracle_norm": ideal_gain,
        "capacity_ratio": ideal_gain / all_gain if all_gain else None,
        "issued_off_subspace_fraction": torch.linalg.vector_norm(odd - parallel).item() / odd_rms,
        "in_subspace_signed_vjp": within, "off_subspace_signed_vjp": outside,
        "entire_issued_signed_vjp": issued,
    }


def score_mean(words, size):
    require(words.shape == (size,) and torch.isfinite(words).all() and bool((words <= 0.).all()),
            "the teacher-forced words must match the predeclared target geometry")
    return float(words.detach().double().mean())


@contextmanager
def frozen_shadow(model):
    shadow = FrozenShadow(model, CUT)
    try:
        yield shadow
    finally:
        shadow.verify_frozen()



def validate_article_canary(model, stack, mixed, shadow, case, states, stock, plan):
    """Certify stock, one active native ray and two scaled local slopes at each host."""
    target = case.row["target"]
    positions = {group: source_rows(case, group) for group in GROUPS}
    for host in HOSTS:
        state = states[host]
        prompt = case.row["views"][host]
        direct = common.answer_likelihood(model, stack, prompt, target, mixed)
        resumed = native_words(model, mixed, CUT, state)
        require(same_words(resumed, direct.words), "native resumed target likelihood words changed")
        shadow_words, gradients = shadow.gradients(state, positions)
        require(same_words(shadow_words, shadow.score_native_state(state)),
                "stock FP32 inference and the differentiable suffix do not replay exactly")
        longer = target if len(target) > 1 else target * 2
        different = [(1 if token == 0 else 0) for token in longer[:-1]] + longer[-1:]
        before = take_boundary(model, stack, mixed, prompt, longer, first_suffix=CUT)
        after = take_boundary(model, stack, mixed, prompt, different, first_suffix=CUT)
        require(all(same_words(before.stock[:, loc, :], after.stock[:, loc, :]) for loc in positions.values()),
                "future teacher-forced tokens changed the frozen evidence rows")

        for group in GROUPS:
            host_stock = stock[group][host]
            loc = positions[group]
            self_copy = edit_rows(state.stock, loc, host_stock)
            require(same_words(self_copy, state.stock) and same_words(native_words(model, mixed, CUT, state, self_copy), resumed),
                    "native source-bank self copy changed the full stock")

            bank = plan.doses["high"].endpoints["B"][group][host]
            direction, _ = represented_components(host_stock, bank["plus"], bank["minus"])
            pure, finite = shadow.central_difference(state, loc, direction, plan.targets["high"])
            expected = float((pure.double() * gradients[group].double()).sum())
            require(all(abs(v - expected) <= .001 + .10 * max(abs(v), abs(expected)) for v in finite),
                    "declared FP32 central difference does not certify the source oracle")

            issued = edit_rows(state.stock, loc, bank["plus"])
            block = model.model.layers[CUT - 1]
            calls = 0

            def patch_cut(_module, _args, output):
                nonlocal calls
                require(calls == 0 and type(output) is torch.Tensor and same_words(output, state.stock),
                        "the direct native cut and its issued words differ")
                calls += 1
                return issued

            handle = block.register_forward_hook(patch_cut)
            try:
                explicit = common.answer_likelihood(model, stack, prompt, target, mixed)
            finally:
                handle.remove()
            require(calls == 1 and same_words(explicit.words, native_words(model, mixed, CUT, state, issued)),
                    "the direct active native intervention and resumed native suffix differ")


def score_article(model, stack, mixed, shadow, case, states, stock, plan, basis, *, doses):
    target = case.row["target"]
    positions = {group: source_rows(case, group) for group in GROUPS}
    measurements = {dose: {arm: {grp: {} for grp in GROUPS} for arm in ("X", "U", "B")} for dose in doses}
    full = {group: {} for group in GROUPS}
    descriptive = {dose: {group: {} for group in GROUPS} for dose in doses}
    for host in HOSTS:
        state = states[host]
        direct = common.answer_likelihood(model, stack, case.row["views"][host], target, mixed)
        resumed = native_words(model, mixed, CUT, state)
        require(same_words(resumed, direct.words), "native resumed target likelihood words changed")
        orig = score_mean(resumed, len(target))
        shadow_words, gradients = shadow.gradients(state, positions)
        require(same_words(shadow_words, shadow.score_native_state(state)),
                "stock FP32 inference and the differentiable suffix do not replay exactly")
        reference = score_mean(shadow_words, len(target))
        for group in GROUPS:
            host_stock = stock[group][host]
            loc = positions[group]
            full_edit = edit_rows(state.stock, loc, plan.full_control[group][host])
            full[group][host] = score_mean(native_words(model, mixed, CUT, state, full_edit), len(target))
            for dose in doses:
                for arm in ("X", "U", "B"):
                    words = plan.doses[dose].endpoints[arm][group][host]
                    native_scores, shadow_scores = {"stock": orig}, {"stock": reference}
                    for sign in ("plus", "minus"):
                        issued = edit_rows(state.stock, loc, words[sign])
                        native_scores[sign] = score_mean(native_words(model, mixed, CUT, state, issued), len(target))
                        shadow_scores[sign] = score_mean(shadow.score_native_state(state, issued), len(target))
                    measurements[dose][arm][group][host] = decompose_cell(
                        host_stock, words["plus"], words["minus"], gradients[group], native_scores, shadow_scores)
                descriptive[dose][group][host] = subspace_row(
                    gradients[group], plan, host_stock, basis, group, host, dose
                )
    return {"id": case.row["id"], "doses": measurements, "full_control": full}, descriptive
