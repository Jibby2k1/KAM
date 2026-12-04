"""Descriptive direction and magnitude exchange between sealed covariance learners."""

from argparse import ArgumentParser
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

STUDY = "kam-clause-parameterization-gain-direction-v1"
PROTOCOL_SHA256 = "78652cacb0ae42274f7ae8619f407c4d9d22be0c799f596de56a12b2c4ebb9e8"
PARAMETERIZATION_RUNNER_SHA256 = "b861196d5edaf10cbbcc255367e7f649dec07956815c67dd3347b23664ae799d"
DEV_CHOICE_SHA256 = "165c096272efd6f4c0780191ee3476f4bcc36c50f7929dd7c89568decb5c8fe3"
MAIN_FIT_SHA256 = "517887967e5468bbd45e69494c3d127b4a5b267c8ee2927e1250c6cf5b365fde"
ORIGINAL_AGGREGATE_SHA256 = "7295fb3e5fc826b9a5d59fe42428e4fe0e354e2210506e1138f646c42c2d341b"
ARMS = ("full", "frozen_factors", "direct_matrix")
QUANTILES = (.10, .50, .90)
NATIVE_ATOL, NATIVE_RTOL = 1e-4, 2e-6


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, pin):
    body = path.read_bytes()
    require(sha(body) == pin, f"Pinned SHA-256 differs for {path.name}")
    return body


def load_parameterization(path):
    body = read_pinned(path, PARAMETERIZATION_RUNNER_SHA256)
    spec = importlib.util.spec_from_file_location("sealed_covariance_parameterization", path)
    require(spec is not None and spec.loader is not None, "Cannot import pinned parameterization study")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(body, str(path), "exec"), module.__dict__)
    return module


def effective_matrix(param, model):
    if isinstance(model, param.DirectMatrix):
        return model.matrix.double()
    return (model.left.double().T * model.out.double()) @ model.right.double()


def geometry(matrices, latent):
    norms = matrices.flatten(1).norm(dim=-1)
    require(bool(torch.isfinite(matrices).all() and torch.isfinite(norms).all()), "Nonfinite original bank norms")
    unit = matrices / torch.where(norms > 0, norms, 1.)[:, None, None]
    teacher = F.normalize(latent.double(), dim=-1)
    ground_truth = torch.outer(teacher[0], teacher[1])
    by_arm = {}
    for index, arm in enumerate(ARMS):
        has_direction = bool(norms[index] > 0)
        by_arm[arm] = {"frobenius_norm": float(norms[index]), "direction_defined": has_direction,
                       "signed_teacher_cosine": float((unit[index] * ground_truth).sum()) if has_direction else None,
                       "teacher_coefficient": float((matrices[index] * ground_truth).sum())}
    return unit, norms, by_arm


def family_interaction(direct_probe, panel):
    layouts = (panel.values, panel.relabeled_values())
    matrices = []
    dim = direct_probe.matrix.shape[0]
    for layout in layouts:
        require(torch.equal(layout[:, 0, :, :dim], layout[:, 1, :, :dim]), "Candidate A vectors changed")
        left = layout[:, 0, :, dim:].masked_fill(~panel.valid[:, :, None], 0.)
        right = layout[:, 1, :, dim:].masked_fill(~panel.valid[:, :, None], 0.)
        require(torch.equal(sorted_bag(left), sorted_bag(right)), "Candidate B vector marginals changed")
        matrices.append(direct_probe.difference(layout, panel.valid))
    result = torch.stack(matrices, dim=1)
    require(bool(torch.isfinite(result).all()), "Nonfinite source interaction")
    require(torch.allclose(result[:, 0], result[:, 1], rtol=2e-12, atol=1e-12),
            "Joint relabeling changed the reconstructed interaction")
    return result


def sorted_bag(rows):
    indices = torch.arange(rows.shape[1]).expand(rows.shape[0], -1)
    for coordinate in reversed(range(rows.shape[-1])):
        order = rows[:, :, coordinate].gather(1, indices).argsort(dim=1, stable=True)
        indices = indices.gather(1, order)
    return rows.gather(1, indices[:, :, None].expand_as(rows))


@torch.no_grad()
def native_words(parameterization, reference, model, panel):
    all_batches = []
    for start in range(0, len(panel.target), 128):
        chunk = panel.take(slice(start, start + 128))
        normal = parameterization.signed_margins(reference, model, chunk, chunk.values)
        mirrored = parameterization.signed_margins(reference, model, chunk, chunk.relabeled_values())
        all_batches.append(torch.stack((normal, mirrored), dim=-1).double())
    return torch.cat(all_batches)


def borrow_magnitudes(matrices, directions, norms):
    exchange = directions[:, None] * norms[None, :, None, None]
    # Preserve the exact original matrix arithmetic on the unmodified diagonal.
    own = torch.arange(len(matrices))
    exchange[own, own] = matrices
    return exchange


def summary(values):
    values = values.flatten()
    quantiles = torch.quantile(values, values.new_tensor(QUANTILES), interpolation="linear")
    return {"values": len(values), "mean": float(values.mean()), "rms": float(values.square().mean().sqrt()),
            "q10": float(quantiles[0]), "median": float(quantiles[1]), "q90": float(quantiles[2])}


def grade_margins(margins, *, raw_summary=True):
    strict = (margins > 0).all(dim=-1)
    ties = margins == 0
    score = {"families": len(strict), "strict_correct": int(strict.sum()), "any_layout_tie_families": int(ties.any(dim=1).sum()),
             "tied_layout_words": int(ties.sum())}
    if raw_summary:
        score["signed_raw_margin"] = summary(margins)
    return score


def native_parity(native, replay):
    match = (native > 0) == (replay > 0)
    strict = (native > 0).all(dim=-1) == (replay > 0).all(dim=-1)
    error = (native - replay).abs()
    allowance = NATIVE_ATOL + NATIVE_RTOL * torch.maximum(native.abs(), replay.abs())
    require(bool((error <= allowance).all()), "FP64 diagonal reconstruction exceeded the frozen native allowance")
    return {"matched_strict_families": int(strict.sum()), "families": len(strict),
            "all_strict_families_equal": bool(strict.all()), "matched_layout_decisions": int(match.sum()),
            "layout_decisions": match.numel(), "all_layout_decisions_equal": bool(match.all()),
            "raw_tie_status_mismatch_layouts": int(((native == 0) != (replay == 0)).sum()),
            "max_absolute_margin_difference": float(error.max()), "mean_absolute_margin_difference": float(error.mean()),
            "all_within_margin_allowance": True}


def describe_readouts(native, raw, directions_raw, borrow_with_stock, norms, target, stock, interaction_norm):
    scores = {arm: {} for arm in ARMS}
    own_slot = torch.arange(len(ARMS))
    own_raw = raw[own_slot, own_slot]
    stock_signed = target[:, None] * stock[:, None]
    effective = own_raw * target[None, :, None] + stock_signed[None]
    agreement = {arm: native_parity(native[index], effective[index]) for index, arm in enumerate(ARMS)}
    joint_stock = stock_signed.expand(-1, 2)
    for index, arm in enumerate(ARMS):
        direction_valid = bool(norms[index] > 0)
        borrowed = {}
        for j, name in enumerate(ARMS):
            if index != j and (not direction_valid or norms[j] <= 0):
                choose = "zero_original_direction" if not direction_valid else "zero_donor_magnitude"
                borrowed[name] = {"defined": False, "reason": choose}
                continue
            control = grade_margins(borrow_with_stock[index, j], raw_summary=False)
            mismatch = (torch.sign(raw[index, j]) != torch.sign(directions_raw[index])).sum()
            expected = directions_raw[index] * norms[j]
            require(torch.allclose(raw[index, j], expected, rtol=2e-12, atol=1e-10),
                    "Positive magnitude did not preserve the reconstructed score ray")
            control.update(defined=True, stock_free_signed_word_disagreements_with_unit_direction=int(mismatch))
            borrowed[name] = control
        scores[arm] = {
            "native_full_readout": grade_margins(native[index]),
            "fp64_original_with_stock": grade_margins(effective[index]),
            "stock_free_direction_only": grade_margins(directions_raw[index] * target[:, None]) | {
                "direction_defined": direction_valid, "zero_direction_entire_branch_ties": not direction_valid},
            "raw_pair_interaction_without_stock": summary(own_raw[index]),
            "gold_oriented_pair_interaction_without_stock": summary(own_raw[index] * target[:, None]),
            "borrowed_norm_with_stock": borrowed,
        }
        require(scores[arm]["fp64_original_with_stock"]["strict_correct"] ==
                scores[arm]["borrowed_norm_with_stock"][arm]["strict_correct"], "Diagonal exchange reconstruction changed")
    selected = {
        arm: direction_magnitude_contrast(scores, arm) for arm in ARMS[1:]
    }
    return {"families": len(target), "fp64_native_agreement": agreement, "arm_readouts": scores,
            "stock_only": grade_margins(joint_stock), "raw_interaction_frobenius_norm": summary(interaction_norm),
            "zero_interaction_layouts": int((interaction_norm == 0).sum()), "contrasts": selected}


def direction_magnitude_contrast(scores, other):
    # Fixed-family additive path identity across direction, then norm. Counts are strict.
    cells = {arm: {norm: result.get("strict_correct") for norm, result in row["borrowed_norm_with_stock"].items()}
             for arm, row in scores.items()}
    native_gap = scores["full"]["native_full_readout"]["strict_correct"] - scores[other]["native_full_readout"]["strict_correct"]
    gap = cells["full"]["full"] - cells[other][other]
    baseline = {"native_full_minus_alternative_strict_count": native_gap,
                "fp64_full_minus_alternative_diagonal_strict_count": gap}
    if cells["full"][other] is None or cells[other]["full"] is None:
        return baseline | {"exchange_defined": False}
    alt = cells[other][other]
    add_gain = cells[other]["full"] - alt
    residual = cells["full"]["full"] - cells[other]["full"]
    add_direction_at_alt = cells["full"][other] - alt
    add_gain_at_full = cells["full"]["full"] - cells["full"][other]
    return baseline | {"exchange_defined": True,
            "alternative_borrows_full_norm_delta_count": add_gain,
            "remaining_full_direction_advantage_at_full_norm_count": residual,
            "full_direction_at_alternative_norm_delta_count": add_direction_at_alt,
            "full_direction_switches_to_own_norm_delta_count": add_gain_at_full,
            "direction_norm_interaction_count": add_gain_at_full - add_gain}


def measure(parameterization, reference, models, matrix, directions, norms, replacement, panel, interaction):
    # One expanded contraction gives a common floating-point scope for every 3×3 entry.
    target, stock = panel.target.double(), panel.stock.double()
    native = torch.stack(tuple(native_words(parameterization, reference, model, panel) for model in models))
    own_slot = torch.arange(len(ARMS))
    require(torch.equal(replacement[own_slot, own_slot], matrix), "Diagonal exchange changed the original matrix")
    raw = torch.einsum("nwxy,ijxy->ijnw", interaction, replacement)
    direction_raw = torch.einsum("nwxy,ixy->inw", interaction, directions)
    signed_raw = (raw + stock[None, None, :, None]) * target[None, None, :, None]
    require(bool(torch.isfinite(native).all() and torch.isfinite(signed_raw).all()), "Nonfinite scored margin")
    magnitudes = interaction.flatten(2).norm(dim=-1)
    role_rows = {"pooled": torch.ones(len(target), dtype=torch.bool),
                 **{str(length): panel.length == length for length in sorted(set(panel.length.tolist()))}}
    return {key: describe_readouts(native[:, rows], raw[:, :, rows], direction_raw[:, rows], signed_raw[:, :, rows], norms,
                                   target[rows], stock[rows], magnitudes[rows]) for key, rows in role_rows.items()}


def open_sources(parameterization, reference, selection_path, main_roots, original_aggregates):
    require(len(main_roots) == len(original_aggregates) == 2
            and main_roots[0].resolve() != main_roots[1].resolve()
            and original_aggregates[0].resolve() != original_aggregates[1].resolve(),
            "Primary and independent replay roots must be distinct")
    actual = [read_pinned(item, ORIGINAL_AGGREGATE_SHA256) for item in original_aggregates]
    require(actual[0] == actual[1], "Independent held aggregate differs")
    original = json.loads(actual[0])
    rates = parameterization.open_selection(reference, selection_path, DEV_CHOICE_SHA256)
    require(original["study"] == parameterization.STUDY and original["phase"] == "held-aggregate"
            and original["main_fit_lock_sha256"] == MAIN_FIT_SHA256
            and original["dev_selection_sha256"] == DEV_CHOICE_SHA256
            and original["main_paired_seeds"] == list(parameterization.MAIN_SEEDS)
            and original["ages"] == list(reference.AGES) and original["selected_rates"] == rates,
            "Prior held regime does not match the authenticated fits")
    configs = parameterization.config_grid(rates)
    def load(root):
        return parameterization.open_fit(reference, root, MAIN_FIT_SHA256, "main-fit", parameterization.MAIN_SEEDS,
                                         configs, DEV_CHOICE_SHA256)

    latent, models, _ = load(main_roots[0])
    replay_latent, _, _ = load(main_roots[1])
    require(torch.equal(latent, replay_latent), "Independent fit archive changed the fixed latent directions")
    return rates, latent, models


def pooled_role(phase_cells, length):
    groups = [item[length] for item in phase_cells]
    denominator = sum(item["families"] for item in groups)
    output = {"fixed_fits": len(groups), "families": denominator, "arm_readouts": {}, "contrasts": {}}
    for arm in ARMS:
        rows = [item["arm_readouts"][arm] for item in groups]
        readouts = {}
        for label in ("native_full_readout", "fp64_original_with_stock", "stock_free_direction_only"):
            passed = sum(r[label]["strict_correct"] for r in rows)
            readouts[label] = {"strict_correct": passed, "strict_accuracy": passed / denominator,
                               "any_layout_tie_families": sum(r[label]["any_layout_tie_families"] for r in rows),
                               "tied_layout_words": sum(r[label]["tied_layout_words"] for r in rows)}
        cross = {}
        for donor in ARMS:
            defined = [r["borrowed_norm_with_stock"][donor] for r in rows if r["borrowed_norm_with_stock"][donor]["defined"]]
            complete = len(defined) == len(rows)
            strict = sum(r["strict_correct"] for r in defined) if complete else None
            cross[donor] = {"defined_fits": len(defined), "strict_correct": strict,
                            "strict_accuracy": strict / denominator if complete else None,
                            "stock_free_signed_word_disagreements_with_unit_direction":
                            sum(r["stock_free_signed_word_disagreements_with_unit_direction"] for r in defined)}
        parity_rows = [item["fp64_native_agreement"][arm] for item in groups]
        disagreement = sum(item["families"] - item["matched_strict_families"] for item in parity_rows)
        layout_disagreement = sum(item["layout_decisions"] - item["matched_layout_decisions"] for item in parity_rows)
        output["arm_readouts"][arm] = readouts | {"borrowed_norm_with_stock": cross,
                                                "native_fp64_disagreements": {
                                                    "strict_families": disagreement, "layout_words": layout_disagreement,
                                                    "exact_strict_parity": disagreement == 0,
                                                    "exact_layout_parity": layout_disagreement == 0,
                                                    "maximum_margin_difference": max(r["max_absolute_margin_difference"]
                                                                                      for r in parity_rows)},
                                                "zero_direction_fits": sum(not r["stock_free_direction_only"]["direction_defined"] for r in rows)}
    for arm in ARMS[1:]:
        rows = [item["contrasts"][arm] for item in groups]
        available = [r for r in rows if r["exchange_defined"]]
        required = ("native_full_minus_alternative_strict_count", "fp64_full_minus_alternative_diagonal_strict_count")
        extra = ("alternative_borrows_full_norm_delta_count", "remaining_full_direction_advantage_at_full_norm_count",
                 "full_direction_at_alternative_norm_delta_count", "full_direction_switches_to_own_norm_delta_count",
                 "direction_norm_interaction_count")
        output["contrasts"][arm] = {"exchange_defined_fits": len(available), "accuracy_differences": {
            key.removesuffix("_count"): (sum(r[key] for r in rows) / denominator
                                         if (key in required or len(available) == len(rows)) else None)
            for key in (*required, *extra)}}
    return output


def figure_summary(fits, ages, lengths_by_role):
    modes = ("selected", "common_0p015")
    summary_by_mode = {}
    for mode in modes:
        by_role = {}
        for role, lengths in lengths_by_role.items():
            checkpoints = {}
            for age in ages:
                records = [fit[mode][str(age)]["empirical"][role] for fit in fits.values()]
                checkpoints[str(age)] = {str(n): pooled_role(records, str(n)) for n in ("pooled", *lengths)}
            early = {}
            for length in ("pooled", *map(str, lengths)):
                age_summaries = [checkpoints[str(age)][length]["contrasts"] for age in ages[:3]]
                early[length] = {}
                for arm in ARMS[1:]:
                    entries = [row[arm]["accuracy_differences"] for row in age_summaries]
                    early[length][arm] = {
                        key: math.fsum(row[key] for row in entries) / len(entries)
                        if all(row[key] is not None for row in entries) else None for key in entries[0]}
            by_role[role] = {"checkpoints": checkpoints, "early_equal_age_mean_accuracy_differences": early}
        geometry_by_age = {}
        for age in ages:
            entries = [fit[mode][str(age)]["matrix_geometry"] for fit in fits.values()]
            geometry_by_age[str(age)] = {}
            for arm in ARMS:
                records = [row[arm] for row in entries]
                pooled = {}
                for key in ("frobenius_norm", "teacher_coefficient", "signed_teacher_cosine"):
                    values = [row[key] for row in records if row[key] is not None]
                    pooled[key] = {"finite_fits": len(values), "mean": math.fsum(values) / len(values) if values else None,
                                   "min": min(values) if values else None, "max": max(values) if values else None}
                geometry_by_age[str(age)][arm] = pooled | {"zero_direction_fits": sum(not row["direction_defined"] for row in records)}
        summary_by_mode[mode] = {"geometry_by_age": geometry_by_age, "roles": by_role}
    return summary_by_mode


@torch.no_grad()
def diagnostics(parameterization, reference, rates, latent, models):
    lengths_by_role = {"seen": reference.TRAIN_LENGTHS, "unseen": reference.SHIFTED_LENGTHS}
    by_mode = {"selected": rates, "common_0p015": dict.fromkeys(ARMS, parameterization.FIXED_RATE)}
    probe = parameterization.DirectMatrix(reference.DIM).double()
    all_fits = {}
    for seed in parameterization.MAIN_SEEDS:
        panels = {}
        for role, lengths in lengths_by_role.items():
            panel = reference.make_panel(seed, f"{STUDY}:diagnostic-held-{role}", lengths,
                                         reference.HELD_PER_LENGTH, latent, train=False)
            require(set(panel.length.tolist()) == set(lengths)
                    and all(int((panel.length == length).sum()) == reference.HELD_PER_LENGTH for length in lengths),
                    "Wrong diagnostic length or denominator")
            panels[role] = panel, family_interaction(probe, panel)
        fit = {}
        for mode, mode_rates in by_mode.items():
            fit[mode] = {}
            for age in reference.AGES:
                arms = [models[(seed, arm, mode_rates[arm], age)] for arm in ARMS]
                matrices = torch.stack(tuple(effective_matrix(parameterization, model) for model in arms))
                direction, norms, metrics = geometry(matrices, latent)
                replacement = borrow_magnitudes(matrices, direction, norms)
                fit[mode][str(age)] = {"matrix_geometry": metrics, "empirical": {
                    role: measure(parameterization, reference, arms, matrices, direction, norms, replacement, panel, interaction)
                    for role, (panel, interaction) in panels.items()}}
        all_fits[str(seed)] = fit
    return all_fits, figure_summary(all_fits, reference.AGES, lengths_by_role)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--parameterization-runner", type=Path, required=True)
    parser.add_argument("--reference-runner", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--replay-main-root", type=Path, required=True)
    parser.add_argument("--original-aggregate", type=Path, required=True)
    parser.add_argument("--replay-original-aggregate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "The descriptive aggregate path must be fresh")
    read_pinned(args.protocol, PROTOCOL_SHA256)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parameterization = load_parameterization(args.parameterization_runner)
    reference = parameterization.parent_runner(args.reference_runner)
    rates, latent, models = open_sources(parameterization, reference, args.selection, (args.main_root, args.replay_main_root),
                                         (args.original_aggregate, args.replay_original_aggregate))
    fits, summaries = diagnostics(parameterization, reference, rates, latent, models)
    receipt = {"study": STUDY, "phase": "diagnostic-aggregate",
               "scope": "descriptive generated fixed-checkpoint norm and direction exchange",
               "protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": sha(Path(__file__).read_bytes()),
               "parameterization_runner_sha256": PARAMETERIZATION_RUNNER_SHA256,
               "reference_runner_sha256": parameterization.RUNNER_SHA256,
               "original_held_aggregates_sha256": ORIGINAL_AGGREGATE_SHA256, "both_main_fit_locks_sha256": MAIN_FIT_SHA256,
               "dev_selection_sha256": DEV_CHOICE_SHA256, "selected_rates": rates, "common_rate": parameterization.FIXED_RATE,
               "fits": list(parameterization.MAIN_SEEDS), "ages": list(reference.AGES),
               "families_per_fit_and_length": reference.HELD_PER_LENGTH,
               "native_reconstruction_tolerance": {"atol": NATIVE_ATOL, "rtol_times_larger_abs_margin": NATIVE_RTOL},
               "zero_direction_policy": "exact own-norm stock replay, stock-free branch ties, and undefined off-diagonal borrowing",
               "fit_summary": fits, "aggregates": summaries}
    print(reference.write_json(args.output, receipt, 0o600))


if __name__ == "__main__":
    main()
