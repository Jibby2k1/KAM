"""Prespecified paired evaluation for generated distinct-source sparse reads."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
import torch

import topk_core as core


AGES = (0, 16, 64, 256)
STEP_AGE = 64
SEEDS = tuple(range(819201, 819213))
HELD_N = 1024
BOOT_DRAWS = 20000
BOOT_SEED = 901259
CLONES = ("gold_heavy", "foil_heavy")


@dataclass(frozen=True)
class Panel:
    bank: core.Bank
    layouts: dict


def panel(seed, role, conditions, n=HELD_N):
    bank = core.draw_bank(seed, role, n)
    core.exact_oracle(bank)
    layouts = {condition: tuple(core.make_layout(bank, condition, reverse) for reverse in (False, True)) for condition in conditions}
    return Panel(bank, layouts)


def scalar(x):
    return float(x.double().mean())


def counts(values):
    return {str(i): int((values == i).sum()) for i in range(core.K + 1)}


def one_evaluation(matrix, direction, observation, arm, geometry):
    bank, packs = observation.bank, observation.layouts
    scores, payloads = core.key_scores(matrix, bank), bank.values
    direction_scores = core.key_scores(direction, bank) if geometry else None
    outputs, corrects, reports = {}, {}, {}
    for condition, layouts in packs.items():
        reads = tuple(core.sparse_read(scores, payloads, layout, arm) for layout in layouts)
        outputs[condition] = reads
        outcomes = [core.strict_result(read, bank.target) for read in reads]
        paired = torch.stack([item[0] for item in outcomes], dim=1)
        corrects[condition] = paired.all(1)
        report = {"strict_both_orders": scalar(paired.all(1)), "view_accuracy": scalar(paired),
                  "tied_best_logit_fraction": scalar(torch.cat([item[1] for item in outcomes])),
                  "target_nll": scalar(torch.cat([core.nll(read, bank.target) for read in reads])),
                  "mirror_logit_max_abs": float((reads[0].logits - reads[1].logits).abs().max())}
        if geometry:
            features = [core.read_geometry(read, direction_scores) for read in reads]
            rank, unique, spectrum, fisher = [torch.cat(items) for items in zip(*features, strict=True)]
            # The squared singular values of the weighted score-to-write
            # operator are the covariance eigenvalues, hence publish both.
            report.update({"distinct_selected_group_mean": scalar(unique), "distinct_selected_group_counts": counts(unique),
                           "exact_selected_value_affine_rank_counts": counts(rank),
                           "score_to_write_singular_values_mean": spectrum.sqrt().mean(dim=0).tolist(),
                           "score_to_write_gram_eigenvalues_mean": spectrum.mean(dim=0).tolist(),
                           "gold_group_selected_fraction": scalar(torch.cat([(read.groups == 0).any(1) for read in reads])),
                           "target_score_direct_gradient_absent_fraction": scalar(torch.cat([(read.groups != 0).all(1) for read in reads])),
                           "raw_kth_tie_fraction": scalar(torch.cat([read.kth_tie for read in reads])),
                           "cross_group_kth_tie_fraction": scalar(torch.cat([read.cross_group_kth_tie for read in reads])),
                           "analytic_zero_score_to_write_fraction": scalar(rank == 0),
                           "predictive_fisher_fixed_route_mean": scalar(fisher),
                           "predictive_fisher_excluding_cross_group_kth_ties": scalar(fisher[~torch.cat([
                               read.cross_group_kth_tie for read in reads])]) if any(not bool(read.cross_group_kth_tie.all()) for read in reads) else None})
        reports[condition] = report
    strict = torch.stack(list(corrects.values())).all(0)
    summary = {"strict_all_registered_views": scalar(strict), "conditions": reports}
    if set(packs) == set(CLONES):
        gold, foil = (outputs[condition] for condition in CLONES)
        summary.update({"twin_mean_squared_logit_change": scalar(torch.cat([(a.logits - b.logits).square() for a, b in zip(gold, foil, strict=True)])),
                        "predictive_kl_gold_heavy_to_foil_heavy": scalar(torch.cat([core.kl(a.logits, b.logits) for a, b in zip(gold, foil, strict=True)])),
                        "predictive_kl_foil_heavy_to_gold_heavy": scalar(torch.cat([core.kl(b.logits, a.logits) for a, b in zip(gold, foil, strict=True)]))})
        if arm == "slot" and geometry:
            lone, margin = core.failure_events(scores)
            core.require(not bool(((lone | margin) & corrects["foil_heavy"]).any()), "an exact raw failure event was scored correct")
            for read in foil:
                core.require(bool(((read.groups[lone] == 1).all(1)).all()), "foil-only selected-slot certificate failed")
            summary["foil_heavy_exact_error_lower_bound"] = {"all_four_slots_wrong_foil": scalar(lone),
                "gold_singleton_wins_score_but_foil_wins_mass": scalar(margin), "disjoint_total": scalar(lone | margin)}
    return strict.numpy(), summary


def corroboration(matrix, observation, arm):
    bank = core.corroborating_bank(observation.bank)
    active = observation.layouts["id"]
    values, scores = bank.values, core.key_scores(matrix, bank)
    both, acc, losses = [], [], []
    for layout in active:
        output = core.sparse_read(scores, values, layout, arm)
        both.append((output.groups == 0).any(1) & (output.groups == 1).any(1))
        acc.append(core.strict_result(output, bank.target)[0])
        losses.append(core.nll(output, bank.target))
    return {"both_independent_equal_payload_sources_retained": scalar(torch.stack(both).all(0)),
            "strict_both_orders": scalar(torch.stack(acc).all(0)), "target_nll": scalar(torch.cat(losses))}


def heterogeneous(matrix, observation, arm):
    bank = observation.bank
    values, scores = bank.values, core.key_scores(matrix, bank)
    fine, coarse = {}, {}
    for condition in CLONES:
        fine[condition], coarse[condition] = [], []
        for layout in observation.layouts[condition]:
            ordinary = core.sparse_read(scores, values, layout, arm)
            fine[condition].append(ordinary)
            if arm == "slot":
                mixed = ordinary  # Slot policy ignores the incorrect group metadata.
            else:
                coarse_membership = torch.where(layout.slots == 1, 0, layout.slots)
                slot_scores = scores.gather(1, layout.slots)
                slot_values = values.gather(1, layout.slots[..., None].expand(-1, -1, core.G))
                mixed = core.literal_group_read(slot_scores, slot_values, coarse_membership, layout.priority, arm == "group_mean")
            coarse[condition].append(mixed)
    report = {}
    for name, reads in (("fine_observed_source_ids", fine), ("misused_coarse_document_tag", coarse)):
        acc = [core.strict_result(read, bank.target)[0] for pair in reads.values() for read in pair]
        losses = [core.nll(read, bank.target) for pair in reads.values() for read in pair]
        pair_delta = [(first.logits - second.logits).square()
                      for first, second in zip(*(reads[k] for k in CLONES), strict=True)]
        report[name] = {"strict_all_views": scalar(torch.stack(acc).all(0)), "target_nll": scalar(torch.cat(losses)),
                        "twin_mean_squared_logit_change": scalar(torch.cat(pair_delta))}
    return report


def teacher_report(panels, direction):
    weights = torch.eye(core.D, dtype=torch.float64)
    results = {name: {arm: one_evaluation(weights, direction, data, arm, False)[1] for arm in core.ARMS}
               for name, data in panels.items() if name in ("clone", "id", "singleton")}
    bank = panels["clone"].bank
    priority = bank.priority
    guesses = []
    for condition in CLONES:
        layout = panels["clone"].layouts[condition][0]
        largest = priority.gather(1, layout.counts.gather(1, priority).argmax(dim=1, keepdim=True))[:, 0]
        guesses.append(bank.names.gather(1, largest[:, None])[:, 0].eq(bank.target))
    core.require(bool(guesses[0].all() and not guesses[1].any()), "count-only oracle did not reverse")
    return {"analytic_address_oracle_strict": 1., "identity_score_teacher": results,
            "count_only_oracle": {"gold_heavy": scalar(guesses[0]), "foil_heavy": scalar(guesses[1]), "strict_twins": 0.}}


def clean_nll(weights, arm, singleton):
    bank = singleton.bank
    scores, values = core.key_scores(weights, bank), bank.values
    return scalar(torch.cat([core.nll(core.sparse_read(scores, values, layout, arm), bank.target)
                             for layout in singleton.layouts["singleton"]]))


def copied_step(state, arm, bank, layout, zero):
    with torch.enable_grad():
        matrix = state["matrix"].clone().requires_grad_(True)
        adam = core.optimizer(matrix)
        # Adam may mutate the state tensors passed to load_state_dict on CPU.
        from copy import deepcopy
        adam.load_state_dict(deepcopy(state["optimizer"]))
        if zero:
            matrix.grad = torch.zeros_like(matrix)
            adam.step()
        else:
            core.step(matrix, adam, bank, layout, arm)
        return matrix.detach()


def signed_cos(a, b):
    lengths = float(a.norm() * b.norm())
    return float((a * b).sum()) / lengths if lengths else None


def one_step(state, arm, update, singleton):
    bank = update.bank
    before = state["matrix"]
    gold = copied_step(state, arm, bank, update.layouts["gold_heavy"][0], False)
    foil = copied_step(state, arm, bank, update.layouts["foil_heavy"][0], False)
    zero = copied_step(state, arm, bank, None, True)
    stock_nll, zero_nll, gold_nll, foil_nll = [clean_nll(state, arm, singleton) for state in (before, zero, gold, foil)]
    gold_delta, foil_delta = gold - zero, foil - zero
    return {"update_families": len(bank), "disjoint_singleton_families": len(singleton.bank),
            "zero_gradient_realized_step_norm": float((zero - before).norm()), "gold_heavy_realized_step_norm": float((gold - before).norm()),
            "foil_heavy_realized_step_norm": float((foil - before).norm()), "actual_between_twin_step_norm": float((gold - foil).norm()),
            "gold_minus_zero_step_norm": float(gold_delta.norm()), "foil_minus_zero_step_norm": float(foil_delta.norm()),
            "zero_reference_twin_cosine": signed_cos(gold_delta, foil_delta), "twins_step_words_equal": torch.equal(gold, foil),
            "singleton_stock_target_nll": stock_nll, "singleton_zero_current_gradient_target_nll": zero_nll,
            "singleton_gold_heavy_update_target_nll": gold_nll, "singleton_foil_heavy_update_target_nll": foil_nll,
            "singleton_gold_heavy_update_nll_minus_zero": gold_nll - zero_nll,
            "singleton_foil_heavy_update_nll_minus_zero": foil_nll - zero_nll,
            "singleton_gold_minus_foil_update_target_nll": gold_nll - foil_nll}


def make_held(seed, n=HELD_N):
    return {"clone": panel(seed, "held-clone", CLONES, n),
            "id": panel(seed, "held-in-distribution", ("id",), n),
            "singleton": panel(seed, "held-singleton", ("singleton",), n),
            "corroborating": panel(seed, "held-independent-corroboration", ("id",), n),
            "heterogeneous": panel(seed, "held-heterogeneous-document-tag", CLONES, n),
            "step_update": panel(seed, "held-step-update-batch", CLONES, 128),
            "step_singleton": panel(seed, "held-step-target-singleton", ("singleton",), n)}


@torch.no_grad()
def grade_seed(seed, states, n=HELD_N):
    held = make_held(seed, n)
    fingerprints = {name: item.bank.sha() for name, item in held.items()}
    core.require(len(set(fingerprints.values())) == len(fingerprints), "held role tapes overlap exactly")
    direction = core.direction(seed)
    results, final = {}, {}
    for arm in core.ARMS:
        trajectory = {}
        for age in AGES:
            state = states[arm, age]["matrix"]
            tested, summaries = {}, {}
            for name in ("clone", "id", "singleton"):
                tested[name], summaries[name] = one_evaluation(state, direction, held[name], arm, True)
            swaps = {reader: one_evaluation(state, direction, held["clone"], reader, False)[1] for reader in core.ARMS if reader != arm}
            singleton_panel = held["singleton"]
            singleton_scores = core.key_scores(state, singleton_panel.bank)
            singleton_values = singleton_panel.bank.values
            for layout in singleton_panel.layouts["singleton"]:
                reads = [core.sparse_read(singleton_scores, singleton_values, layout, reader) for reader in core.ARMS]
                core.require(all(torch.equal(reads[0].logits, candidate.logits) and torch.equal(reads[0].groups, candidate.groups)
                                 for candidate in reads[1:]), "singleton bitwise parity differs with common weights")
            sizes = [layout.slots.shape[-1] for pair in held["clone"].layouts.values() for layout in pair]
            core.require(sizes == [16] * 4, "counterfactual bank widths differ")
            trajectory[str(age)] = {"metrics": summaries, "same_weights_rerouted_clone_shift": swaps,
                                    "corroborating": corroboration(state, held["corroborating"], arm),
                                    "heterogeneous_coarse_tag": heterogeneous(state, held["heterogeneous"], arm)}
            if age == AGES[-1]:
                final[arm] = (tested["clone"], tested["id"])
        step = one_step(states[arm, STEP_AGE], arm, held["step_update"], held["step_singleton"])
        if arm == "group_mean":
            core.require(step["twins_step_words_equal"], "exact clone-count invariant produced different optimizer steps")
        results[arm] = {"trajectory": trajectory, "actual_adamw_age_64": step}
    return {"seed": seed, "held_panel_sha256": fingerprints, "source_families_per_held_panel": n,
            "teacher_controls": teacher_report(held, direction), "arms": results}, final


def primary_intervals(data, draws=BOOT_DRAWS):
    shift = np.asarray([np.stack([entry["group_mean"][0].astype(np.int8) - entry[arm][0] for arm in ("slot", "group_sum")], axis=1)
                        for entry in data], dtype=np.int8)
    ind = np.asarray([entry["group_mean"][1].astype(np.int8) - entry["slot"][1] for entry in data], dtype=np.int8)
    core.require(shift.ndim == 3 and ind.ndim == 2 and shift.shape[0] == ind.shape[0] and draws > 0,
                 "primary paired panels have incompatible fit/whole-family axes")
    original = np.r_[shift.mean(axis=(0, 1)), ind.mean()]
    per_fit = np.column_stack((shift.mean(axis=1), ind.mean(axis=1)))
    # Multinomial draws over exact paired outcome categories are equivalent to
    # resampling whole families with replacement. Two shift contrasts always
    # share each multinomial block. The independently generated ID role has
    # independent draws, with all three contrasts paired within each fit.
    gen = np.random.Generator(np.random.PCG64(BOOT_SEED))
    replicas = np.zeros((draws, 3), dtype=np.float64)
    for shift_fit, id_fit in zip(shift, ind, strict=True):
        patterns, counts = np.unique(shift_fit, axis=0, return_counts=True)
        replicas[:, :2] += gen.multinomial(len(shift_fit), counts / len(shift_fit), size=draws) @ patterns / len(shift_fit)
        patterns, counts = np.unique(id_fit, return_counts=True)
        replicas[:, 2] += gen.multinomial(len(id_fit), counts / len(id_fit), size=draws) @ patterns / len(id_fit)
    replicas /= len(shift)
    radius = float(np.quantile(np.abs(replicas - original).max(axis=1), .95))
    lower, upper = original - radius, original + radius
    names = ("shift_group_mean_minus_slot", "shift_group_mean_minus_group_sum", "id_group_mean_minus_slot")
    contrasts = {name: {"gain": float(value), "simultaneous_interval": [float(lo), float(hi)],
                        "positive_fixed_fits": int((fit > 0).sum()), "by_fit": fit.tolist()}
                 for name, value, lo, hi, fit in zip(names, original, lower, upper, per_fit.T, strict=True)}
    passed = all(original[index] >= .05 and lower[index] > 0. and int((per_fit[:, index] > 0).sum()) >= 10 for index in (0, 1)) and lower[2] > -.02
    return {"contrasts": contrasts, "interval_radius": radius, "advance": bool(passed), "draws": draws,
            "generator": "PCG64", "bootstrap_seed": BOOT_SEED, "whole_family_paired": True, "fixed_fit_blocks": True}
