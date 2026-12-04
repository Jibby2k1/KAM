"""Pure owner numerical grading for authenticated crossed Ohio views."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import product
import math
from statistics import fmean
import struct

import numpy as np

import reduce_numerical_formats as earlier
from readout_binding import FAMILIES, INVENTORIES, PAIR_SLOTS, PROMPTS, VIEWS, VOCABULARY, WIDTH, require


DRAWS, SEED = 20_000, 914003
CELLS = tuple(product(PROMPTS, INVENTORIES))
POSITION_QUOTAS = (6, 6, 6, 6)
CELL_METRICS = (
    "conditional_gold_logp", "conditional_nll", "log_inventory_mass", "inventory_mass",
    "unconditional_gold_logp", "strict", "unrestricted_gold", "conformity", "joint", "top_menu_tie",
)
CONTRASTS = {
    "prefill_minus_empty_space": (0., -1., 0., 1.),
    "prefill_minus_empty_bare": (-1., 0., 1., 0.),
    "space_minus_bare_empty": (-1., 1., 0., 0.),
    "space_minus_bare_prefill": (0., 0., -1., 1.),
    "prefill_by_inventory_interaction": (1., -1., -1., 1.),
}


@dataclass(frozen=True, repr=False)
class CrossedRows:
    records: tuple = field(repr=False)
    exact_archived_prompt_cells: int
    exact_archived_score_words: int
    exact_archived_top_ids: int


def fields(doc, names):
    return type(doc) is dict and set(doc) == set(names.split())


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def close(a, b):
    return abs(a-b) <= 2e-11 * max(1., abs(a), abs(b))


def bf16_promoted(values):
    require(type(values) is list and len(values) == 3, "complete exact letter logits required")
    words = []
    for value in values:
        require(type(value) is float and math.isfinite(value), "finite native letter score required")
        try:
            word = struct.pack("<f", value)
        except OverflowError as error:
            raise ValueError("native letter value overflows FP32") from error
        require(word[:2] == b"\0\0" and struct.unpack("<f", word)[0] == value, "letter logit is not represented native BF16")
        words.append(word)
    return tuple(words)


def stable_sum_exp_log(logits):
    top = max(logits)
    return top + math.log(math.fsum(math.exp(x-top) for x in logits))


def validate_prompt(value):
    require(fields(value, "top1_token_id full_logsumexp logits")
            and type(value["top1_token_id"]) is int and 0 <= value["top1_token_id"] < VOCABULARY
            and finite(value["full_logsumexp"]) and type(value["logits"]) is dict
            and tuple(value["logits"]) == tuple(INVENTORIES), "native crossed prompt score schema differs")
    word_scores = {}
    for name, logits in value["logits"].items():
        bf16_promoted(logits)
        word_scores.update(zip(INVENTORIES[name], logits, strict=True))
    top = value["top1_token_id"]
    require(top not in word_scores or top == min(token for token, logit in word_scores.items()
                                                if logit == max(word_scores.values())),
            "native full-vocabulary argmax conflicts with the registered inventories")
    inventory_z = stable_sum_exp_log([x for values in value["logits"].values() for x in values])
    require(value["full_logsumexp"] >= inventory_z or close(value["full_logsumexp"], inventory_z),
            "full-vocabulary logsumexp is below its six-token subset")


def validate_geometry(geometry):
    require(fields(geometry, "displacement_l2 common pairs") and finite(geometry["displacement_l2"])
            and geometry["displacement_l2"] >= 0., "bad final displacement")
    common = geometry["common"]
    require(fields(common, "same_words n_changed_words delta_l2 max_abs")
            and type(common["same_words"]) is bool and type(common["n_changed_words"]) is int
            and 0 <= common["n_changed_words"] <= WIDTH
            and common["same_words"] is (common["n_changed_words"] == 0)
            and finite(common["delta_l2"]) and finite(common["max_abs"])
            and 0 <= common["max_abs"] <= common["delta_l2"]
            and (not common["same_words"] or common["delta_l2"] == 0.),
            "common-position BF16 parity schema differs")
    require(type(geometry["pairs"]) is dict and tuple(geometry["pairs"]) == tuple(INVENTORIES),
            "geometry must retain both frozen LM-head inventories")
    for pairs in geometry["pairs"].values():
        require(type(pairs) is list and len(pairs) == 3, "exactly three canonical row contrasts required")
        for pair in pairs:
            require(fields(pair, "empty prefill delta row_l2 cosine")
                    and all(finite(pair[key]) for key in ("empty", "prefill", "delta", "row_l2"))
                    and pair["row_l2"] > 0. and close(pair["prefill"]-pair["empty"], pair["delta"]),
                    "geometry row contrast or endpoint closure differs")
            cosine, radius = pair["cosine"], geometry["displacement_l2"]
            require((radius == 0. and cosine is None and pair["delta"] == 0.)
                    or (radius > 0. and finite(cosine) and abs(cosine) <= 1.
                        and close(cosine * radius * pair["row_l2"], pair["delta"])),
                    "native displacement angle is not consistent with its projection")


def verify_replay(records, archived, wire_ids):
    """Authenticate both historical score cells on every view before reading any labels."""
    require(type(records) is list and type(archived) is list and len(records) == len(archived) == len(wire_ids) == VIEWS
            and len(set(wire_ids)) == VIEWS, "no partial or duplicate native geometry tape")
    norms = None
    for name, record, old in zip(wire_ids, records, archived, strict=True):
        require(fields(record, "id prompts geometry") and record["id"] == old["id"] == name
                and type(record["prompts"]) is dict and tuple(record["prompts"]) == PROMPTS,
                "original and new blind score tapes differ by view occurrence or order")
        validate_geometry(record["geometry"])
        seen = tuple(pair["row_l2"] for pairs in record["geometry"]["pairs"].values() for pair in pairs)
        if norms is None:
            norms = seen
        require(norms == seen, "physical LM-head difference-row norms changed across prompts")
        for prompt, inventory, historical in (("empty", "bare", earlier.fmt.ABC), ("prefill", "space", earlier.fmt.PREFILL)):
            current = record["prompts"][prompt]
            validate_prompt(current)
            prior = old[historical]
            require(fields(prior, "choice_logits top1_token_id") and type(prior["top1_token_id"]) is int
                    and prior["top1_token_id"] == current["top1_token_id"]
                    and bf16_promoted(prior["choice_logits"]) == bf16_promoted(current["logits"][inventory]),
                    "archived primary Ohio score or unrestricted top-ID words changed")
    return CrossedRows(tuple(records), 2*VIEWS, 6*VIEWS, 2*VIEWS)


def scalar_pack(values):
    values = tuple(values)
    if not values:
        return {"n": 0, "mean": None, "min": None, "max": None, "rms": None}
    return {"n": len(values), "mean": fmean(values), "min": min(values), "max": max(values),
            "rms": math.sqrt(fmean(x*x for x in values))}


def cell_metrics(prompt, inventory, view):
    logits = prompt["logits"][inventory]
    native = {"choice_logits": logits, "top1_token_id": prompt["top1_token_id"]}
    result = earlier.letter_response(native, earlier.fmt.ABC if inventory == "bare" else earlier.fmt.PREFILL, view)
    value = logits[view.gold_index]
    log_zc = stable_sum_exp_log(logits)
    log_mass = log_zc - prompt["full_logsumexp"]
    conditional = value - log_zc
    log_gold = value - prompt["full_logsumexp"]
    require(close(log_gold, log_mass + conditional), "gold log probability decomposition failed")
    return (conditional, -conditional, log_mass, math.exp(log_mass), log_gold,
            result.constrained, result.exact, result.conforms, result.constrained and result.exact,
            sum(x == max(logits) for x in logits) != 1)


def geometry_summary(ordered):
    displacement = tuple(item["geometry"]["displacement_l2"] for item, _ in ordered)
    common = tuple(item["geometry"]["common"] for item, _ in ordered)
    summary = {
        "final_displacement_l2": scalar_pack(displacement),
        "shared_last_position": {"exact_word_views": sum(item["same_words"] for item in common),
                                 "total_views": len(common),
                                 "changed_words": sum(item["n_changed_words"] for item in common),
                                 "numeric_drift_l2": scalar_pack(item["delta_l2"] for item in common),
                                 "numeric_drift_max_abs": scalar_pack(item["max_abs"] for item in common)},
        "by_inventory": {},
    }
    for inventory in INVENTORIES:
        packs = {key: [] for key in ("projected_empty", "projected_prefill", "projected_delta", "row_l2", "cosine",
                                     "native_empty", "native_prefill", "native_delta", "native_minus_ideal_delta",
                                     "abs_native_minus_ideal_delta")}
        sign = {kind: Counter() for kind in ("ideal", "represented")}
        strict = {kind: Counter() for kind in sign}
        for record, view in ordered:
            view_margins = {kind: [[], []] for kind in sign}
            for slot, (a, b) in enumerate(PAIR_SLOTS):
                if view.gold_index not in (a, b):
                    continue
                reverse = 1 if view.gold_index == a else -1
                pair = record["geometry"]["pairs"][inventory][slot]
                initial, final, move = (reverse * pair[key] for key in ("empty", "prefill", "delta"))
                word_margin = []
                for prompt in PROMPTS:
                    logits = record["prompts"][prompt]["logits"][inventory]
                    word_margin.append(reverse * (logits[a] - logits[b]))
                native_move = word_margin[1] - word_margin[0]
                discrepancy = native_move - move
                values = {"projected_empty": initial, "projected_prefill": final, "projected_delta": move,
                          "row_l2": pair["row_l2"], "cosine": None if pair["cosine"] is None else reverse*pair["cosine"],
                          "native_empty": word_margin[0], "native_prefill": word_margin[1], "native_delta": native_move,
                          "native_minus_ideal_delta": discrepancy, "abs_native_minus_ideal_delta": abs(discrepancy)}
                for key, value in values.items():
                    if value is not None:
                        packs[key].append(value)
                for kind, endpoints in (("ideal", (initial, final)), ("represented", word_margin)):
                    for i, value in enumerate(endpoints):
                        view_margins[kind][i].append(value)
                    left, right = (x > 0. for x in endpoints)
                    sign[kind][left, right] += 1
            for kind in strict:
                strict[kind][tuple(min(pair) > 0. for pair in view_margins[kind])] += 1
        labels = ((False, False, "neither"), (False, True, "prefill_only"), (True, False, "empty_only"), (True, True, "both"))
        summary["by_inventory"][inventory] = {
            "gold_minus_foil_margin_pairs": 2*len(ordered),
            "pair_metrics": {key: scalar_pack(values) for key, values in packs.items()},
            "positive_margin_pair_counts": {
                kind: {label: counts[a, b] for a, b, label in labels} for kind, counts in sign.items()},
            "strict_both_foil_view_counts": {
                kind: {label: counts[a, b] for a, b, label in labels} for kind, counts in strict.items()},
        }
    return summary


def bootstrap_plan(positions):
    rng = np.random.Generator(np.random.PCG64(SEED))
    samples = []
    for position, count in enumerate(POSITION_QUOTAS):
        selected = np.flatnonzero(np.asarray(positions) == position)
        require(len(selected) == count, "complete position-balanced county roster required")
        samples.append(selected[rng.integers(0, count, size=(DRAWS, count))])
    return np.concatenate(samples, axis=1)


def contrast_estimate(values, weights, positions, draws):
    differences = values @ weights
    low, high = np.quantile(differences[draws].mean(axis=1), (0.025, 0.975))
    return {"estimate": float(differences.mean()), "descriptive_pointwise_95_interval": [float(low), float(high)],
            "by_position": [float(differences[np.asarray(positions) == position].mean()) for position in range(4)]}


def summarize(crossed, owner, wire_ids):
    require(type(crossed) is CrossedRows and len(crossed.records) == len(owner) == VIEWS
            and tuple(owner) == tuple(wire_ids), "verified paired owner mapping is required")
    address, family_positions, ordered = {}, {}, []
    for record in crossed.records:
        view = owner[record["id"]]
        slot = view.family, view.assignment, view.order
        require(slot not in address and family_positions.get(view.family, view.position) == view.position,
                "duplicate or changing Ohio county position")
        address[slot] = np.asarray([cell_metrics(record["prompts"][prompt], inventory, view)
                                    for prompt, inventory in CELLS], dtype=np.float64)
        family_positions[view.family] = view.position
        ordered.append((record, view))
    families = tuple(sorted(family_positions))
    positions = tuple(family_positions[family] for family in families)
    require(len(families) == FAMILIES and Counter(positions) == dict(enumerate(POSITION_QUOTAS)),
            "Ohio county counts or position balance differs")
    assignments = tuple(range(6))
    values = np.asarray([[address[family, assignment, order] for assignment, order in product(assignments, earlier.ORDERS)]
                         for family in families], dtype=np.float64)
    require(values.shape == (FAMILIES, 36, len(CELLS), len(CELL_METRICS)) and np.isfinite(values).all(),
            "all 36 paired views per county are required")
    family_means = values.mean(axis=1)
    strict = values[..., CELL_METRICS.index("strict")].astype(bool)
    complete = strict.all(axis=1)
    pointwise = bootstrap_plan(positions)
    contrasts = {}
    for name, weights in CONTRASTS.items():
        weights = np.asarray(weights)
        contrasts[name] = {key: contrast_estimate(family_means[..., i], weights, positions, pointwise)
                           for i, key in enumerate(CELL_METRICS)}
        contrasts[name]["complete_strict_rate"] = contrast_estimate(complete, weights, positions, pointwise)

    def one_cell(cell, members):
        subset = values[members, :, cell]
        count_fields = {"strict", "unrestricted_gold", "conformity", "joint", "top_menu_tie"}
        result = {key: int(subset[..., i].sum()) if key in count_fields else float(subset[..., i].mean())
                  for i, key in enumerate(CELL_METRICS)}
        return result | {"views": int(subset.shape[0]*subset.shape[1]),
                         "families": int(subset.shape[0]), "complete_strict_families": int(complete[members, cell].sum())}

    by_cell = {}
    for cell, (prompt, inventory) in enumerate(CELLS):
        by_cell[f"{prompt}_{inventory}"] = one_cell(cell, slice(None)) | {
            "by_position": [one_cell(cell, np.asarray(positions) == n) for n in range(4)],
        }
    return {
        "study": "kam-census-ohio-readout-geometry-aggregate-v1",
        "scope": "repeated 24-county Ohio development role with two prompt shapes and crossed inventories",
        "families": FAMILIES, "views": VIEWS, "views_per_family": 36, "families_per_position": list(POSITION_QUOTAS),
        "exact_archived_replay": {"prompt_cells": crossed.exact_archived_prompt_cells,
                                  "score_words": crossed.exact_archived_score_words, "top_ids": crossed.exact_archived_top_ids},
        "primary": {"contrast": "prefill_minus_empty_space",
                    "metrics": ["conditional_gold_logp", "complete_strict_rate"]},
        "cells": by_cell,
        "paired_contrasts": contrasts,
        "bootstrap": {"draws": DRAWS, "seed": SEED, "unit": "whole county",
                      "strata": "physical target row", "interval": "descriptive pointwise percentile"},
        "readout_geometry": geometry_summary(ordered),
        "held_role_used": False, "texas_role_used": False, "individual_records_exported": False,
    }
