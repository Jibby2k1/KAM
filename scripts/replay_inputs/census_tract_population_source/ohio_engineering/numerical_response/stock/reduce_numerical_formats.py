"""Pure, aggregate-only paired grading of a fresh 24-county Ohio format role."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
import math
from statistics import fmean
import struct

import numpy as np

import grade_ohio_stock as prior
import numerical_formats as fmt


STUDY = "kam-census-ohio-numerical-response-aggregate-v1"
FORMATS = (fmt.ABC, fmt.PREFILL, fmt.DIRECT)
OPTION_WORDS = {fmt.ABC: fmt.OPTION_IDS, fmt.PREFILL: fmt.PREFILL_OPTIONS}
VIEWS, FAMILIES = prior.VIEWS, prior.FAMILIES
ASSIGNMENTS, ORDERS = prior.ASSIGNMENTS, prior.ORDERS
BOOTSTRAP_DRAWS, BOOTSTRAP_SEED = 20_000, 913927
SCORING_SCOPE = "untouched-reader fresh Ohio engineering response-format diagnostic"
TARGET_POSITIONS = tuple(range(4))
GROUPS = (("even", (0, 1, 2)), ("odd", (3, 4, 5)))
TERMINALS = dict(zip(fmt.STOP_TOKENS, ("eos", "eot"), strict=True))
NUMERIC_OUTCOMES = ("not_canonical_integer", "target", "other_menu_count", "unchanged_foil", "other_integer")
GRAMMAR_CODES = ("exact_integer_reply", "missing_native_terminal", "reserved_token_inside_reply",
                 "not_canonical_ascii_integer")
require, tally = prior.require, prior.tally


@dataclass(frozen=True)
class OwnerView:
    family: str
    assignment: int
    order: tuple
    position: int
    gold_index: int
    label_value: int
    factual_value: int
    payload_values: tuple
    foil_value: int


@dataclass(frozen=True)
class Response:
    exact: bool
    constrained: bool | None = None
    conforms: bool | None = None
    chosen: int | None = None
    any_top: int | None = None
    token_count: int | None = None
    stop: str | None = None
    grammar: str | None = None
    numeric_kind: str | None = None
    chose_factual_in_changed_view: bool | None = None


def owner_views(orientation, old_counties, prefill_available):
    """Recompute both letter labels and the numeric target from the authenticated typed role."""
    require(type(prefill_available) is bool and type(old_counties) in (set, frozenset)
            and len(old_counties) == FAMILIES and all(prior.matches(prior.COUNTY, key) for key in old_counties),
            "expected the exact earlier 24 enrolled county reservations")
    require(prior.shape(orientation, "study rows source_families") and orientation["study"] == fmt.STUDY
            and type(orientation["rows"]) is list and len(orientation["rows"]) == VIEWS,
            "new owner format role has incomplete scope")
    new_fields = {"numeric_population"}
    if prefill_available:
        new_fields.add("prefill_abc_token_id")
    old_fields = set("id family position assignment_index menu_order answer_token_id".split())
    base_rows = []
    for row in orientation["rows"]:
        require(type(row) is dict and set(row) == old_fields | new_fields,
                "prefill status or paired role fields changed")
        base_rows.append({name: row[name] for name in old_fields})
    baseline = {"study": prior.STUDY, "rows": base_rows, "source_families": orientation["source_families"]}
    validated = prior.source_role(baseline)
    families = {row["family"]: row for row in baseline["source_families"]}
    require(old_counties.isdisjoint(row["county"] for row in families.values()),
            "new Ohio role overlaps an earlier enrolled county")
    output = {}
    for row in orientation["rows"]:
        identity = row["id"]
        family, assignment, order, gold, position = validated[identity]
        raw = families[family]
        values = tuple(tract["header_population"] for tract in raw["carrier_rows"])
        decimal = values[ASSIGNMENTS[assignment][0]]
        require(type(row["numeric_population"]) is int and row["numeric_population"] == decimal
                and fmt.ASCII_INTEGER.fullmatch(str(decimal)), "numeric label differs from exact displayed payload")
        if prefill_available:
            require(type(row["prefill_abc_token_id"]) is int and row["prefill_abc_token_id"] == fmt.PREFILL_OPTIONS[gold],
                    "space-prefilled token label differs from the exact menu answer")
        output[identity] = OwnerView(family, assignment, order, position, gold, decimal, values[0], values,
                                     raw["foil_row"]["header_population"])
    return output


def letter_response(row, mode, view):
    """Grade strict constrained choice and unrestricted output independently."""
    require(prior.shape(row, "choice_logits top1_token_id"), "malformed letter score row")
    alphabet = OPTION_WORDS[mode]
    values, top = row["choice_logits"], row["top1_token_id"]
    require(type(values) is list and len(values) == 3 and prior.integer(top, 0, fmt.VOCAB_SIZE)
            and all(type(value) is float and math.isfinite(value) for value in values),
            "nonfinite or malformed native letter scores")
    for value in values:
        try:
            word = struct.pack("<f", value)
        except OverflowError as error:
            raise ValueError("letter score overflows binary32") from error
        require(struct.unpack("<f", word)[0] == value and word[:2] == b"\0\0",
                "letter score is not an exact promoted BF16 word")
    maxima = [index for index, score in enumerate(values) if score == max(values)]
    conforms = top in alphabet
    if conforms:
        require(top == min(alphabet[index] for index in maxima), "unrestricted letter contradicts the native argmax")
    choice = maxima[0] if len(maxima) == 1 else None
    unrestricted = alphabet.index(top) if conforms else None
    return Response(exact=unrestricted == view.gold_index, constrained=choice == view.gold_index,
                    conforms=conforms, chosen=choice, any_top=unrestricted)


def decimal_response(row, view, codec):
    """Grade one whole unrestricted greedy reply using the pinned decoder."""
    require(prior.shape(row, "generated_token_ids stop"), "malformed decimal score row")
    generated, stop = row["generated_token_ids"], row["stop"]
    require(type(generated) is list and 1 <= len(generated) <= fmt.MAX_NUMERIC_TOKENS
            and all(prior.integer(token, 0, fmt.VOCAB_SIZE) for token in generated)
            and type(stop) is str and stop in (*TERMINALS.values(), "token_cap")
            and not any(token in TERMINALS for token in generated[:-1]),
            "native decimal trace violates its exclusive terminal policy")
    computed_stop = TERMINALS.get(generated[-1], "token_cap")
    require(stop == computed_stop and (stop != "token_cap" or len(generated) == fmt.MAX_NUMERIC_TOKENS),
            "decimal worker stop or exact cap differs from its raw tokens")
    parsed, grammar = fmt.canonical_decimal(generated, codec)
    require(grammar in GRAMMAR_CODES and (grammar == "exact_integer_reply") == (parsed is not None),
            "decimal decoder disagrees with the fixed grammar")
    kind = "not_canonical_integer"
    if parsed is not None:
        if parsed == view.label_value:
            kind = "target"
        elif parsed in view.payload_values:
            kind = "other_menu_count"
        elif parsed == view.foil_value:
            kind = "unchanged_foil"
        else:
            kind = "other_integer"
    return Response(exact=kind == "target", token_count=len(generated), stop=stop, grammar=grammar,
                    numeric_kind=kind,
                    chose_factual_in_changed_view=(parsed == view.factual_value
                                                  if view.factual_value != view.label_value else None))


def summarized(rows, mode):
    rows = tuple(rows)
    exact = tally(row.exact for row in rows)
    if mode != fmt.DIRECT:
        top = Counter(prior.LETTERS[row.any_top] if row.any_top is not None else "other" for row in rows)
        choices = Counter(prior.LETTERS[row.chosen] if row.chosen is not None else "tie" for row in rows)
        return {
            "unrestricted_exact_first_token": exact,
            "strict_menu": tally(row.constrained for row in rows),
            "choice_token_conformity": tally(row.conforms for row in rows),
            "strict_menu_and_exact_first_token": tally(row.constrained and row.exact for row in rows),
            "unrestricted_top_counts": {key: top[key] for key in (*prior.LETTERS, "other")},
            "strict_menu_choice_counts": {key: choices[key] for key in (*prior.LETTERS, "tie")},
        }
    output_kind = Counter(row.numeric_kind for row in rows)
    grammar = Counter(row.grammar for row in rows)
    stops = Counter(row.stop for row in rows)
    return {
        "complete_exact_decimal": exact,
        "native_termination": tally(row.stop in TERMINALS.values() for row in rows),
        "canonical_integer": tally(row.grammar == "exact_integer_reply" for row in rows),
        "generation_stop_counts": {key: stops[key] for key in (*TERMINALS.values(), "token_cap")},
        "decimal_grammar_counts": {key: grammar[key] for key in GRAMMAR_CODES},
        "decimal_choice_counts": {key: output_kind[key] for key in NUMERIC_OUTCOMES},
        "factual_value_when_different_from_displayed_target": tally(row.chose_factual_in_changed_view
                                                                   for row in rows
                                                                   if row.chose_factual_in_changed_view is not None),
        "mean_generated_tokens_including_stop": fmean(row.token_count for row in rows),
    }


def paired_interval(differences, positions):
    """Preserve each whole family and all four equal-sized physical-position strata."""
    require(len(differences) == len(positions) == FAMILIES and set(positions) == set(TARGET_POSITIONS),
            "paired county widths/positions disappeared")
    differences = np.asarray(differences, dtype=np.float64)
    require(differences.shape == (FAMILIES,) and np.isfinite(differences).all(),
            "invalid fixed paired differences")
    totals = np.zeros(BOOTSTRAP_DRAWS, dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    for position in TARGET_POSITIONS:
        here = differences[np.asarray(positions) == position]
        require(here.shape == (6,), "paired bootstrap needs six counties per printed target position")
        totals += here[rng.integers(0, len(here), size=(BOOTSTRAP_DRAWS, len(here)))].sum(axis=1)
    low, high = np.quantile(totals/FAMILIES, (.025, .975))
    return [float(low), float(high)]


def format_summary(cells, mode, families):
    def views(assignments, orders=ORDERS, *, selected=families):
        return (cells[key] for key in product(selected, assignments, orders))

    def full(assignments, orders=ORDERS, field="exact"):
        return tally(all(getattr(row, field) for row in views(assignments, orders, selected=(family,)))
                     for family in families)

    all_assignments = tuple(range(6))
    output = {
        "all_views": summarized(views(all_assignments), mode),
        "complete_36_exact_families": full(all_assignments),
        "factual": {"exact_all_6_families": full((0,)), "views": summarized(views((0,)), mode)},
        "assigned": {"exact_all_30_families": full(tuple(range(1, 6))),
                     "views": summarized(views(tuple(range(1, 6))), mode)},
        "by_assignment": [{"assignment": n, "exact_all_6_families": full((n,)),
                           "views": summarized(views((n,)), mode)} for n in all_assignments],
        "by_payload_both_orbits": [full((n, n+3)) for n in range(3)],
        "by_order": [{"order": list(order), "exact_all_6_families": full(all_assignments, (order,)),
                      "views": summarized(views(all_assignments, (order,)), mode)} for order in ORDERS],
        "by_orbit": {name: {"exact_all_18_families": full(group),
                            "exact_all_3_assignments_by_order": [full(group, (order,)) for order in ORDERS],
                            "views": summarized(views(group), mode)} for name, group in GROUPS},
        "same_target_other_carriers": {"both_exact": tally(cells[family, index, order].exact
                                                          and cells[family, index+3, order].exact
                                                          for family, index, order in product(families, range(3), ORDERS))},
    }
    if mode != fmt.DIRECT:
        output["complete_36_strict_menu_families"] = full(all_assignments, field="constrained")
        for item, assignment in zip(output["by_assignment"], all_assignments, strict=True):
            item["strict_menu_all_6_families"] = full((assignment,), field="constrained")
    return output


def paired_report(cells, families, family_positions):
    all_assignments = tuple(range(6))
    groups = [(mode, fmt.ABC) for mode in (fmt.PREFILL, fmt.DIRECT) if mode in cells]
    if fmt.PREFILL in cells:
        groups.append((fmt.DIRECT, fmt.PREFILL))
    out = {}

    def summary(arm, comparison, field):
        typed = [[(getattr(cells[arm][family, assignment, order], field),
                   getattr(cells[comparison][family, assignment, order], field))
                  for assignment, order in product(all_assignments, ORDERS)] for family in families]
        pair_outcomes = {
            "arm_only": lambda a, b: a and not b, "comparator_only": lambda a, b: b and not a,
            "both": lambda a, b: a and b, "neither": lambda a, b: not a and not b,
        }

        def paired(tuples):
            return {key: tally(rule(a, b) for a, b in tuples) for key, rule in pair_outcomes.items()}

        def estimate(differences):
            return {"estimate": fmean(differences), "pointwise_95_interval": paired_interval(differences, family_positions)}

        complete = [(all(a for a, _ in rows), all(b for _, b in rows)) for rows in typed]
        return {"all_views_absolute_rate_difference": estimate([fmean(int(a)-int(b) for a, b in rows) for rows in typed]),
                "all_views_discordance": paired(tuple(pair for rows in typed for pair in rows)),
                "complete_family_absolute_rate_difference": estimate([int(a)-int(b) for a, b in complete]),
                "complete_family_discordance": paired(complete)}

    for arm, comparator in groups:
        out[f"{arm}_minus_{comparator}"] = {"exact_response": summary(arm, comparator, "exact")}
        if arm == fmt.PREFILL and comparator == fmt.ABC:
            out[f"{arm}_minus_{comparator}"].update(
                strict_menu=summary(arm, comparator, "constrained"),
                choice_token_conformity=summary(arm, comparator, "conforms"))
    return out


def reduce_formats(orientation, records, *, wire_ids, old_counties, prefill_available, codec):
    """Return safe results only. Inputs must arrive after independent file and scheduler checks."""
    owner = owner_views(orientation, old_counties, prefill_available)
    require(type(wire_ids) in (tuple, list) and tuple(wire_ids) == tuple(owner)
            and type(records) is list and len(records) == VIEWS
            and callable(getattr(codec, "decode_numeric_suffix", None)), "opaque native scoring roster changed")
    modes = FORMATS if prefill_available else (fmt.ABC, fmt.DIRECT)
    cells = {mode: {} for mode in modes}
    family_to_position = {}
    for identity, record in zip(wire_ids, records, strict=True):
        require(type(record) is dict and set(record) == {"id", *modes} and record["id"] == identity,
                "native formats, jointly qualified prefill arm, or view order differs")
        view = owner[identity]
        address = view.family, view.assignment, view.order
        family_to_position[view.family] = view.position
        for mode in modes:
            cells[mode][address] = (decimal_response(record[mode], view, codec) if mode == fmt.DIRECT
                                    else letter_response(record[mode], mode, view))
    families = tuple(sorted(family_to_position))
    positions = tuple(family_to_position[family] for family in families)
    require(Counter(positions) == dict.fromkeys(TARGET_POSITIONS, 6), "fixed balanced position shape changed")
    by_format = {}
    for mode, by_cell in cells.items():
        output = format_summary(by_cell, mode, families)
        output["by_target_position"] = [
            summarized((row for key, row in by_cell.items() if family_to_position[key[0]] == position), mode)
            for position in TARGET_POSITIONS
        ]
        if mode != fmt.DIRECT:
            output["by_expected_letter"] = {
                letter: summarized((by_cell[v.family, v.assignment, v.order] for v in owner.values()
                                    if v.gold_index == index), mode)
                for index, letter in enumerate(prior.LETTERS)
            }
        by_format[mode] = output
    return {
        "study": STUDY, "scope": SCORING_SCOPE, "formats_scored": list(modes),
        "prefill_available": prefill_available, "same_fixed_views_in_all_admitted_arms": True,
        "families": FAMILIES, "views_per_format": VIEWS, "families_per_target_position": [6]*4,
        "prior_county_reservations_verified_disjoint": len(old_counties),
        "exact_response_definition": {mode: ("unrestricted exact first option token" if mode != fmt.DIRECT
                                             else "complete exact canonical decimal with EOS or EOT")
                                      for mode in modes},
        "by_format": by_format,
        "paired_differences": paired_report(cells, families, positions),
        "paired_interval": {"kind": "descriptive pointwise percentile", "resampling_unit": "whole county",
                            "strata": "printed target position", "draws": BOOTSTRAP_DRAWS,
                            "seed": BOOTSTRAP_SEED, "pseudo_random_generator": "PCG64"},
        "engineering_threshold_nominated": False, "texas_role_authorized": False,
        "individual_records_exported": False,
    }
