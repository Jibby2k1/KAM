"""Validate already authenticated component tapes and erase article identifiers in summaries."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import re

import numpy as np

import component_statistics as plan


CORNERS = ("RR", "RS", "SR", "SS")
DIAGONALS = dict(zip(plan.HOSTS, ("RR", "SS"), strict=True))
BASE_FORWARDS = 24
SCORE_EPS = 32 * np.finfo(np.float64).eps
NORM_FIELDS = ("mixed_represented_add_frobenius", "x_donor_frobenius", "cast_u_donor_frobenius", "native_z_donor_frobenius")
RATIO = "native_z_over_sum_x_u_norms"
DOSE = ("row_count", "changed_rows", "frobenius", "radial_cosine")
CONTROLS = {"native_forwards": BASE_FORWARDS, "edited_component_forwards": 18,
            "same_source_diagonals_bitwise": True, "disjoint_group_union_words_exact": True,
            "cpu_native_crossed_words_exact": True, "post_block_union_self_word_checks": 2,
            "embedding_union_opposite_word_checks": 2, "archived_stock_summary_checks": 2,
            "archived_full_post_block_summary_checks": 6, "archived_embedding_union_summary_checks": 2,
            "unhooked_likelihood_word_checks": 0, "same_width_future_bank_checks": 0}


@dataclass(frozen=True)
class Article:
    opaque: str
    band: str
    target_tokens: int
    source_rows: tuple


def exact(value, keys):
    return type(value) is dict and set(value) == set(keys)


def same_tree(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def close(first, second):
    return math.isclose(first, second, rel_tol=2e-12, abs_tol=1e-12)


def number(value):
    return type(value) is float and math.isfinite(value)


def score(value, tokens):
    require(exact(value, ("mean", "first", "summed")) and all(number(x) and x <= 0. for x in value.values()),
            "invalid finite fixed-target log-likelihood summary")
    first, mean, total = (value[k] for k in ("first", "mean", "summed"))
    require(math.isclose(mean * tokens, total, rel_tol=SCORE_EPS, abs_tol=SCORE_EPS)
            and total <= first + SCORE_EPS * max(1., abs(first)) and (tokens != 1 or first == mean),
            "fixed-target likelihood summaries differ in effective token count")
    return mean


def checked_articles(articles):
    require(len(articles) == 2 * plan.ARTICLES_PER_BAND and all(isinstance(article, Article) for article in articles),
            "complete fixed article roster is required")
    order = []
    for i, case in enumerate(articles):
        require(type(case.opaque) is str and re.fullmatch(r"[0-9a-f]{64}", case.opaque)
                and case.band == plan.BANDS[i // plan.ARTICLES_PER_BAND]
                and type(case.target_tokens) is int and 1 <= case.target_tokens <= 32
                and type(case.source_rows) is tuple and len(case.source_rows) == 3
                and all(type(n) is int and n > 0 for n in case.source_rows), "article identity or role geometry differs")
        w, c, union = case.source_rows
        require(w == c and union == w + c, "source positions do not form the fixed matched disjoint bank sizes")
        order.append(case.opaque)
    require(len(set(order)) == len(order), "opaque article roster is duplicated")
    return tuple(order)


def check_dose(value, rows):
    require(exact(value, DOSE) and type(value["row_count"]) is int and value["row_count"] == rows
            and type(value["changed_rows"]) is int and 0 <= value["changed_rows"] <= rows,
            "source displacement has wrong immutable row coverage")
    frob, radial = value["frobenius"], value["radial_cosine"]
    require(number(frob) and frob >= 0. and (radial is None or number(radial) and -1. <= radial <= 1.)
            and (frob != 0. or radial is None) and (value["changed_rows"] > 0 or frob == 0.),
            "source displacement norm or radial angle is invalid")


def symmetric(first, second, *, radial=False):
    return (first["row_count"] == second["row_count"] and first["changed_rows"] == second["changed_rows"]
            and close(first["frobenius"], second["frobenius"])
            and (not radial or ((first["radial_cosine"] is None and second["radial_cosine"] is None)
                 or (first["radial_cosine"] is not None and second["radial_cosine"] is not None
                     and close(first["radial_cosine"], second["radial_cosine"])))))


def corners(row, prior, case):
    require(exact(row, ("id", "stock", "source_components", "geometry", "controls"))
            and exact(prior, ("id", "stock", "cuts")) and row["id"] == prior["id"] == case.opaque
            and same_tree(row["controls"], CONTROLS) and exact(row["stock"], plan.HOSTS)
            and exact(prior["stock"], plan.HOSTS) and same_tree(row["stock"], prior["stock"])
            and exact(row["source_components"], plan.BANKS) and exact(prior["cuts"], ("embedding", "post_block16")),
            "opaque article order, technical controls or archived host baselines differ")
    for cut in prior["cuts"].values():
        require(exact(cut, plan.HOSTS) and all(exact(cut[h], plan.BANKS) for h in plan.HOSTS),
                "old crossed host and bank roster differs")
    for index, host in enumerate(plan.HOSTS):
        score(row["stock"][host], case.target_tokens)
        other = plan.HOSTS[1-index]
        old_embed = prior["cuts"]["embedding"][host]["union"]
        require(exact(old_embed, ("score", "geometry")) and same_tree(old_embed["score"], row["stock"][other]),
                "archived embedding union does not reproduce opposite stock values")
    result = np.empty((3, 2, 2, 2), dtype=np.float64)
    old_post = prior["cuts"]["post_block16"]
    for g, group in enumerate(plan.BANKS):
        hosts = row["source_components"][group]
        require(exact(hosts, plan.HOSTS), "the true-host axis is incomplete")
        for h, host in enumerate(plan.HOSTS):
            values = hosts[host]
            old_edit = old_post[host][group]
            require(exact(values, CORNERS) and exact(old_edit, ("score", "geometry"))
                    and same_tree(values[DIAGONALS[host]], row["stock"][host])
                    and same_tree(values[DIAGONALS[plan.HOSTS[1-h]]], old_edit["score"]),
                    "source diagonals no longer replay the archived endpoints")
            for corner in CORNERS:
                x, u = (int(branch == "S") for branch in corner)
                result[g, h, x, u] = score(values[corner], case.target_tokens)
    return result


def physical(row, prior, case):
    geometry = row["geometry"]
    require(exact(geometry, plan.BANKS), "the physical bank roster is incomplete")
    metrics = {}
    for group, count in zip(plan.BANKS, case.source_rows, strict=True):
        bank = geometry[group]
        require(exact(bank, ("rows", *NORM_FIELDS, RATIO, "hosts")) and type(bank["rows"]) is int and bank["rows"] == count
                and all(number(bank[key]) and bank[key] >= 0. for key in NORM_FIELDS)
                and exact(bank["hosts"], plan.HOSTS), "invalid exact-bank geometry or dose row count")
        norm_sum = bank["x_donor_frobenius"] + bank["cast_u_donor_frobenius"]
        ratio = bank[RATIO]
        if norm_sum:
            require(number(ratio) and ratio >= 0. and close(ratio, bank["native_z_donor_frobenius"] / norm_sum),
                    "native output-to-component ratio disagrees with norms")
        else:
            require(ratio is None and bank["native_z_donor_frobenius"] == 0., "zero component dose has nonzero native norm")
        summary = {name: bank[name] for name in ("rows", *NORM_FIELDS, RATIO)}
        summary.update({key.replace("frobenius", "rms_row_l2"): bank[key] / math.sqrt(count) for key in NORM_FIELDS})
        metrics[group] = {"bank": summary, "hosts": {}}
        for index, host in enumerate(plan.HOSTS):
            host_cells = bank["hosts"][host]
            require(exact(host_cells, CORNERS), "incomplete physical crossed bank axes")
            metrics[group]["hosts"][host] = {}
            for name, cell in host_cells.items():
                diagonal = name == DIAGONALS[host]
                cross_fields = () if diagonal else ("edit_audit",)
                require(exact(cell, (*DOSE, "rms_row_l2", *cross_fields)), "corner displacement schema differs")
                public_geometry = {field: cell[field] for field in DOSE}
                check_dose(public_geometry, count)
                length = cell["rms_row_l2"]
                require(number(length) and close(length, cell["frobenius"] / math.sqrt(count)),
                        "represented row-RMS dose disagrees with Frobenius norm")
                if diagonal:
                    require(cell["changed_rows"] == 0 and cell["frobenius"] == 0., "planned true-host diagonal is nonzero")
                else:
                    audit = cell["edit_audit"]
                    require(exact(audit, ("group", "rows", "changed_outgoing_rows", "self_replay_exact"))
                            and audit["group"] == group and type(audit["rows"]) is int and audit["rows"] == count
                            and type(audit["changed_outgoing_rows"]) is int and audit["changed_outgoing_rows"] == cell["changed_rows"]
                            and type(audit["self_replay_exact"]) is bool
                            and (not audit["self_replay_exact"] or cell["changed_rows"] == 0),
                            "issued source-bank edit audit disagrees with planned physical geometry")
                if name == DIAGONALS[plan.HOSTS[1-index]]:
                    original = prior["cuts"]["post_block16"][host][group]["geometry"]
                    check_dose(original, count)
                    require(close(cell["frobenius"], bank["native_z_donor_frobenius"]) and symmetric(cell, original, radial=True),
                            "whole-bank displacement does not reproduce the archived shape")
                metrics[group]["hosts"][host][name] = {**public_geometry, "rms_row_l2": length,
                                                        "byte_identical_to_host": int(cell["changed_rows"] == 0)}
        first, second = (bank["hosts"][host] for host in plan.HOSTS)
        require(symmetric(first["SS"], second["RR"]), "opposite host directions disagree on the full native displacement")
    witness, control, union = (geometry[group] for group in plan.BANKS)
    for name in NORM_FIELDS:
        require(close(union[name], math.hypot(witness[name], control[name])), "a source norm loses the disjoint union identity")
    for host in plan.HOSTS:
        for corner in CORNERS:
            w, c, full = (bank["hosts"][host][corner] for bank in (witness, control, union))
            require(full["changed_rows"] == w["changed_rows"] + c["changed_rows"]
                    and close(full["frobenius"], math.hypot(w["frobenius"], c["frobenius"])),
                    "W and C edits fail the exact union count or norm relation")
    return metrics


def append_metrics(tree, row):
    for name, value in row.items():
        if type(value) is dict:
            append_metrics(tree.setdefault(name, {}), value)
        else:
            tree.setdefault(name, []).append(value)


def describe_physical(tree):
    result = {}
    for name, values in tree.items():
        if type(values) is dict:
            result[name] = describe_physical(values)
        else:
            observed = [value for value in values if value is not None]
            result[name] = {"article_fit_cells": len(values), "undefined_cells": len(values) - len(observed),
                            "zero_cells": sum(value == 0 for value in observed),
                            "mean": float(np.mean(observed)) if observed else None,
                            "min_median_p95_max": np.quantile(observed, [0., .5, .95, 1.]).tolist() if observed else None}
            if name == "byte_identical_to_host":
                result[name]["identical_cells"] = sum(observed)
    return result


def endpoint_mirrors(likelihoods, states):
    joint = likelihoods[..., 1, 1] - likelihoods[..., 0, 0]
    acquisition, loss = (joint[..., i] for i in range(2))
    rows = (("acquisition", acquisition), ("loss", loss), ("signed_transport", (acquisition + loss) / 2),
            ("host_neutral_drift", (acquisition - loss) / 2))
    return {f"{arm}:{age}": {group: {key: plan.strengths(values[:, :, i, g]) for key, values in rows}
                              for g, group in enumerate(plan.BANKS)} for i, (arm, age) in enumerate(states)}


def admit_scores(tapes, headers, prior_tapes, articles, *, branch):
    """Map preauthenticated opaque tapes into frozen array axes and safe geometry summaries."""
    require(branch in plan.STATES, "invalid sealed component branch")
    states = plan.STATES[branch]
    order = checked_articles(articles)
    selected = tuple((seed, arm, age) for seed in plan.SEEDS for arm, age in states)
    require(set(tapes) == set(headers) == set(prior_tapes) == set(selected), "selected branch tape roster is incomplete")
    values = np.empty((len(articles), len(plan.SEEDS), len(states), 3, 2, 2, 2), dtype=np.float64)
    physical_by_state = defaultdict(dict)
    for seed, arm, age in selected:
        key = (seed, arm, age)
        recorded, expected, old_rows = tapes[key], headers[key], prior_tapes[key]
        require(exact(recorded, (*expected, "rows")) and same_tree({k: recorded[k] for k in expected}, expected)
                and type(recorded["rows"]) is list and type(old_rows) is list
                and tuple(row.get("id") if type(row) is dict else None for row in recorded["rows"]) == order
                and tuple(row.get("id") if type(row) is dict else None for row in old_rows) == order,
                "tape manifest or private article order differs from the verified physical role")
        f, t = plan.SEEDS.index(seed), states.index((arm, age))
        for i, (case, row, prior) in enumerate(zip(articles, recorded["rows"], old_rows, strict=True)):
            values[i, f, t] = corners(row, prior, case)
            append_metrics(physical_by_state[f"{arm}:{age}"], physical(row, prior, case))
    return values, {label: describe_physical(table) for label, table in physical_by_state.items()}
