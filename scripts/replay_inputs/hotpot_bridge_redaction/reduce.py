"""Reduce complete paired author-link and same-width sham redactions."""

from collections import Counter
from math import isfinite
import re

import numpy as np

STOCK = "untouched"
SEEDS = (731201, 731211, 731221)
ARMS = ("top4-linear", "top4-silu")
AGES = (64, 128, 192, 256)
CONDITIONS = ("stock", "link", "sham")
COHORTS = ("linked", "unlinked")
BOOTSTRAP_SEED = 741177
DRAWS = 8192
METRICS = ("bridge_selectivity", "link_drop", "sham_drop", "order_effect_difference",
           "bridge_selectivity_gold_A", "bridge_selectivity_gold_B",
           "link_order_gap_change", "sham_order_gap_change")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expect_run_keys():
    return {STOCK, *(f"{seed}:{arm}:{age}" for seed in SEEDS for arm in ARMS for age in AGES)}


def orient(keys):
    families = {}
    for row in keys:
        require(type(row) is dict and set(row) == {"id", "family", "condition", "gold_slot", "cohort"}
                and all(type(row[key]) is str and re.fullmatch(r"[0-9a-f]{64}", row[key]) for key in ("id", "family"))
                and row["condition"] in CONDITIONS and row["cohort"] in COHORTS
                and type(row["gold_slot"]) is int and row["gold_slot"] in (0, 1), "invalid owner orientation")
        state = families.setdefault(row["family"], {"cohort": row["cohort"], "keys": {}})
        address = (row["condition"], row["gold_slot"])
        require(state["cohort"] == row["cohort"] and address not in state["keys"], "duplicate or inconsistent mirrored cell")
        state["keys"][address] = row["id"]
    required = {(condition, slot) for condition in CONDITIONS for slot in (0, 1)}
    require(bool(families) and all(set(row["keys"]) == required for row in families.values())
            and len({row["id"] for row in keys}) == len(keys), "incomplete or repeated owner family")
    return families


def audit_wire(families, tokens, redaction):
    keys = {opaque for row in families.values() for opaque in row["keys"].values()}
    require(set(tokens) == keys, "worker and owner input rosters differ")
    for family in families.values():
        cells = family["keys"]
        positions_by_slot = []
        stocks = []
        for slot in (0, 1):
            stock, link, sham = (tokens[cells[name, slot]] for name in CONDITIONS)
            require(all(type(view) is list and view and all(type(x) is int and x >= 0 for x in view)
                        for view in (stock, link, sham)), "invalid native input word tape")
            edited = []
            for words in (link, sham):
                require(len(stock) == len(words), "redaction changed prompt width")
                positions = tuple(i for i, (before, after) in enumerate(zip(stock, words, strict=True)) if before != after)
                require(bool(positions) and positions == tuple(range(positions[0], positions[-1]+1))
                        and all(words[i] == redaction for i in positions), "redaction changed an unauthorized token word")
                edited.append(positions)
            require(len(edited[0]) == len(edited[1]) and not set(edited[0]) & set(edited[1]),
                    "bridge and sham must be disjoint and same-dose")
            positions_by_slot.append(edited)
            stocks.append(stock)
        end = max(i for span in positions_by_slot[0] for i in span)+1
        require(positions_by_slot[0] == positions_by_slot[1] and stocks[0][:end] == stocks[1][:end]
                and stocks[0] != stocks[1] and all(len(stock) > end for stock in stocks),
                "bridge and sham must edit the same earlier positions under both orders")


def validate_option_words(rows, keys):
    require(type(rows) is dict and rows.keys() == keys and all(type(data) is list and len(data) == 2
            and all(type(x) in (int, float) and isfinite(x) for x in data) for data in rows.values()),
            "opaque option-score tape is incomplete or nonfinite")


def load_scores(scores, families):
    keys = {opaque for row in families.values() for opaque in row["keys"].values()}
    require(set(scores) == expect_run_keys(), "incomplete frozen checkpoint grid")
    values = {}
    for model, rows in scores.items():
        validate_option_words(rows, keys)
        values[model] = np.asarray([
            [[rows[family["keys"][name, slot]][slot] - rows[family["keys"][name, slot]][1-slot]
              for slot in (0, 1)] for name in CONDITIONS] for family in families.values()
        ], dtype=np.float64)
    return values


def features(margins):
    stock, link, sham = np.moveaxis(margins, -2, 0)
    link_drop, sham_drop = stock-link, stock-sham
    selectivity = sham-link
    require(np.allclose(link_drop-sham_drop, selectivity, rtol=0, atol=1e-10), "redaction contrast changed")
    stock_gap = abs(stock[:, 0]-stock[:, 1])/2
    return np.stack((selectivity.mean(axis=1), link_drop.mean(axis=1), sham_drop.mean(axis=1),
                     selectivity[:, 0]-selectivity[:, 1], selectivity[:, 0], selectivity[:, 1],
                     abs(link[:, 0]-link[:, 1])/2-stock_gap,
                     abs(sham[:, 0]-sham[:, 1])/2-stock_gap), axis=-1)


def means(values, pick):
    return dict(zip(METRICS, values[pick].mean(axis=0).tolist(), strict=True))


def describe(margins, pick):
    panel = margins[pick]
    return {name: {"mean_gold_margin": float(panel[:, i].mean()),
                   "strict_accuracy": float((panel[:, i] > 0).all(axis=1).mean()),
                   "mean_based_accuracy": float((panel[:, i].mean(axis=1) > 0).mean())}
            for i, name in enumerate(CONDITIONS)}


def summarize(keys, tokens, scores, redaction):
    families = orient(keys)
    audit_wire(families, tokens, redaction)
    values = load_scores(scores, families)
    groups = np.array([family["cohort"] for family in families.values()])
    strata = tuple(np.flatnonzero(groups == name) for name in COHORTS)
    require(all(len(group) for group in strata), "the locked mixed source must represent both link strata")
    stock = features(values[STOCK])
    measured = {key: features(margins) for key, margins in values.items() if key != STOCK}
    interaction = np.stack([
        (measured[f"{seed}:top4-silu:256"]-measured[f"{seed}:top4-silu:64"])
        - (measured[f"{seed}:top4-linear:256"]-measured[f"{seed}:top4-linear:64"])
        for seed in SEEDS
    ])
    primary = interaction[:, :, 0].mean(axis=0)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = sum(primary[rng.choice(group, size=(DRAWS, len(group)))].sum(axis=1) for group in strata) / len(groups)
    bounds = np.quantile(draws, (.025, .975)).tolist()
    result = {"families_by_cohort": dict(Counter(groups)), "primary": {
        "term": "late_minus_early_silu_minus_linear_bridge_selectivity", "mean_logits": float(primary.mean()),
        "ci95": bounds, "by_seed": dict(zip(SEEDS, interaction[..., 0].mean(axis=1).tolist(), strict=True)),
        "draws": DRAWS, "seed": BOOTSTRAP_SEED}, "panels": {}}
    for name, pick in zip(("all", *COHORTS), (np.arange(len(groups)), *strata), strict=True):
        result["panels"][name] = {"families": len(pick), "untouched": means(stock, pick),
            "untouched_choices": describe(values[STOCK], pick), "architecture_interaction": means(interaction.mean(axis=0), pick),
            "by_fit": {key: {"contrasts": means(panel, pick), "choices": describe(values[key], pick)}
                       for key, panel in measured.items()}}
    return result
