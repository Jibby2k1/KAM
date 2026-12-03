"""Aggregate the three sealed WikiSQL donor-order tapes without exporting rows."""

import argparse
import os
from pathlib import Path

import numpy as np

from donor_order import (
    CROSSING, HELD_PAIRS, LAYER, PROTOCOL, RECIPIENTS, SEEDS, STRICT_LAYOUT_SHA256,
    condition_record, finite_pair, signed_fact_estimands,
)
from native_intervene import is_digest, read_json
from residual_patch import owner_directory, write_json


BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 682119
ESTIMANDS = ("same_order_recipient_signed", "opposite_order_recipient_signed", "semantic_even", "label_odd")
AGREEMENTS = ("follows_donor_letter", "follows_remapped_value", "follows_donor_flash_choice")
OPPOSITE = ("same_fact_opposite_order", "opposite_fact_opposite_order")


def verified_condition(recorded, expected, donor, order, flash):
    if not finite_pair(recorded.get("raw_margins")):
        raise ValueError("a crossing has missing or nonfinite raw margins")
    rebuilt = condition_record(recorded["raw_margins"], expected, donor, order, flash)
    if any(recorded.get(field) != result for field, result in rebuilt.items()):
        raise ValueError("a crossing does not replay its donor role, option order or tie checks")
    return rebuilt


def key_rows(key):
    rows = key["rows"]
    if (len(rows) != HELD_PAIRS or len({row["id"] for row in rows}) != HELD_PAIRS
            or len({row["family"] for row in rows}) != HELD_PAIRS):
        raise ValueError("the paired units must be the 48 independent sealed source families")
    return rows


def check_tapes(tapes, layout_sha, key_sha, labels):
    if tuple(tape["seed"] for tape in tapes) != SEEDS:
        raise ValueError("ordered tapes from all three fixed fits are required")
    wires = {tape["layout_wire_sha256"] for tape in tapes}
    if len(wires) != 1 or not all(is_digest(pin) for pin in wires):
        raise ValueError("all fits must replay the same frozen wire")
    verified = []
    for tape in tapes:
        if (tape.get("protocol") != PROTOCOL or tape.get("layout_manifest_sha256") != layout_sha
                or tape.get("layout_key_sha256") != key_sha or tape.get("layer") != LAYER
                or tape.get("paired_components") != HELD_PAIRS
                or tape.get("exact_stock_and_same_world_patch_replay") is not True
                or not is_digest(tape.get("adapter_sha256"))
                or not str(tape.get("job_id")).isdecimal()):
            raise ValueError("unbound or incomplete donor-order tape")
        records = tape["records"]
        if len(records) != HELD_PAIRS:
            raise ValueError("the original 48-component denominator is required for every fit")
        fit = []
        for row, label in zip(records, labels, strict=True):
            expected = {world["role"]: world["expected"] for world in label["worlds"]}
            if (set(expected) != {"factual", "changed", "sham"}
                    or expected["factual"] not in ([0, 1], [1, 0])
                    or expected["factual"] != expected["sham"] or expected["factual"][::-1] != expected["changed"]
                    or row["id"] != label["id"] or row["family"] != label["family"] or row["expected"] != expected
                    or row["width"] != label["geometries"]["aligned_short"]["width"]
                    or row.get("exact_stock_and_same_world_patch_replay") is not True
                    or set(row["recipients"]) != set(RECIPIENTS)):
                raise ValueError("donor-order pairing does not match the sealed source key")
            flash = {role: row["recipients"][role]["flash"] for role in RECIPIENTS}
            if not all(finite_pair(margins) for margins in flash.values()):
                raise ValueError("each recipient needs two finite donor baseline margins")
            case = {"crossings": {}, "estimands": {}}
            for role, other in (("factual", "changed"), ("changed", "factual")):
                recipient = row["recipients"][role]
                if not finite_pair(recipient["protected"]) or set(recipient["conditions"]) != set(CROSSING):
                    raise ValueError("a recipient requires both baseline margins and all four crossings")
                conditions = {}
                for name, (different_fact, different_order) in CROSSING.items():
                    donor = other if different_fact else role
                    order = (1, 0) if different_order else (0, 1)
                    conditions[name] = verified_condition(recipient["conditions"][name], expected, donor, order, flash)
                estimands = signed_fact_estimands(conditions, role, expected)
                if estimands != recipient["estimands"]:
                    raise ValueError("stored donor-fact estimands do not reproduce")
                case["crossings"][role] = conditions
                case["estimands"][role] = estimands
            sham = row["source_sham_anchor"]
            if not finite_pair(sham.get("donor_flash_margins")):
                raise ValueError("the sham anchor lacks its exact donor baseline")
            sham = verified_condition(sham, expected, "sham", (0, 1), flash | {"sham": sham["donor_flash_margins"]})
            factual = case["crossings"]["factual"]["same_fact_same_order"]["raw_margins"]
            case["signed_sham"] = [(b - a) * (2 * y - 1)
                                   for a, b, y in zip(factual, sham["raw_margins"], expected["factual"], strict=True)]
            fit.append(case)
        verified.append(fit)
    return verified


def bootstrap_report(values, draws):
    """Average mirror and recipient first, then the three fixed fits."""
    data = np.asarray(values, dtype=np.float64)
    if data.shape != (len(SEEDS), HELD_PAIRS) or not np.isfinite(data).all():
        raise ValueError("a bootstrap measure needs the full fixed fit-by-question panel")
    by_question = data.mean(axis=0)
    estimates = by_question[draws].mean(axis=1)
    return {
        "mean": float(by_question.mean()),
        "paired_95_interval": np.quantile(estimates, (0.025, 0.975)).tolist(),
        "mean_by_seed": data.mean(axis=1).tolist(),
        "question_bootstrap_95_interval_by_seed": [
            np.quantile(values[draws].mean(axis=1), (0.025, 0.975)).tolist() for values in data
        ],
    }


def agreement_summary(fits, conditions):
    def conditions_in(fit):
        return [case["crossings"][role][name] for case in fit for role in RECIPIENTS for name in conditions]

    batches = [conditions_in(fit) for fit in fits]
    pairs = HELD_PAIRS * len(RECIPIENTS) * len(conditions)
    presentations = 2 * pairs
    if any(len(batch) != pairs for batch in batches):
        raise ValueError("agreement denominators dropped presentations")
    metrics = {}
    for metric in AGREEMENTS:
        correct = [sum(sum(item[metric]) for item in batch) for batch in batches]
        strict_both = [sum(all(item[metric]) for item in batch) for batch in batches]
        metrics[metric] = {
            "correct": sum(correct), "presentations": presentations * len(SEEDS),
            "fraction": sum(correct) / (presentations * len(SEEDS)),
            "correct_by_seed": correct, "presentations_per_seed": presentations,
            "fraction_by_seed": [count / presentations for count in correct],
            "both_mirrors_correct": sum(strict_both), "mirror_pairs": pairs * len(SEEDS),
            "both_mirrors_fraction": sum(strict_both) / (pairs * len(SEEDS)),
            "both_mirrors_correct_by_seed": strict_both, "mirror_pairs_per_seed": pairs,
        }
    return {
        "metrics": metrics,
        "patched_ties_by_seed": [sum(m == 0 for item in batch for m in item["raw_margins"]) for batch in batches],
        "donor_flash_ties_by_seed": [
            sum(m == 0 for item in batch for m in item["donor_flash_margins"]) for batch in batches
        ],
    }


def summarize(tapes, hashes, layout_sha, key_sha, labels):
    fits = check_tapes(tapes, layout_sha, key_sha, labels)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(HELD_PAIRS, size=(BOOTSTRAP_DRAWS, HELD_PAIRS))
    estimates = {}
    for name in ESTIMANDS:
        data = [[np.mean([case["estimands"][role][name] for role in RECIPIENTS]) for case in fit] for fit in fits]
        estimates[name] = bootstrap_report(data, draws)
    sham = bootstrap_report([[np.mean(case["signed_sham"]) for case in fit] for fit in fits], draws)
    return {
        "protocol": PROTOCOL, "layout_manifest_sha256": layout_sha, "layer": LAYER,
        "seeds": list(SEEDS), "jobs": [tape["job_id"] for tape in tapes],
        "adapter_sha256_by_seed": {str(tape["seed"]): tape["adapter_sha256"] for tape in tapes},
        "private_tape_sha256_by_seed": dict(zip(map(str, SEEDS), hashes, strict=True)),
        "paired_components": HELD_PAIRS, "recipient_worlds": list(RECIPIENTS),
        "exact_stock_and_same_world_patch_replay": True,
        "estimands": estimates, "source_sham_minus_factual_anchor": sham,
        "opposite_order_agreements": agreement_summary(fits, OPPOSITE),
        "opposite_order_agreements_by_condition": {name: agreement_summary(fits, (name,)) for name in OPPOSITE},
        "bootstrap": {
            "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
            "method": "paired whole-question percentile bootstrap with three fixed fits",
            "item_average": "equally average both recipient worlds and both mirrors within each fit",
        },
        "agreement_denominator": "all planned mirrors, both opposite-order arms, both recipients, all three fits",
        "tie_policy": "recipient ties and donor Flash ties are misses for the comparisons that require them",
        "scope": "transport of the same-table choice contrast under answer-row interchange; compatible with other "
                 "donor context or downstream pathways and does not identify abstract semantic encoding",
    }


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    stage = parser.parse_args().stage
    owner_directory(stage)
    manifest, layout_sha = read_json(stage / "short.safe.json")
    if layout_sha != STRICT_LAYOUT_SHA256:
        raise ValueError("the aggregate requires the exact strict source layout")
    key, key_sha = read_json(stage / "short.key.private.json", private=True)
    if key_sha != manifest["key_sha256"]:
        raise ValueError("strict source key does not match the sealed compact receipt")
    tapes, hashes = zip(*(read_json(stage / f"donor-order-{seed}.private.json", private=True) for seed in SEEDS),
                        strict=True)
    if any(tape["layout_wire_sha256"] != manifest["wire_sha256"] for tape in tapes):
        raise ValueError("a donor tape does not match the sealed compact token wire")
    payload = summarize(tapes, hashes, layout_sha, key_sha, key_rows(key))
    write_json(stage / "donor-order.safe.json", payload)


if __name__ == "__main__":
    main()
