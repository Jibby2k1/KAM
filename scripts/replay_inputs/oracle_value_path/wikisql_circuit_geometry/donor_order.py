"""Cross the Flash donor fact and option order at one WikiSQL answer boundary."""

import argparse
import math
import os
from pathlib import Path

from native_intervene import HELD_PAIRS, SEEDS, WORLDS, raw_margins, read_json
from native_short_intervene import admit_gate, admit_reference, load_short_layout
from residual_patch import (
    PROTOCOL as RESIDUAL_PROTOCOL, STRICT_LAYOUT_SHA256, adapter_map, admit_protected,
    owner_directory, run_tapped, same_words, write_json,
)


PROTOCOL = "kam-wikisql-strict-donor-order-v1"
LAYER = 24
RECIPIENTS = ("factual", "changed")
CROSSING = {
    "same_fact_same_order": (False, False),
    "opposite_fact_same_order": (True, False),
    "same_fact_opposite_order": (False, True),
    "opposite_fact_opposite_order": (True, True),
}


def finite_pair(values):
    return isinstance(values, list) and len(values) == 2 and all(
        type(value) in (int, float) and math.isfinite(value) for value in values)


def admit_residual(tape, seed, layout_sha, adapter_sha, cases, flash_raw, protected_raw):
    if (tape.get("protocol") != RESIDUAL_PROTOCOL or tape.get("seed") != seed
            or tape.get("layout_manifest_sha256") != layout_sha
            or tape.get("adapter_sha256") != adapter_sha or tape.get("planned") != HELD_PAIRS
            or tape.get("stock_and_self_replay_exact") is not True or LAYER not in tape.get("layers", ())):
        raise ValueError("registered same-world patch does not match the strict layout and frozen fit")
    records = tape["records"]
    index = {row["id"]: row for row in records}
    if len(records) != HELD_PAIRS or len(index) != HELD_PAIRS or set(index) != {case["id"] for case in cases}:
        raise ValueError("same-world residual reference does not cover the entire sealed roster")

    checks = {}
    for case in cases:
        item = case["id"]
        record = index[item]
        expected = {world["role"]: world["expected"] for world in case["worlds"]}
        if (record["width"] != case["width"] or record["family"] != case["family"]
                or record["expected"] != expected or set(record["raw_margins"]) != set(WORLDS)):
            raise ValueError("same-world residual reference lost its world, family or width commitment")
        checks[item] = {}
        for position, world in enumerate(case["worlds"]):
            role = world["role"]
            margins = record["raw_margins"][role]
            if margins["flash"] != flash_raw[item][position] or margins["protected"] != protected_raw[item][role]:
                raise ValueError("stock references disagree between prior strict tapes")
            values = margins["layers"][str(LAYER)]["answer"]
            if not finite_pair(values):
                raise ValueError("the same-world answer patch needs finite prior raw margins")
            checks[item][role] = values
    return checks


def donor_geometry(cases, owner_key):
    """Check the donor crossing changes option order only after the table."""
    for case, labels in zip(cases, owner_key["rows"], strict=True):
        if case["id"] != labels["id"] or not case["eligible"]:
            raise ValueError("the crossing requires the complete strict source roster")
        geometry = labels["geometries"]["aligned_short"]
        stop = geometry["question_start"]
        worlds = [world["presentations"] for world in case["worlds"]]
        if any(pair[0][:stop] != pair[1][:stop] or pair[0] == pair[1] for pair in worlds):
            raise ValueError("source mirrors must only change tokens after the table")
        if len({ids[-1] for pair in worlds for ids in pair}) != 1:
            raise ValueError("recipient and donor must share the final answer token")


def condition_record(raw, expected, donor_role, donor_indices, flash_margins):
    donor_expected = [expected[donor_role][index] for index in donor_indices]
    remapped_expected = expected[donor_role]
    choice = [int(margin > 0) if margin != 0 else None for margin in raw]
    donor_flash = [flash_margins[donor_role][index] for index in donor_indices]
    donor_flash_choice = [int(margin > 0) if margin != 0 else None for margin in donor_flash]
    return {
        "raw_margins": raw,
        "donor_role": donor_role,
        "donor_mirror_indices": list(donor_indices),
        "donor_expected": donor_expected,
        "recipient_remapped_expected": remapped_expected,
        "donor_flash_margins": donor_flash,
        "follows_donor_letter": [x == y for x, y in zip(choice, donor_expected, strict=True)],
        "follows_remapped_value": [x == y for x, y in zip(choice, remapped_expected, strict=True)],
        "follows_donor_flash_choice": [x is not None and x == y
                                       for x, y in zip(choice, donor_flash_choice, strict=True)],
    }


def signed_fact_estimands(conditions, recipient_role, expected):
    factual_relation, changed_relation = ("same_fact", "opposite_fact") if recipient_role == "factual" else (
        "opposite_fact", "same_fact")
    signs = [2 * letter - 1 for letter in expected["changed"]]
    result = []
    for order in ("same_order", "opposite_order"):
        factual = conditions[f"{factual_relation}_{order}"]["raw_margins"]
        changed = conditions[f"{changed_relation}_{order}"]["raw_margins"]
        result.append([(b - a) * sign for a, b, sign in zip(factual, changed, signs, strict=True)])
    same, opposite = result
    return {
        "same_order_recipient_signed": same,
        "opposite_order_recipient_signed": opposite,
        "semantic_even": [(a + b) / 2 for a, b in zip(same, opposite, strict=True)],
        "label_odd": [(a - b) / 2 for a, b in zip(same, opposite, strict=True)],
    }


def score_case(model, stack, projection, attention, attached, case, flash_raw, protected_raw, reference):
    import torch

    from eval_kam_pretrained import next_logits

    width = case["width"]
    rows, site = (width - 1,), {LAYER: (width - 1,)}
    expected = {world["role"]: world["expected"] for world in case["worlds"]}
    tokens = {world["role"]: torch.tensor(world["presentations"], dtype=torch.long, device="cuda")
              for world in case["worlds"]}
    fixed_flash = {world["role"]: flash_raw[i] for i, world in enumerate(case["worlds"])}
    states, stocks = {}, {}
    with attention.installed():
        for role, pair in tokens.items():
            if pair.shape != (2, width):
                raise ValueError("the donor experiment requires the exact unpadded mirror batch")
            states[role], stocks[role] = {}, {}

            def capture():
                return next_logits(model, stack, pair, torch.ones_like(pair, dtype=torch.bool),
                                   projection=projection)[0]

            for mode, prior in (("flash", fixed_flash[role]), ("protected", protected_raw[role])):
                attention.mode = mode
                reference_logits = capture()
                stocks[role][mode] = raw_margins(reference_logits)
                if stocks[role][mode] != prior:
                    raise ValueError(f"{mode} stock margins did not reproduce the exact prior reference")
                observed_logits, bank, _ = run_tapped(model, attached, site, capture)
                if not same_words(reference_logits, observed_logits):
                    raise ValueError(f"tap changed the {mode} stock logit words")
                states[role][mode] = bank[LAYER]

        attention.mode = "protected"
        recipients = {}
        for recipient, other in (("factual", "changed"), ("changed", "factual")):
            pair = tokens[recipient]
            frozen_recipient = states[recipient]["protected"]

            def forward():
                return next_logits(model, stack, pair, torch.ones_like(pair, dtype=torch.bool),
                                   projection=projection)[0]

            def issue(sender, flipped):
                order = (1, 0) if flipped else (0, 1)
                donor = states[sender]["flash"].flip(0) if flipped else states[sender]["flash"]
                logits, _, audit = run_tapped(model, attached, site, forward,
                                              edit=(LAYER, rows, donor, frozen_recipient))
                if not all(audit.get(flag) is True for flag in
                           ("unrelated_rows_exact", "prior_adapter_ingress_exact", "suffix_ingress_exact")):
                    raise AssertionError("single-site answer patch failed its exact local checks")
                return condition_record(raw_margins(logits), expected, sender, order, fixed_flash)

            conditions = {name: issue(other if cross_fact else recipient, cross_order)
                          for name, (cross_fact, cross_order) in CROSSING.items()}
            anchor = conditions["same_fact_same_order"]["raw_margins"]
            if anchor != reference[recipient]:
                raise ValueError("the registered same-world Flash answer-patch margins did not replay exactly")
            recipients[recipient] = stocks[recipient] | {
                "conditions": conditions,
                "estimands": signed_fact_estimands(conditions, recipient, expected),
            }
            if recipient == "factual":
                sham = issue("sham", False)

    return {"id": case["id"], "family": case["family"], "width": width, "expected": expected,
            "recipients": recipients, "source_sham_anchor": sham,
            "exact_stock_and_same_world_patch_replay": True}


def summarize_seed(records):
    summary = {}
    for recipient in RECIPIENTS:
        summary[recipient] = {}
        for condition in CROSSING:
            values = [row["recipients"][recipient]["conditions"][condition] for row in records]
            metrics = {}
            for metric in ("follows_donor_letter", "follows_remapped_value", "follows_donor_flash_choice"):
                panels = [value[metric] for value in values]
                hits = sum(sum(pair) for pair in panels)
                matches = sum(all(pair) for pair in panels)
                metrics[metric] = {
                    "presentations": 2 * len(panels), "correct_presentations": hits,
                    "presentation_fraction": hits / (2 * len(panels)),
                    "paired_components": len(panels), "both_orders_correct": matches,
                    "both_orders_fraction": matches / len(panels),
                }
            summary[recipient][condition] = metrics
    return summary


def run(args):
    stage = args.stage
    owner_directory(stage)
    destination = stage / f"donor-order-{args.seed}.private.json"
    if destination.exists() or destination.is_symlink():
        raise ValueError("a donor order tape already exists")
    manifest, layout_sha = read_json(stage / "short.safe.json")
    if layout_sha != STRICT_LAYOUT_SHA256:
        raise ValueError("donor crossing requires the exact strict-six-foil WikiSQL parent")
    gate, gate_sha = read_json(stage / "short_competence.safe.json")
    admit_gate(gate, layout_sha)
    parent, parent_sha = read_json(stage / "layout.safe.json")
    wire, wire_sha = read_json(stage / "short.wire.private.json", private=True)
    key, key_sha = read_json(stage / "short.key.private.json", private=True)
    cases = load_short_layout(manifest, wire, wire_sha, key, key_sha, parent, parent_sha)
    donor_geometry(cases, key)

    flash_path = args.competence_reference or stage / f"short_competence-{args.seed}.private.json"
    protected_path = args.protected_reference or stage / f"short-intervention-{args.seed}.private.json"
    residual_path = args.residual_reference or stage / f"residual-patch-{args.seed}.private.json"
    flash, flash_sha = read_json(flash_path, private=True)
    protected, protected_sha = read_json(protected_path, private=True)
    residual, residual_sha = read_json(residual_path, private=True)
    flash_raw = admit_reference(flash, args.seed, layout_sha, cases)
    protected_raw = admit_protected(protected, args.seed, layout_sha, flash["adapter_sha256"], cases)
    same_world_raw = admit_residual(residual, args.seed, layout_sha, flash["adapter_sha256"],
                                    cases, flash_raw, protected_raw)

    import torch

    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention

    if not torch.cuda.is_available():
        raise ValueError("the donor crossing requires the native HPG CUDA path")
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, attention = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            WindowAttention, position_train=True)
        if adapter != flash["adapter_sha256"]:
            raise ValueError("the loaded endpoint fit differs from the strict reference")
        attached = adapter_map(model, stack)
        records = []
        for case in cases:
            item = case["id"]
            records.append(score_case(model, stack, projection, attention, attached, case,
                                      flash_raw[item], protected_raw[item], same_world_raw[item]))
            if len(records) % 8 == 0:
                print(f"{len(records)} donor-order cases replayed", flush=True)

    write_json(destination, {
        "protocol": PROTOCOL, "seed": args.seed, "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "adapter_sha256": adapter, "adapter_protocol": identity["protocol"],
        "layout_manifest_sha256": layout_sha, "parent_layout_sha256": parent_sha,
        "layout_wire_sha256": wire_sha, "layout_key_sha256": key_sha,
        "competence_gate_sha256": gate_sha, "flash_reference_sha256": flash_sha,
        "protected_reference_sha256": protected_sha, "residual_reference_sha256": residual_sha,
        "layer": LAYER, "paired_components": len(records), "job_id": os.environ.get("SLURM_JOB_ID"),
        "records": records, "acceptance": summarize_seed(records),
        "exact_stock_and_same_world_patch_replay": True,
        "scope": "Same-table semantic value only. The option-mirror cross distinguishes transport of "
                 "the value remapped by the recipient from transport of a donor response letter. "
                 "A full residual swap can preserve other donor context, and cannot show abstract "
                 "semantic encoding, necessity, or unique computation in the ordinary model.",
    })


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("competence-reference", "protected-reference", "residual-reference"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
