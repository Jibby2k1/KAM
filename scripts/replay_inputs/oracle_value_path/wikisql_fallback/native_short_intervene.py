"""Conditional oracle replay on the independently qualified compact WikiSQL layout."""

import argparse
import json
import math
import os
from pathlib import Path
import stat

from native_intervene import (
    ARMS, BLOCK, HELD_PAIRS, LAYER, MATCH_FIELDS, SEEDS, SELF_ARMS, WORLDS,
    exact_logits, is_digest, raw_margins, read_json,
)


PROTOCOL = "kam-wikisql-compact-oracle-value-v1"
GATE_PROTOCOL = "kam-wikisql-compact-flash-v1"
LAYOUT_STUDY = "kam-wikisql-native-value-path-short-v1"
VIEW = "aligned_short"
ROUTE_BUDGET = 8


def admit_gate(gate, manifest_sha):
    if (gate.get("protocol") != GATE_PROTOCOL
            or gate.get("short_oracle_replay_authorized") is not True
            or gate.get("layout_manifest_sha256") != manifest_sha
            or tuple(gate.get("seeds", ())) != SEEDS or gate.get("held_pairs") != HELD_PAIRS):
        raise ValueError("compact intervention replay requires an authorized matching Flash competence gate")


def verify_edit(factual, altered, span, block_ids, width):
    if (len(span) != 2 or any(type(index) is not int for index in span)
            or not 0 <= span[0] < span[1] < width or span[1] - span[0] > 8):
        raise ValueError("compact fact edit has an invalid registered span")
    start, stop = span
    if block_ids != [start // BLOCK] or (stop - 1) // BLOCK != block_ids[0]:
        raise ValueError("compact edits must stay within their registered block")
    inside = list(range(start, stop))
    for before, after in zip(factual, altered, strict=True):
        changed = [i for i, (left, right) in enumerate(zip(before, after, strict=True)) if left != right]
        if changed != inside:
            raise ValueError("the compact prompt failed its exact edit-span replay")


def load_short_layout(manifest, wire, wire_sha, key, key_sha, parent, parent_sha):
    if (manifest.get("wire_sha256") != wire_sha or manifest.get("key_sha256") != key_sha
            or manifest.get("held_groups") != HELD_PAIRS
            or manifest.get("parent_layout_sha256") != parent_sha
            or parent.get("held_groups") != HELD_PAIRS):
        raise ValueError("the compact receipt does not bind the wire, key and parent source layout")
    for name in ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256"):
        if not is_digest(parent.get(name)) or manifest.get(name) != parent[name]:
            raise ValueError("compact source provenance differs from the frozen parent")
    if (manifest.get("study") != LAYOUT_STUDY or any(sheet.get("study") != LAYOUT_STUDY
            or len(sheet.get("rows", ())) != HELD_PAIRS for sheet in (wire, key))):
        raise ValueError("the complete 48-question compact owner wire and key are required")

    cases, expected_ids, seen_families = [], set(), set()
    for row, label in zip(wire["rows"], key["rows"], strict=True):
        case_id, family = row["id"], label["family"]
        if (case_id != label["id"] or not is_digest(case_id) or not is_digest(family)
                or case_id in expected_ids or family in seen_families):
            raise ValueError("unexpected compact row order or repeated input family")
        expected_ids.add(case_id)
        seen_families.add(family)
        worlds = label["worlds"]
        presentations = row["views"][VIEW]
        if (len(worlds) != 3 or len(presentations) != 3
                or {world["role"] for world in worlds} != set(WORLDS)
                or any(len(pair) != 2 for pair in presentations)):
            raise ValueError("the compact replay needs all worlds and both mirrored orders")
        width = len(presentations[0][0])
        if not 3 <= width < parent["width"] or any(len(ids) != width or any(type(token) is not int or token < 0 for token in ids)
                           for pair in presentations for ids in pair):
            raise ValueError("all compact token arrays within a case must have the same width")
        geometry = label["geometries"][VIEW]
        if geometry.get("width") != width or geometry.get("query_rows") != [width - 1]:
            raise ValueError("the compact final query does not match the sealed case width")
        expected = {world["role"]: world["expected"] for world in worlds}
        if (any(pair not in ([0, 1], [1, 0]) or any(type(target) is not int for target in pair)
                for pair in expected.values()) or expected["changed"] != expected["factual"][::-1]
                or expected["sham"] != expected["factual"]):
            raise ValueError("compact answer labels do not mirror and reverse only on the selected edit")
        eligible = geometry["native_eligible"]
        if type(eligible) is not bool:
            raise ValueError("compact physical geometry eligibility must be sealed")
        gold, sham, foil = (geometry[name] for name in ("gold_blocks", "sham_blocks", "foil_blocks"))
        if eligible:
            current = (width - 1) // BLOCK
            optional = range(1, current - 1)
            if (current + 1 <= ROUTE_BUDGET or len(gold) != 1 or len(sham) != 1 or gold == sham
                    or len(foil) < 5 or len(set(foil)) != len(foil)
                    or any(type(block) is not int or block not in optional for block in (*gold, *sham, *foil))
                    or not set(gold).issubset(geometry["evidence_blocks"])
                    or set(foil).intersection(geometry["evidence_blocks"])):
                raise ValueError("eligible compact carrier violates the sparse budget or fixed anchor geometry")
            pairs = {world["role"]: pair for world, pair in zip(worlds, presentations, strict=True)}
            verify_edit(pairs["factual"], pairs["changed"], geometry["gold_span"], gold, width)
            verify_edit(pairs["factual"], pairs["sham"], geometry["sham_span"], sham, width)
        cases.append({
            "id": case_id, "family": family, "width": width, "eligible": eligible, "gold": gold, "foil": foil,
            "worlds": [{"role": world["role"], "expected": world["expected"], "presentations": pair}
                       for world, pair in zip(worlds, presentations, strict=True)],
        })
    if sum(case["eligible"] for case in cases) != manifest.get("aligned_short_eligible_groups"):
        raise ValueError("compact source eligibility count differs from its committed owner key")
    return cases


def admit_reference(reference, seed, manifest_sha, cases):
    if (reference.get("protocol") != GATE_PROTOCOL or reference.get("seed") != seed
            or reference.get("layout_manifest_sha256") != manifest_sha
            or not is_digest(reference.get("adapter_sha256"))):
        raise ValueError("the compact Flash reference must bind the frozen fit and layout")
    margins = reference.get("native_short_margins")
    if not isinstance(margins, dict) or set(margins) != {case["id"] for case in cases}:
        raise ValueError("the compact Flash reference must cover the whole native roster")
    if any(len(worlds) != 3 or any(len(pair) != 2 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in pair)
                                  for pair in worlds) for worlds in margins.values()):
        raise ValueError("compact Flash reference requires finite margins in sealed world and mirror order")
    return margins


def score_world(model, stack, projection, baseline, tokens, case, flash_reference):
    import torch

    from eval_kam_pretrained import next_logits
    from intervention import OracleValueAttention, RouteIneligible

    def forward(ids, positions):
        return next_logits(model, stack, ids, torch.ones_like(ids, dtype=torch.bool),
                           projection=projection)[0]

    if tokens.shape != (2, case["width"]):
        raise ValueError("compact world was not issued at its exact unpadded batch shape")
    legacy = {}
    with baseline.installed():
        for mode in ("flash", "protected"):
            baseline.mode = mode
            legacy[mode] = forward(tokens, None)
    stock_margins = {mode: raw_margins(output) for mode, output in legacy.items()}
    if stock_margins["flash"] != flash_reference:
        raise ValueError("compact Flash did not reproduce independently scored competence margins exactly")
    if not case["eligible"]:
        return stock_margins, {}, "compact_layout_ineligible"

    hook = OracleValueAttention(model, layer=LAYER, query_rows=(case["width"] - 1,),
                                gold_blocks=case["gold"], foil_blocks=case["foil"], value_blocks=case["gold"])
    logits, audits = {}, {}
    try:
        with hook.installed():
            for arm in ARMS:
                output = hook.run(arm, tokens, forward=forward)
                logits[arm] = output
                if arm in legacy and not exact_logits(output, legacy[arm]):
                    raise ValueError(f"compact {arm} baseline failed exact hook replay")
                if hook.last_audit is not None:
                    audits[arm] = hook.last_audit
            for self_mode, reference in SELF_ARMS:
                output = hook.run(self_mode, tokens, forward=forward)
                if not hook.last_audit["value_self_exact"] or not exact_logits(output, logits[reference]):
                    raise ValueError("compact same-slot self replay failed exact head or terminal check")
    except RouteIneligible as error:
        return stock_margins, {}, str(error)
    if not all(audit["unselected_query_rows_exact"] for audit in audits.values()):
        raise ValueError("compact intervention changed an unregistered query row")
    gold_audit, sham_audit = audits["dense_value_oracle"], audits["dense_value_sham_same_route"]
    if (not sham_audit["same_oracle_route_for_value_sham"]
            or any(gold_audit[field] != sham_audit[field] for field in MATCH_FIELDS)):
        raise ValueError("compact value arms had different matched heads or retained block counts")
    return {arm: raw_margins(output) for arm, output in logits.items()}, audits, None


def score_case(model, stack, projection, baseline, case, flash_margins):
    import torch

    margins = {arm: {} for arm in ARMS}
    audits, expected, reasons = {}, {}, {}
    for index, world in enumerate(case["worlds"]):
        role = world["role"]
        tokens = torch.tensor(world["presentations"], dtype=torch.long, device="cuda")
        result, audits[role], reason = score_world(model, stack, projection, baseline,
                                                   tokens, case, flash_margins[index])
        if reason is not None:
            reasons[role] = reason
        expected[role] = world["expected"]
        for arm, values in result.items():
            margins[arm][role] = values

    stock = ("flash", "protected")
    used = stock if reasons else ARMS
    signed = {arm: {role: [margin if target == 1 else -margin
                           for margin, target in zip(margins[arm][role], expected[role], strict=True)]
                    for role in WORLDS}
              for arm in used}
    tags = {"id": case["id"], "family": case["family"], "width": case["width"], "expected": expected}
    baseline_record = tags | {
        "raw_margins": {arm: margins[arm] for arm in stock},
        "signed_margins": {arm: signed[arm] for arm in stock},
    }
    if reasons:
        return None, baseline_record, reasons
    record = tags | {
        "raw_margins": margins, "signed_margins": signed, "audits": audits,
        "strict_follow": {arm: all(margin > 0 for role in ("factual", "changed") for margin in values[role])
                          for arm, values in signed.items()},
        "sham_specificity": {arm: all(margin > 0 for margin in values["sham"])
                             for arm, values in signed.items()},
    }
    return record, baseline_record, {}


def run(args):
    stage = args.stage
    metadata = stage.stat()
    if (stage.is_symlink() or not stat.S_ISDIR(metadata.st_mode)
            or metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077):
        raise ValueError("a real owner-only compact replay stage is required")
    output = stage / f"short-intervention-{args.seed}.private.json"
    if output.exists() or output.is_symlink():
        raise ValueError("compact replay tape already exists")

    manifest, manifest_sha = read_json(stage / "short.safe.json")
    gate, gate_sha = read_json(stage / "short_competence.safe.json")
    admit_gate(gate, manifest_sha)
    parent, parent_sha = read_json(args.parent_layout_manifest or stage / "layout.safe.json")
    wire, wire_sha = read_json(stage / "short.wire.private.json", private=True)
    key, key_sha = read_json(stage / "short.key.private.json", private=True)
    cases = load_short_layout(manifest, wire, wire_sha, key, key_sha, parent, parent_sha)
    reference_path = args.competence_reference or stage / f"short_competence-{args.seed}.private.json"
    reference, reference_sha = read_json(reference_path, private=True)
    flash_margins = admit_reference(reference, args.seed, manifest_sha, cases)

    import torch

    from kam_backbone_block_attention import BLOCK as native_block, BUDGET as native_budget
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention

    if native_block != BLOCK or native_budget != ROUTE_BUDGET:
        raise ValueError("compact geometry does not match the native routing constants")
    if not torch.cuda.is_available():
        raise ValueError("compact replay requires the native HPG CUDA path")
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, baseline = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            WindowAttention, position_train=True)
        if adapter != reference["adapter_sha256"]:
            raise ValueError("native checkpoint differs from the compact competence fit")
        records, baseline_records, unavailable = [], [], {}
        for case in cases:
            result, stock, reasons = score_case(model, stack, projection, baseline, case, flash_margins[case["id"]])
            baseline_records.append(stock)
            if reasons:
                unavailable[case["id"]] = reasons
            else:
                records.append(result)
            if len(baseline_records) % 8 == 0:
                print(f"{len(baseline_records)} compact WikiSQL cases replayed", flush=True)

    widths = [case["width"] for case in cases]
    tape = {
        "protocol": PROTOCOL, "seed": args.seed, "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "adapter_sha256": adapter, "adapter_protocol": identity["protocol"],
        "layout_manifest_sha256": manifest_sha, "parent_layout_sha256": parent_sha,
        "layout_wire_sha256": wire_sha, "layout_key_sha256": key_sha,
        "competence_gate_sha256": gate_sha, "competence_reference_sha256": reference_sha,
        "layer": LAYER, "layout_view": VIEW, "native_width_range": [min(widths), max(widths)],
        "planned": len(cases), "job_id": os.environ.get("SLURM_JOB_ID"),
        "source_geometry_eligible": sum(case["eligible"] for case in cases),
        "records": records, "baseline_records": baseline_records,
        "unavailable": list(unavailable), "unavailable_reasons": unavailable,
        "exact_platform_baselines": True,
    }
    with output.open("x") as handle:
        json.dump(tape, handle, allow_nan=False, sort_keys=True, separators=(",", ":"))
        handle.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--parent-layout-manifest", type=Path)
    parser.add_argument("--competence-reference", type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
