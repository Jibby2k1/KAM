"""Conditionally replay the frozen WikiSQL address and value interventions.

This program reads an authorized gold Flash competence receipt before it
imports the GPU runner. It writes only an owner-private, per-seed tape.
"""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat


PROTOCOL = "kam-wikisql-native-oracle-value-v1"
GATE_PROTOCOL = "kam-wikisql-gold-flash-v1"
LAYOUT_STUDY = "kam-wikisql-native-value-path-8k-v1"
SEEDS = (731201, 731211, 731221)
HELD_PAIRS = 48
WIDTH = 8192
BLOCK = 64
LAYER = 24
WORLDS = ("factual", "changed", "sham")
ARMS = ("flash", "protected", "oracle", "sham", "dense_value_oracle", "dense_value_sham_same_route")
SELF_ARMS = (("value_self_oracle", "oracle"), ("value_self_sham_same_route", "oracle"),
             ("value_self_sham", "sham"))
MATCH_FIELDS = ("matched_value_head_rows", "unmatched_value_head_rows", "paired_value_blocks")


def read_json(path, *, private=False):
    metadata = path.stat()
    if path.is_symlink() or not stat.S_ISREG(metadata.st_mode):
        raise ValueError("a real input file is required")
    if private and (metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077):
        raise ValueError("private data must be in an owner-only input file")
    content = path.read_bytes()
    return json.loads(content), sha256(content).hexdigest()


def admit_gate(gate, layout_manifest_sha256):
    if (gate.get("protocol") != GATE_PROTOCOL or gate.get("oracle_replay_authorized") is not True
            or gate.get("layout_manifest_sha256") != layout_manifest_sha256
            or tuple(gate.get("seeds", ())) != SEEDS or gate.get("held_pairs") != HELD_PAIRS):
        raise ValueError("the frozen WikiSQL layout lacks an authorized gold Flash competence receipt")


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def verify_span(left, edited, span, blocks):
    if (len(span) != 2 or any(type(position) is not int for position in span)
            or not 0 <= span[0] < span[1] < WIDTH or span[1] - span[0] > 8):
        raise ValueError("sealed fact edit span is outside the declared geometry")
    if blocks != [span[0] // BLOCK] or span[0] // BLOCK != (span[1] - 1) // BLOCK:
        raise ValueError("sealed fact edit is not contained in its declared block")
    expected_changes = list(range(*span))
    for original_order, altered_order in zip(left, edited, strict=True):
        observed = [i for i, (a, b) in enumerate(zip(original_order, altered_order, strict=True)) if a != b]
        if observed != expected_changes:
            raise ValueError("the native prompt changed outside its sealed fact edit span")


def load_layout(manifest, wire, wire_sha, key, key_sha):
    if (manifest.get("study") != LAYOUT_STUDY or manifest.get("width") != WIDTH
            or manifest.get("held_groups") != HELD_PAIRS
            or manifest.get("wire_sha256") != wire_sha or manifest.get("key_sha256") != key_sha
            or not all(is_digest(manifest.get(name)) for name in
                       ("source_receipt_sha256", "source_wire_sha256", "source_key_sha256", "tokenizer_sha256"))):
        raise ValueError("the layout manifest does not commit to the native owner wire and key")
    if any(blob.get("study") != LAYOUT_STUDY or blob.get("width") != WIDTH
           or len(blob.get("rows", ())) != HELD_PAIRS for blob in (wire, key)):
        raise ValueError("the complete frozen native 48-question wire and key are required")

    cases, seen_ids, seen_families = [], set(), set()
    for row, labels in zip(wire["rows"], key["rows"], strict=True):
        item, family = row["id"], labels["family"]
        if (item != labels["id"] or not is_digest(item) or not is_digest(family)
                or item in seen_ids or family in seen_families):
            raise ValueError("unexpected native case order, ID or repeated source family")
        seen_ids.add(item)
        seen_families.add(family)
        worlds = row["views"]["native_8k"]
        targets = labels["worlds"]
        if (len(worlds) != 3 or len(targets) != 3
                or {target["role"] for target in targets} != set(WORLDS)):
            raise ValueError("native prompts must contain all three sealed worlds")
        if any(len(pair) != 2 or any(len(view) != WIDTH or any(
                type(token) is not int or token < 0 for token in view) for view in pair)
               for pair in worlds):
            raise ValueError("the exact mirrored 8K native token arrays are required")
        pair_by_role = {target["role"]: pair for target, pair in zip(targets, worlds, strict=True)}
        expected = {target["role"]: target["expected"] for target in targets}
        if (any(pair not in ([0, 1], [1, 0]) or any(type(target) is not int for target in pair)
                for pair in expected.values())
                or expected["changed"] != expected["factual"][::-1]
                or expected["sham"] != expected["factual"]):
            raise ValueError("expected labels must mirror, reverse only on the fact edit and retain the sham")
        eligible = labels["native_eligible"]
        if type(eligible) is not bool or labels["query_rows"] != [WIDTH - 1]:
            raise ValueError("native intervention eligibility or final query is not sealed")
        gold, sham, background = (labels[name] for name in ("gold_blocks", "sham_blocks", "foil_blocks"))
        if eligible:
            optional = range(1, WIDTH // BLOCK - 2)
            if (len(gold) != 1 or len(sham) != 1 or gold == sham
                    or len(background) < 8 or len(set(background)) != len(background)
                    or any(type(block) is not int or block not in optional for block in (*gold, *sham, *background))
                    or not set(gold).issubset(labels["evidence_blocks"])
                    or set(background).intersection(labels["evidence_blocks"])):
                raise ValueError("sealed native gold and background block geometry changed")
            verify_span(pair_by_role["factual"], pair_by_role["changed"], labels["gold_span"], gold)
            verify_span(pair_by_role["factual"], pair_by_role["sham"], labels["sham_span"], sham)
        cases.append({"id": item, "family": family, "gold_blocks": gold, "background_blocks": background,
                      "native_eligible": eligible,
                      "worlds": [{"role": target["role"], "expected": target["expected"], "presentations": pair}
                                 for target, pair in zip(targets, worlds, strict=True)]})
    if sum(case["native_eligible"] for case in cases) != manifest.get("native_eligible_groups"):
        raise ValueError("sealed native eligibility count differs from the committed owner key")
    return cases


def admit_reference(reference, seed, layout_sha, cases):
    if (reference.get("protocol") != GATE_PROTOCOL or reference.get("seed") != seed
            or reference.get("layout_manifest_sha256") != layout_sha
            or not is_digest(reference.get("adapter_sha256"))):
        raise ValueError("the Flash competence reference is not bound to the native checkpoint and layout")
    margins = reference.get("native_8k_margins")
    if not isinstance(margins, dict) or set(margins) != {case["id"] for case in cases}:
        raise ValueError("the Flash competence reference does not cover the full locked roster")
    if any(len(worlds) != 3 or any(len(pair) != 2 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in pair)
                                  for pair in worlds) for worlds in margins.values()):
        raise ValueError("finite Flash reference margins are required in blinded world and mirror order")
    return margins


def raw_margins(logits):
    import torch

    if tuple(logits.shape) != (2, 2) or logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()):
        raise ValueError("two finite float32 A/B logits are required for each mirrored order")
    difference = logits[:, 1] - logits[:, 0]
    if not bool(torch.isfinite(difference).all()):
        raise ValueError("native margin is nonfinite")
    return difference.tolist()


def exact_logits(left, right):
    import torch

    return (left.shape == right.shape and left.dtype == right.dtype
            and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)))


def score_world(model, stack, projection, baseline, tokens, gold, background, flash_reference, eligible):
    """Hold the model, prompt, final query and native recipient state fixed."""
    import torch

    from eval_kam_pretrained import next_logits
    from intervention import OracleValueAttention, RouteIneligible

    def forward(ids, positions):
        return next_logits(model, stack, ids, torch.ones_like(ids, dtype=torch.bool),
                           projection=projection)[0]

    # Independently call the previously used window runtime at the same
    # batch shape. The hook must replay these baseline logit words exactly.
    legacy = {}
    with baseline.installed():
        for mode in ("flash", "protected"):
            baseline.mode = mode
            legacy[mode] = forward(tokens, None)
    stock_margins = {mode: raw_margins(output) for mode, output in legacy.items()}
    if stock_margins["flash"] != flash_reference:
        raise ValueError("native Flash did not reproduce the sealed competence margins")
    if not eligible:
        return stock_margins, {}, "native_layout_ineligible"

    hook = OracleValueAttention(model, layer=LAYER, query_rows=(WIDTH - 1,),
                                gold_blocks=gold, foil_blocks=background, value_blocks=gold)
    logits, audits = {}, {}
    try:
        with hook.installed():
            for arm in ARMS:
                output = hook.run(arm, tokens, forward=forward)
                logits[arm] = output
                if arm in legacy and not exact_logits(output, legacy[arm]):
                    raise ValueError(f"native {arm} baseline failed exact hook replay")
                if hook.last_audit is not None:
                    audits[arm] = hook.last_audit
            for self_mode, reference in SELF_ARMS:
                output = hook.run(self_mode, tokens, forward=forward)
                if not hook.last_audit["value_self_exact"] or not exact_logits(output, logits[reference]):
                    raise ValueError("same-slot self value failed exact head or terminal replay")
    except RouteIneligible as error:
        return stock_margins, {}, str(error)
    if not all(audit["unselected_query_rows_exact"] for audit in audits.values()):
        raise ValueError("an intervention modified an unregistered query row")
    gold_audit, sham_audit = audits["dense_value_oracle"], audits["dense_value_sham_same_route"]
    if any(gold_audit[field] != sham_audit[field] for field in MATCH_FIELDS):
        raise ValueError("value arms had different matched heads or retained block counts")
    if not sham_audit["same_oracle_route_for_value_sham"]:
        raise ValueError("value sham failed the frozen oracle route check")
    return {arm: raw_margins(output) for arm, output in logits.items()}, audits, None


def score_case(model, stack, projection, baseline, case, reference):
    import torch

    margins = {arm: {} for arm in ARMS}
    audits, expected, reasons = {}, {}, {}
    for i, world in enumerate(case["worlds"]):
        role = world["role"]
        tokens = torch.tensor(world["presentations"], dtype=torch.long, device="cuda")
        values, audits[role], reason = score_world(model, stack, projection, baseline, tokens,
                                                   case["gold_blocks"], case["background_blocks"],
                                                   reference[i], case["native_eligible"])
        if reason is not None:
            reasons[role] = reason
        expected[role] = world["expected"]
        for arm, margin in values.items():
            margins[arm][role] = margin

    chosen = ("flash", "protected") if reasons else ARMS
    signed = {arm: {role: [margin if target == 1 else -margin
                           for margin, target in zip(margins[arm][role], expected[role], strict=True)]
                    for role in WORLDS}
              for arm in chosen}
    baseline_record = {"id": case["id"], "family": case["family"], "expected": expected,
                       "raw_margins": {arm: margins[arm] for arm in ("flash", "protected")},
                       "signed_margins": {arm: signed[arm] for arm in ("flash", "protected")}}
    if reasons:
        return None, baseline_record, reasons
    record = {"id": case["id"], "family": case["family"], "expected": expected,
              "raw_margins": margins, "signed_margins": signed, "audits": audits,
              "strict_follow": {arm: all(m > 0 for role in ("factual", "changed") for m in values[role])
                                for arm, values in signed.items()},
              "sham_specificity": {arm: all(m > 0 for m in values["sham"])
                                   for arm, values in signed.items()}}
    return record, baseline_record, {}


def run(args):
    output_dir = args.out.stat()
    if (args.out.is_symlink() or not stat.S_ISDIR(output_dir.st_mode)
            or output_dir.st_uid != os.geteuid() or output_dir.st_mode & 0o077):
        raise ValueError("native intervention output requires a real owner-only directory")
    destination = args.out / f"intervention-{args.seed}.private.json"
    if destination.exists() or destination.is_symlink():
        raise ValueError("native intervention tape already exists")
    manifest, manifest_sha = read_json(args.layout_manifest)
    gate, gate_sha = read_json(args.competence_gate)
    admit_gate(gate, manifest_sha)
    wire, wire_sha = read_json(args.layout_wire, private=True)
    key, key_sha = read_json(args.layout_key, private=True)
    cases = load_layout(manifest, wire, wire_sha, key, key_sha)
    reference, reference_sha = read_json(args.competence_reference, private=True)
    flash_margins = admit_reference(reference, args.seed, manifest_sha, cases)

    import torch

    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention

    if not torch.cuda.is_available():
        raise ValueError("this conditional replay requires the native HPG CUDA path")
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, baseline = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            WindowAttention, position_train=True)
        if adapter != reference["adapter_sha256"]:
            raise ValueError("position-varied endpoint adapter differs from the bound competence reference")
        records, baseline_records, unavailable = [], [], {}
        for case in cases:
            result, stock, reasons = score_case(model, stack, projection, baseline, case, flash_margins[case["id"]])
            baseline_records.append(stock)
            if reasons:
                unavailable[case["id"]] = reasons
            else:
                records.append(result)
            if len(baseline_records) % 8 == 0:
                print(f"{len(baseline_records)} sealed WikiSQL cases replayed", flush=True)
    tape = {
        "protocol": PROTOCOL, "seed": args.seed, "model": "meta-llama/Meta-Llama-3-8B-Instruct",
        "adapter_sha256": adapter, "adapter_protocol": identity["protocol"],
        "layout_manifest_sha256": manifest_sha, "layout_wire_sha256": wire_sha, "layout_key_sha256": key_sha,
        "competence_gate_sha256": gate_sha, "competence_reference_sha256": reference_sha,
        "layer": LAYER, "native_width": WIDTH, "planned": len(cases), "job_id": os.environ.get("SLURM_JOB_ID"),
        "records": records, "baseline_records": baseline_records, "unavailable": list(unavailable),
        "unavailable_reasons": unavailable, "exact_platform_baselines": True,
    }
    with destination.open("x") as output:
        json.dump(tape, output, allow_nan=False, sort_keys=True, separators=(",", ":"))
        output.write("\n")


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--stage", type=Path,
                        help="owner-private directory containing layout and competence receipts")
    defaults = {
        "out": "",
        "layout_manifest": "layout.safe.json",
        "layout_wire": "layout.wire.private.json",
        "layout_key": "layout.key.private.json",
        "competence_gate": "competence.safe.json",
        "competence_reference": "competence-{seed}.private.json",
    }
    for name in defaults:
        parser.add_argument("--" + name.replace("_", "-"), type=Path)
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    args = parser.parse_args()
    for name, relative in defaults.items():
        if getattr(args, name) is None:
            if args.stage is None:
                parser.error("provide --stage or all explicit layout, output and competence paths")
            setattr(args, name, args.stage / relative.format(seed=args.seed))
    run(args)


if __name__ == "__main__":
    main()
