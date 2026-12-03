"""Native evidence-edge removal and contribution restoration on WikiSQL."""

import argparse
import os
from pathlib import Path

import torch

from edge_read import receiver_edit, same_words, source_positions, splice, zero_senders
from kam_backbone_block_attention import BLOCK, _read_prefill, block_routes
from kam_query_window_flash import WindowAttention
from native_intervene import HELD_PAIRS, SEEDS, raw_margins, read_json
from native_short_intervene import admit_gate, admit_reference, load_short_layout
from preoption_patch import load_positions, sham_audit, sham_patch
from residual_patch import STRICT_LAYOUT_SHA256, admit_protected, owner_directory, patch_audit, write_json


STUDY = "kam-wikisql-evidence-edge-bundle-v1"
LAYERS = tuple(range(32))
ARMS = {
    "flash_removal": ("flash", "evidence", False),
    "flash_sham": ("flash", "evidence", True),
    "flash_background": ("flash", "background", False),
    "protected_restore": ("protected", "evidence", False),
    "protected_sham": ("protected", "evidence", True),
    "protected_background": ("protected", "background", False),
}


class EvidenceAttention(WindowAttention):
    def __init__(self, model):
        super().__init__(model)
        self.arm = None
        self.audit = {}

    def set_run(self, case, arm):
        self.case = case
        self.arm = arm
        self.audit = {}
        self.mode = ARMS[arm][0] if arm in ARMS else arm.removesuffix("_self")

    def forward(self, module, q, k, v, mask, dropout=0.0, scaling=None, **kwargs):
        if self.arm not in ARMS and not self.arm.endswith("_self"):
            return super().forward(module, q, k, v, mask, dropout, scaling, **kwargs)
        if (mask is not None or dropout or not module.is_causal or q.shape[-2] != self.case["width"]
                or q.shape[0] != 2 or q.shape[-2] != k.shape[-2] or k.shape != v.shape
                or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype):
            raise ValueError("edge read requires the authenticated unpadded BF16 mirror batch")
        layer = module.layer_idx
        if layer not in LAYERS or layer in self.audit:
            raise ValueError("unexpected target-layer visit")

        def flash(values):
            output, native_aux = self.original(module, q, k, values, mask, dropout=dropout, scaling=scaling, **kwargs)
            if native_aux is not None:
                raise ValueError("native Flash must return its normal unweighted auxiliary output")
            return output

        if self.mode == "protected":
            route = block_routes(q, k, keep_first=True)

            def read(values):
                return _read_prefill(q, k, values, route, scaling, None, None, 1)
        else:
            read = flash
        base = read(v)

        if self.arm.endswith("_self"):
            replay_v = v.clone(memory_format=torch.preserve_format)
            if replay_v.stride() != v.stride() or not same_words(read(replay_v), base):
                raise ValueError("same-value replay changed native attention words")
            self.audit[layer] = True
            return base, None

        _, source, geometric_sham = ARMS[self.arm]
        zero = zero_senders(v, self.case[source])
        start = self.case["receiver"]
        base_zero = read(zero)
        if self.mode == "protected":
            proposed = receiver_edit(base, base_zero, start, flash=flash(v), flash_zero=flash(zero))
        else:
            proposed = receiver_edit(base, base_zero, start)
        stock_suffix = base[:, start:]
        if geometric_sham:
            edit, eligible = sham_patch(stock_suffix, proposed)
            self.audit[layer] = sham_audit(stock_suffix, proposed, edit, eligible)
        else:
            edit = proposed
            self.audit[layer] = patch_audit(stock_suffix, proposed, edit)
        return splice(base, edit, start), None


def qualify_positions(cases, key):
    for case, labels in zip(cases, key["rows"], strict=True):
        if case["id"] != labels["id"]:
            raise ValueError("source geometry lost its sealed row order")
        geometry = labels["geometries"]["aligned_short"]
        question = geometry["question_start"]
        receiver = case["preoption"] + 1
        if not 0 < question < receiver < case["width"]:
            raise ValueError("receiver must start after the certified question prefix")
        evidence, background = source_positions(geometry["evidence_blocks"], geometry["foil_blocks"], question, BLOCK)
        if not set(range(*geometry["gold_span"])).issubset(evidence):
            raise ValueError("evidence selector dropped a registered answer-cell token")
        case.update(evidence=evidence, background=background, receiver=receiver)


def evaluate_case(case, flash_margins, protected_margins, model, stack, projection, hook, check_self):
    from eval_kam_pretrained import next_logits

    record = {"id": case["id"], "family": case["family"], "width": case["width"],
              "senders": len(case["evidence"]), "receivers": case["width"] - case["receiver"], "worlds": {}}
    with hook.installed():
        for index, world in enumerate(case["worlds"]):
            role = world["role"]
            tokens = torch.tensor(world["presentations"], dtype=torch.long, device="cuda")
            if tokens.shape != (2, case["width"]):
                raise ValueError("mirror shape lost its exact stock layout")
            mask = torch.ones_like(tokens, dtype=torch.bool)

            def read(arm):
                hook.set_run(case, arm)
                return next_logits(model, stack, tokens, mask, projection=projection)[0]

            row = {"expected": world["expected"], "margins": {}, "audit": {}}
            for policy, expected in (("flash", flash_margins[index]), ("protected", protected_margins[role])):
                stock = read(policy)
                row["margins"][policy] = raw_margins(stock)
                if row["margins"][policy] != expected:
                    raise ValueError(f"{policy} control did not reproduce the archived stock margins")
                if check_self:
                    replay = read(policy + "_self")
                    if set(hook.audit) != set(LAYERS) or not same_words(stock, replay):
                        raise ValueError("same-value attention replay did not preserve terminal logit words")
            for arm in ARMS:
                row["margins"][arm] = raw_margins(read(arm))
                if set(hook.audit) != set(LAYERS):
                    raise ValueError("an intervention did not visit all registered layers exactly once")
                row["audit"][arm] = [hook.audit[layer] for layer in LAYERS]
            record["worlds"][role] = row
    return record


def run(args):
    from kam_direct_route_supervision import RUNS, load_updated

    os.umask(0o077)
    owner_directory(args.stage)
    owner_directory(args.layout_stage)
    layout, layout_sha = read_json(args.layout_stage / "short.safe.json")
    if layout_sha != STRICT_LAYOUT_SHA256:
        raise ValueError("edge bundles require the sealed strict compact layout")
    gate, gate_sha = read_json(args.layout_stage / "short_competence.safe.json")
    admit_gate(gate, layout_sha)
    parent, parent_sha = read_json(args.layout_stage / "layout.safe.json")
    wire, wire_sha = read_json(args.layout_stage / "short.wire.private.json", private=True)
    key, key_sha = read_json(args.layout_stage / "short.key.private.json", private=True)
    boundary, boundary_sha = read_json(args.boundary_receipt)
    cases = load_short_layout(layout, wire, wire_sha, key, key_sha, parent, parent_sha)
    load_positions(cases, wire, key, layout, layout_sha, boundary, args.root / "model" / "tokenizer.json")
    qualify_positions(cases, key)

    flash, flash_sha = read_json(args.layout_stage / f"short_competence-{args.seed}.private.json", private=True)
    protected, protected_sha = read_json(args.layout_stage / f"short-intervention-{args.seed}.private.json", private=True)
    flash_margins = admit_reference(flash, args.seed, layout_sha, cases)
    protected_margins = admit_protected(protected, args.seed, layout_sha, flash["adapter_sha256"], cases)
    if args.canary:
        # Fix two coverage examples by input width alone before scoring.
        cases = [min(cases, key=lambda case: case["width"]), max(cases, key=lambda case: case["width"])]
    output = args.stage / (f"canary-{args.seed}.safe.json" if args.canary else f"edge-bundle-{args.seed}.private.json")
    if output.exists() or output.is_symlink():
        raise ValueError("edge-bundle output already exists")

    with torch.inference_mode():
        _, _, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")), EvidenceAttention, position_train=True)
        if adapter != flash["adapter_sha256"]:
            raise ValueError("loaded adapter differs from the archived reader")
        records = []
        for count, case in enumerate(cases):
            case_id = case["id"]
            record = evaluate_case(case, flash_margins[case_id], protected_margins[case_id], model, stack,
                                   projection, hook, check_self=args.canary or count == 0)
            if not args.canary:
                records.append(record)
            print(f"Replayed case {count+1}/{len(cases)}", flush=True)

    receipt = {"study": STUDY, "seed": args.seed, "job_id": os.environ.get("SLURM_JOB_ID"),
               "paired_components": len(cases), "layout_manifest_sha256": layout_sha,
               "layout_key_sha256": key_sha, "boundary_sha256": boundary_sha, "gate_sha256": gate_sha,
               "flash_reference_sha256": flash_sha, "protected_reference_sha256": protected_sha,
               "adapter_sha256": adapter, "same_value_replay_exact": True, "stock_margins_exact": True}
    if args.canary:
        if len(cases) != 2:
            raise ValueError("incorrect canary coverage")
        receipt["outcomes_exported"] = False
    else:
        if len(records) != HELD_PAIRS:
            raise ValueError("the exact sealed case denominator is required")
        receipt["records"] = records
    write_json(output, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "layout-stage", "boundary-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
