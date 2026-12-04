"""Replay all preregistered Flash layer-band contrasts on the frozen WikiSQL development source."""

import argparse
from hashlib import sha256
from importlib import import_module
import math
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import torch

from edge_read import same_words, zero_senders
from layer_band import BANDS, BAND_ACTIONS, GLOBAL_ACTIONS, apply_layer_action, layer_action


STUDY = "kam-wikisql-development-flash-layer-bands-v1"
PROSPECT_SHA256 = "5accc10c5cac2a918f6169ef43642a1996438e9aca4d14b0cfc5d59e76f5f1f4"
DEVELOPMENT_SHA256 = "c00bb2b9d1bacd0f92c36ccb5b7719b394b16b95ecd27af444beb491863c07e8"
HELD_PUBLIC_SHA256 = "8eb47a50537617d0a3b8cdb4a0f82548f62c4206d2d2068d118ed43aa28bb549"
PARENT_CODE = {
    "edge_bundle": "21e277e33435cc152b519d015bb982a938b8ca463548190d5e9a8008676f0084",
    "edge_read": "8956fc1c5e8d63f6c432798810d97cbfc55653b2acffed595dbcb53184cd444c",
    "layer_band": "5d1adfa539453e787e38e01fc90531309161d1158aeb94f8178bb423eb2dc0a9",
    "preoption_patch": "069bd6cc1ff9a3b6d28746aa468894696c820b7296cd4059521ad2afed95f9b4",
    "residual_patch": "634fd87f33dd000aabf5a390e2d657b027f004a7010f286e816fb010f4a94496",
}
SEEDS = (731201, 731211, 731221)
DEVELOPMENT_CASES = 48
WORLDS, MIRRORS = 3, 2
LAYERS = tuple(range(32))
STOCK = "native_stock"
SELF = "_same_value"
LEGACY_ARMS = {STOCK: "flash", "all_layer_cut": "flash_removal",
               "all_layer_rotated_removal": "flash_sham"}
ARMS = {name: (name, None) for name in GLOBAL_ACTIONS}
ARMS.update({f"{band[0]}-{band[1]}.{name}": (name, band) for band in BANDS for name in BAND_ACTIONS})


def signed_margin_words(pair):
    if (len(pair) != MIRRORS
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in pair)):
        raise ValueError("native margins must be two finite numbers in sealed mirror order")
    return tuple(struct.pack("!d", float(value)) for value in pair)


def pass_public_held_gate(held):
    if (held.get("study") != "kam-wikisql-held-flash-edge-owner-grade-v1"
            or held.get("decision") != "held_primary_pass" or held.get("treatment_interpreted") is not True
            or held.get("development_receipt_sha256") != DEVELOPMENT_SHA256
            or tuple(held.get("fixed_seeds", ())) != SEEDS or held.get("paired_components") != DEVELOPMENT_CASES
            or held["stock_competence"]["passed"] is not True
            or not all(value is True for value in held["primary_check"].values())
            or not all(value is True for value in held["fidelity"].values())):
        raise ValueError("the public held all-layer gate did not authorize the development band search")
    result = held["contrasts"]["evidence_removal_loss_beyond_rotated_sham"]["factual_and_changed"]
    if (not result["mean"] >= .20 or result["paired_95_interval"][0] <= 0
            or len(result["mean_by_seed"]) != len(SEEDS) or min(result["mean_by_seed"]) <= 0):
        raise ValueError("the public held all-layer effect missed the registered directional criterion")


def attention_type(parent, *, head_layout=(32, 8, 128)):
    """Use the original attention registry and preserve its unpadded Flash call."""

    class FlashLayerBandAttention(parent):
        def __init__(self, model):
            super().__init__(model)
            self.case = None
            self.arm = None
            self.audit = {}

        def set_run(self, case, arm):
            if arm not in ARMS and arm != SELF:
                raise ValueError("unregistered layer band forward")
            self.case, self.arm, self.audit = case, arm, {}
            self.mode = "flash"

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            width = self.case["width"]
            heads, kv_heads, dimension = head_layout
            if (mask is not None or dropout or not module.is_causal
                    or q.shape != (MIRRORS, heads, width, dimension)
                    or k.shape != (MIRRORS, kv_heads, width, dimension) or v.shape != k.shape
                    or q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype):
                raise ValueError("layer-band reads require the authenticated unpadded BF16 Flash layout")
            layer = module.layer_idx
            if type(layer) is not int or layer not in LAYERS or layer in self.audit:
                raise ValueError("an attention forward visited an unregistered or repeated layer")

            def flash(values):
                result, auxiliary = self.original(module, q, k, values, mask, dropout=dropout,
                                                  scaling=scaling, **kwargs)
                if (auxiliary is not None or result.shape != (MIRRORS, width, heads, dimension)
                        or result.dtype != q.dtype):
                    raise ValueError("native Flash did not return its unweighted BF16 attention output")
                return result

            direct = flash(v)
            if self.arm == SELF:
                identical = v.clone(memory_format=torch.preserve_format)
                if identical.stride() != v.stride() or not same_words(direct, flash(identical)):
                    raise ValueError("native same-value Flash replay changed attention words")
                self.audit[layer] = {"action": "same_value", "exact": True}
                return direct, None

            arm, band = ARMS[self.arm]
            action = layer_action(arm, layer, band)
            if action == "native":
                self.audit[layer] = {"action": action}
                return direct, None

            # Each active layer reads its own current arm's operands, including
            # downstream hidden-state changes caused by earlier registered edits.
            zeroed = flash(zero_senders(v, self.case["evidence"]))
            output, audit = apply_layer_action(action, direct, self.case["receiver"], zeroed=zeroed)
            audit["unregistered_receiver_words_exact"] = True
            self.audit[layer] = audit
            return output, None

    return FlashLayerBandAttention


def mirror_batch(case, world_index, device):
    tokens = torch.tensor(case["worlds"][world_index], device=device, dtype=torch.long)
    if tokens.shape != (MIRRORS, case["width"]):
        raise ValueError("development world lost its frozen unpadded mirror batch")
    return tokens, torch.ones_like(tokens, dtype=torch.bool)


def check_schedule(hook, arm):
    if set(hook.audit) != set(LAYERS):
        raise ValueError("forward did not visit all 32 registered layers exactly once")
    audits = [hook.audit[index] for index in LAYERS]
    if arm == SELF:
        if any(item != {"action": "same_value", "exact": True} for item in audits):
            raise ValueError("same-value Flash replay lost its complete per-layer witness")
    else:
        name, band = ARMS[arm]
        for index, item in enumerate(audits):
            if item["action"] != layer_action(name, index, band):
                raise ValueError("the issued action differs from the frozen layer-band schedule")
            if item["action"] != "native" and item.get("unregistered_receiver_words_exact") is not True:
                raise ValueError("an active layer did not verify its outside-receiver words")
    return audits


def score_case(case, archived_stock, legacy, infer, hook, native_context, margins, exact, device, *, check_self):
    record = {"id": case["id"], "width": case["width"], "senders": len(case["evidence"]),
              "receivers": case["width"] - case["receiver"], "worlds": []}
    for world_index in range(WORLDS):
        tokens, mask = mirror_batch(case, world_index, device)
        with native_context():
            clean = infer(tokens, mask).detach().to("cpu", copy=True)
        native_margin = margins(clean)
        if signed_margin_words(native_margin) != signed_margin_words(archived_stock[world_index]):
            raise ValueError("independent native Flash stock did not reproduce the sealed competence margins")
        with hook.installed():
            row = {"margins": {}, "audit": {}}
            for arm in ARMS:
                hook.set_run(case, arm)
                terminal = infer(tokens, mask).detach().to("cpu", copy=True)
                scored = margins(terminal)
                if arm == STOCK and (not exact(terminal, clean)
                                     or signed_margin_words(scored) != signed_margin_words(native_margin)):
                    raise ValueError("hooked native stock changed independent terminal A/B words or margins")
                if arm in LEGACY_ARMS and signed_margin_words(scored) != signed_margin_words(legacy[world_index][arm]):
                    raise ValueError("a global Flash arm did not reproduce its archived development margins")
                row["margins"][arm] = scored
                row["audit"][arm] = check_schedule(hook, arm)

                if arm == STOCK and check_self:
                    hook.set_run(case, SELF)
                    same_value = infer(tokens, mask).detach().to("cpu", copy=True)
                    check_schedule(hook, SELF)
                    if not exact(same_value, clean):
                        raise ValueError("native same-value Flash replay changed terminal A/B words")
            record["worlds"].append(row)
    return record


def admit_legacy(tape, cases, seed, original, adapter_sha):
    if (tape.get("study") != original["study"] or tape.get("seed") != seed
            or tape.get("paired_components") != DEVELOPMENT_CASES or tape.get("adapter_sha256") != adapter_sha
            or tape.get("stock_margins_exact") is not True or tape.get("same_value_replay_exact") is not True
            or any(tape.get(key) != original[key] for key in ("layout_manifest_sha256", "layout_key_sha256",
                                                            "boundary_sha256", "gate_sha256"))):
        raise ValueError("archived development controls did not match the frozen source and fit")
    legacy = {}
    for case, archived in zip(cases, tape["records"], strict=True):
        if (case["id"] != archived["id"] or case["family"] != archived["family"]
                or case["width"] != archived["width"] or len(case["evidence"]) != archived["senders"]
                or case["width"] - case["receiver"] != archived["receivers"]
                or {world["role"] for world in case["worlds"]} != set(archived["worlds"])):
            raise ValueError("archived development controls lost the exact case, source or receiver layout")
        ordered = []
        for world in case["worlds"]:
            margins = archived["worlds"][world["role"]]["margins"]
            selected = {name: margins[old] for name, old in LEGACY_ARMS.items()}
            for pair in selected.values():
                signed_margin_words(pair)
            ordered.append(selected)
        legacy[case["id"]] = ordered
    return legacy


def admit_inputs(args):
    from edge_bundle import qualify_positions
    from native_intervene import HELD_PAIRS, read_json
    from native_short_intervene import admit_gate, admit_reference, load_short_layout
    from preoption_patch import load_positions
    from residual_patch import STRICT_LAYOUT_SHA256, owner_directory

    owner_directory(args.stage)
    owner_directory(args.layout_stage)
    owner_directory(args.legacy_edge_reference.parent)
    if len(ARMS) != 19 or HELD_PAIRS != DEVELOPMENT_CASES:
        raise ValueError("unexpected frozen layer-band design dimensions")
    for name, expected in PARENT_CODE.items():
        parent_source = Path(import_module(name).__file__)
        if sha256(parent_source.read_bytes()).hexdigest() != expected:
            raise ValueError(f"parent module changed: {name}")
    if sha256(args.protocol.read_bytes()).hexdigest() != PROSPECT_SHA256:
        raise ValueError("the preregistered layer-band prospect changed")
    held, held_sha = read_json(args.public_held_gate)
    if held_sha != HELD_PUBLIC_SHA256:
        raise ValueError("the worker requires the exact public held all-layer aggregate")
    pass_public_held_gate(held)

    original, original_sha = read_json(args.development_receipt)
    expected_flash = original["contrasts"]["flash_removal_loss_beyond_sham"]["factual_and_changed"]
    if (original_sha != DEVELOPMENT_SHA256 or original.get("study") != "kam-wikisql-evidence-edge-bundle-v1"
            or tuple(original["seeds"]) != SEEDS or original["paired_components"] != DEVELOPMENT_CASES
            or expected_flash["passes_held_site_gate"] is not True):
        raise ValueError("the archived all-layer development comparison changed")
    layout, layout_sha = read_json(args.layout_stage / "short.safe.json")
    gate, gate_sha = read_json(args.layout_stage / "short_competence.safe.json")
    parent, parent_sha = read_json(args.layout_stage / "layout.safe.json")
    wire, wire_sha = read_json(args.layout_stage / "short.wire.private.json", private=True)
    key, key_sha = read_json(args.layout_stage / "short.key.private.json", private=True)
    boundary, boundary_sha = read_json(args.boundary_receipt)
    pins = {"layout_manifest_sha256": layout_sha, "layout_key_sha256": key_sha,
            "gate_sha256": gate_sha, "boundary_sha256": boundary_sha}
    if layout_sha != STRICT_LAYOUT_SHA256 or any(original[name] != value for name, value in pins.items()):
        raise ValueError("development source geometry differs from the registered all-layer comparison")
    admit_gate(gate, layout_sha)
    cases = load_short_layout(layout, wire, wire_sha, key, key_sha, parent, parent_sha)
    tokenizer_sha = load_positions(cases, wire, key, layout, layout_sha, boundary,
                                   args.root / "model" / "tokenizer.json")
    qualify_positions(cases, key)

    flash, flash_sha = read_json(args.layout_stage / f"short_competence-{args.seed}.private.json", private=True)
    prior, prior_sha = read_json(args.legacy_edge_reference, private=True)
    fit = original["references_sha256_by_seed"][str(args.seed)]
    if (fit["flash_reference_sha256"] != flash_sha or fit["adapter_sha256"] != flash["adapter_sha256"]
            or original["private_tape_sha256_by_seed"][str(args.seed)] != prior_sha
            or prior["flash_reference_sha256"] != flash_sha):
        raise ValueError("the archived Flash controls or fit are not bound to the public development aggregate")
    flash_margins = admit_reference(flash, args.seed, layout_sha, cases)
    legacy = admit_legacy(prior, cases, args.seed, original, fit["adapter_sha256"])
    for case in cases:
        # Historical development sheets authenticate the geometry and archived
        # raw margins. The native worker carries only anonymous world indices.
        case["worlds"] = [world["presentations"] for world in case["worlds"]]
        del case["family"]
    return cases, flash_margins, legacy, pins | {
        "parent_layout_sha256": parent_sha, "layout_wire_sha256": wire_sha,
        "tokenizer_sha256": tokenizer_sha, "development_receipt_sha256": original_sha,
        "public_held_gate_sha256": held_sha, "flash_reference_sha256": flash_sha,
        "legacy_edge_reference_sha256": prior_sha, "adapter_sha256": fit["adapter_sha256"],
    }


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_live_token_factorial import GPU
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, is_digest, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, flash, legacy, pins = admit_inputs(args)
    index = SEEDS.index(args.seed)
    if os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, str(index)):
        raise ValueError("job-array element does not match the frozen fit")
    if (not torch.cuda.is_available() or torch.cuda.get_device_name() != GPU):
        raise ValueError("development layer-band replay requires the registered HPG RTX PRO 6000")
    name = f"layer-band-{args.seed}.private.json"
    if args.canary:
        cases = [min(cases, key=lambda row: row["width"]), max(cases, key=lambda row: row["width"])]
        if cases[0]["width"] == cases[1]["width"]:
            raise ValueError("native canary requires different endpoint widths")
        name = f"layer-band-canary-{args.seed}.safe.json"
    output = args.stage / name
    if output.exists() or output.is_symlink():
        raise ValueError("the output already exists")
    verified_self = len(cases) if args.canary else 1
    records = []

    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            attention_type(WindowAttention), position_train=True)
        source_adapter = identity["source_checkpoint_sha256"]
        if adapter != pins["adapter_sha256"] or not is_digest(source_adapter):
            raise ValueError("the loaded reader differs from the archived fitted adapter")
        if not exact_logits(projection, model.lm_head.weight[32:34]):
            raise ValueError("the reader did not preserve the fixed native A/B projection rows")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_flash():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        for i, case in enumerate(cases):
            row = score_case(case, flash[case["id"]], legacy[case["id"]], infer, hook, native_flash,
                             raw_margins, exact_logits, "cuda", check_self=i < verified_self)
            if not args.canary:
                records.append(row)
            print(f"Replayed development case {i + 1}/{len(cases)}", flush=True)

    result = {"study": STUDY, "phase": "canary" if args.canary else "full", "seed": args.seed,
              "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(cases),
              "worlds_per_case": WORLDS, "mirrors_per_world": MIRRORS, "layers": LAYERS,
              "band_arms": tuple(ARMS), "source_checkpoint_sha256": source_adapter, "protocol_sha256": PROSPECT_SHA256,
              "stock_logits_exact": True, "stock_margins_exact": True, "archived_global_margins_exact": True,
              "same_value_replay_exact": True, "same_value_replay_components": verified_self,
              "all_head_flash_only": True, "held_worlds_accessed": False, **pins}
    if args.canary:
        result["outcomes_exported"] = False
    else:
        if len(records) != DEVELOPMENT_CASES:
            raise ValueError("the full development source denominator must survive replay")
        result["records"] = records
    with TemporaryDirectory(prefix=".pending-layer-band-", dir=args.stage) as temporary:
        buffered = Path(temporary) / name
        write_json(buffered, result)
        os.link(buffered, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "layout-stage", "boundary-receipt", "protocol",
                 "development-receipt", "public-held-gate", "legacy-edge-reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
