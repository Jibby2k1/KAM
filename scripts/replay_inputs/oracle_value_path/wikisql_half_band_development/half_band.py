"""Replay the original seven references before any of the eight half-band arms."""

from argparse import ArgumentParser, Namespace
from importlib import import_module
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import band_flash as previous
from layer_band import BAND_ACTIONS, GLOBAL_ACTIONS, layer_action


STUDY = "kam-wikisql-development-flash-half-bands-v1"
PROTOCOL_SHA256 = "92a04c2d8bb2bce3615be4f475785d9250a9320e085df6354e6f26684d26dd0e"
DEVELOPMENT_SHA256 = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
HELD_SHA256 = "2a03ba8b62edc0c967edd1e4e545ba52253b4fab5303b87265acbd5e7ff50fef"
PARENT_CODE = previous.PARENT_CODE | {
    "band_flash": "a0a4b0bffe4e62f47946822c7cbc49955f6eb7de924348cc76e3372215a78f00",
    "held_flash": "975f254cc35bafd7dbe2e3db614f4e93bfb58de5ea5fa4143bb21de0b6e786fd",
}
PARENT = "9-16"
HALVES = {"9-12": (9, 12), "13-16": (13, 16)}
GLOBAL_ARMS = tuple(GLOBAL_ACTIONS)
REFERENCE_ARMS = GLOBAL_ARMS + tuple(f"{PARENT}.{arm}" for arm in BAND_ACTIONS)
HALF_ARMS = tuple(f"{half}.{arm}" for half in HALVES for arm in BAND_ACTIONS)
ARMS = REFERENCE_ARMS + HALF_ARMS
STOCK, SELF = previous.STOCK, previous.SELF
LAYERS, SEEDS = previous.LAYERS, previous.SEEDS
CASES, WORLDS, MIRRORS = previous.DEVELOPMENT_CASES, previous.WORLDS, previous.MIRRORS
ACTION_CARRIERS = {"native": STOCK, "cut": "all_layer_cut", "rotate_removal": "all_layer_rotated_removal",
                   "rotate_add_back": f"{PARENT}.rotated_band_add_back"}
SOURCE_FIELDS = ("layout_manifest_sha256", "layout_key_sha256", "layout_wire_sha256", "parent_layout_sha256",
                 "gate_sha256", "boundary_sha256", "tokenizer_sha256")
PARENT_TRUE_FLAGS = ("stock_logits_exact", "stock_margins_exact", "archived_global_margins_exact",
                     "same_value_replay_exact", "all_head_flash_only")


def scheduled_action(arm, layer):
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("expected a physical layer of the frozen 32-block reader")
    if arm in HALF_ARMS:
        half, name = arm.split(".")
        first, last = HALVES[half]
        inside, outside = BAND_ACTIONS[name]
        return inside if first <= layer + 1 <= last else outside
    if arm in REFERENCE_ARMS:
        name, band = previous.ARMS[arm]
        return layer_action(name, layer, band)
    if arm == SELF:
        return "same_value"
    raise ValueError("unknown half-band arm")


def attention_type(parent, *, head_layout=(32, 8, 128)):
    original = previous.attention_type(parent, head_layout=head_layout)

    class HalfBandAttention(original):
        def set_run(self, case, arm):
            if arm in HALF_ARMS:
                super().set_run(case, STOCK)
                self.arm = arm
            elif arm in REFERENCE_ARMS or arm == SELF:
                super().set_run(case, arm)
            else:
                raise ValueError("unregistered half-band replay")

        def forward(self, module, q, k, v, mask, dropout=0., scaling=None, **kwargs):
            arm = self.arm
            if arm in HALF_ARMS:
                action = scheduled_action(arm, module.layer_idx)
                carrier = ACTION_CARRIERS[action]
                name, band = previous.ARMS[carrier]
                # Add-back borrows the parent’s within-band action only. The
                # other three carrier actions are native or global at any layer.
                if layer_action(name, module.layer_idx, band) != action:
                    raise RuntimeError("the old native dispatch could not implement the half schedule")
                self.arm = carrier
            try:
                return super().forward(module, q, k, v, mask, dropout=dropout, scaling=scaling, **kwargs)
            finally:
                self.arm = arm

    return HalfBandAttention


def check_schedule(hook, arm):
    if arm not in HALF_ARMS:
        return previous.check_schedule(hook, arm)
    if set(hook.audit) != set(LAYERS):
        raise ValueError("a half-band pass did not visit all 32 layers exactly once")
    audits = [hook.audit[layer] for layer in LAYERS]
    for layer, item in zip(LAYERS, audits, strict=True):
        action = scheduled_action(arm, layer)
        if item["action"] != action or (action != "native" and item.get("unregistered_receiver_words_exact") is not True):
            raise ValueError("the half-band schedule or the outside-receiver words changed")
    return audits


def same_margins(first, second):
    return previous.signed_margin_words(first) == previous.signed_margin_words(second)


def read_arm(case, arm, tokens, mask, infer, hook, margins):
    hook.set_run(case, arm)
    logits = infer(tokens, mask).detach().to("cpu", copy=True)
    audit = check_schedule(hook, arm)
    pair = margins(logits)
    previous.signed_margin_words(pair)
    return logits, pair, audit


def score(cases, archived, fresh_reference, infer, hook, margins, exact, native_context, device, *, same_value_cases):
    if not 1 <= same_value_cases <= len(cases):
        raise ValueError("a same-value replay is required before the new half arms")
    records = []
    for index, case in enumerate(cases):
        previous_worlds = archived[case["id"]]
        competence_worlds = fresh_reference[case["id"]]
        if not len(previous_worlds) == len(competence_worlds) == WORLDS:
            raise ValueError("the earlier references lost their original worlds")
        record = {"id": case["id"], "width": case["width"], "senders": len(case["evidence"]),
                  "receivers": case["width"] - case["receiver"], "worlds": []}
        for world_index in range(WORLDS):
            tokens, mask = previous.mirror_batch(case, world_index, device)
            with native_context():
                clean = infer(tokens, mask).detach().to("cpu", copy=True)
            clean_margin = margins(clean)
            old = previous_worlds[world_index]
            if not same_margins(clean_margin, old[STOCK]) or not same_margins(clean_margin, competence_worlds[world_index]):
                raise ValueError("unhooked stock differs from the pinned parent and competence margin words")
            row = {"margins": {}, "audit": {}}
            with hook.installed():
                logits, pair, audit = read_arm(case, STOCK, tokens, mask, infer, hook, margins)
                if not exact(logits, clean) or not same_margins(pair, clean_margin):
                    raise ValueError("hooked stock changed native A/B logit or margin words")
                row["margins"][STOCK], row["audit"][STOCK] = pair, audit
                if index < same_value_cases:
                    logits, pair, _ = read_arm(case, SELF, tokens, mask, infer, hook, margins)
                    if not exact(logits, clean) or not same_margins(pair, clean_margin):
                        raise ValueError("the original same-value replay changed native A/B words")
                for arm in REFERENCE_ARMS[1:]:
                    _, pair, audit = read_arm(case, arm, tokens, mask, infer, hook, margins)
                    if not same_margins(pair, old[arm]):
                        raise ValueError(f"archived reference margin words differ before the new arms: {arm}")
                    row["margins"][arm], row["audit"][arm] = pair, audit
            record["worlds"].append(row)
        records.append(record)
        print(f"Reproduced all seven references for family {index + 1}/{len(cases)}", flush=True)

    # All earlier families and both reference contrasts have now cleared exact
    # parity; even the first half-arm forward is unreachable before that gate.
    for index, (case, record) in enumerate(zip(cases, records, strict=True)):
        for world_index, row in enumerate(record["worlds"]):
            tokens, mask = previous.mirror_batch(case, world_index, device)
            with hook.installed():
                for arm in HALF_ARMS:
                    _, row["margins"][arm], row["audit"][arm] = read_arm(case, arm, tokens, mask, infer, hook, margins)
        print(f"Replayed all eight half arms for family {index + 1}/{len(cases)}", flush=True)
    return records


def pinned_result(path, digest):
    from held_flash import pinned_bytes

    return json.loads(pinned_bytes(path, digest))


def admit_parent_tape(tape, cases, seed, pins, source_checkpoint):
    expected = {key: pins[key] for key in SOURCE_FIELDS}
    expected |= {"study": previous.STUDY, "phase": "full", "paired_components": CASES, "seed": seed,
                 "source_checkpoint_sha256": source_checkpoint, "adapter_sha256": pins["adapter_sha256"],
                 "protocol_sha256": previous.PROSPECT_SHA256, "worlds_per_case": WORLDS,
                 "mirrors_per_world": MIRRORS, "band_arms": list(previous.ARMS), "layers": list(LAYERS),
                 "held_worlds_accessed": False}
    if (any(tape.get(key) != value for key, value in expected.items())
            or any(tape.get(flag) is not True for flag in PARENT_TRUE_FLAGS)):
        raise ValueError("the archived 19-arm fit did not reproduce the exact original development lineage")
    references = {}
    for case, row in zip(cases, tape["records"], strict=True):
        if (case["id"] != row["id"] or case["width"] != row["width"] or len(case["evidence"]) != row["senders"]
                or case["width"] - case["receiver"] != row["receivers"] or len(row["worlds"]) != WORLDS):
            raise ValueError("the parent tape changed the anonymous case and source geometry")
        refs = []
        for world in row["worlds"]:
            if set(world["margins"]) != set(previous.ARMS):
                raise ValueError("the parent archive must have all nineteen original arms")
            refs.append({arm: world["margins"][arm] for arm in REFERENCE_ARMS})
            for arm in REFERENCE_ARMS:
                previous.signed_margin_words(refs[-1][arm])
        references[case["id"]] = refs
    if len(references) != CASES:
        raise ValueError("the parent development references must cover exactly 48 families")
    return references


def admit(args):
    from held_flash import is_digest, pinned_bytes
    from native_intervene import read_json
    from residual_patch import owner_directory

    pinned_bytes(args.protocol, PROTOCOL_SHA256)
    for module, digest in PARENT_CODE.items():
        pinned_bytes(Path(import_module(module).__file__), digest)
    nomination = pinned_result(args.development_receipt, DEVELOPMENT_SHA256)
    held = pinned_result(args.held_confirmation, HELD_SHA256)
    if (nomination["study"] != "kam-wikisql-development-flash-layer-band-owner-grade-v1"
            or nomination["decision"] != "one_band_nominated" or nomination["eligible_bands"] != [PARENT]
            or nomination["nominee"] != PARENT or nomination["audit"]["held_worlds_used_in_selection"] is not False
            or nomination["sources_paired"] != CASES or tuple(nomination["fixed_seeds"]) != SEEDS
            or held["study"] != "kam-wikisql-held-band-confirmation-owner-grade-v1" or held["decision"] != "held_band_pass"
            or held["nominee"] != PARENT or held["development_nomination_sha256"] != DEVELOPMENT_SHA256
            or held["paired_families"] != CASES or tuple(held["fixed_seeds"]) != SEEDS
            or held["stock_gate"]["passed"] is not True or held["other_bands_closed"] is not True
            or any(row["gate"]["passed"] is not True for row in held["band"]["primary"].values())):
        raise ValueError("the independent result did not authorize only these development half bands")

    old_args = Namespace(**(vars(args) | {"protocol": args.parent_protocol,
                                         "development_receipt": args.edge_development_receipt,
                                         "public_held_gate": args.prior_all_layer_receipt}))
    cases, flash, _, pins = previous.admit_inputs(old_args)
    if any(pins[name] != nomination[name] for name in SOURCE_FIELDS):
        raise ValueError("the current geometry and native tokenizer differ from the pinned nomination")
    seed = str(args.seed)
    source_checkpoint = nomination["worker_source_checkpoint_sha256_by_seed"][seed]
    owner_directory(args.parent_band_tape.parent)
    tape, tape_pin = read_json(args.parent_band_tape, private=True)
    if not is_digest(source_checkpoint) or tape_pin != nomination["worker_tape_sha256_by_seed"][seed]:
        raise ValueError("the supplied nineteen-arm tape is not the pinned parent fit")
    archive = admit_parent_tape(tape, cases, args.seed, pins, source_checkpoint)
    return cases, archive, flash, pins | {"source_checkpoint_sha256": source_checkpoint,
                                         "development_nomination_sha256": DEVELOPMENT_SHA256,
                                         "held_confirmation_sha256": HELD_SHA256, "parent_band_tape_sha256": tape_pin}


def canary_cases(cases):
    ordered = sorted(cases, key=lambda case: case["width"])
    if ordered[0]["width"] == ordered[-1]["width"]:
        raise ValueError("the native canary requires two different prompt widths")
    return [ordered[0], ordered[-1]]


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_live_token_factorial import GPU
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, archived, fresh, pins = admit(args)
    index = SEEDS.index(args.seed)
    if os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, str(index)):
        raise ValueError("array element does not match the matched fitted seed")
    if not torch.cuda.is_available() or torch.cuda.get_device_name() != GPU:
        raise ValueError("half-band replay requires the registered HPG RTX PRO 6000")
    name = f"half-band-{args.seed}.private.json"
    if args.canary:
        cases = canary_cases(cases)
        name = f"half-band-canary-{args.seed}.safe.json"
    output = args.stage / name
    if output.exists() or output.is_symlink():
        raise ValueError("the half-band output already exists")
    same_value_cases = len(cases) if args.canary else 1

    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")), attention_type(WindowAttention),
            position_train=True)
        if (adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]
                or not exact_logits(projection, model.lm_head.weight[32:34])):
            raise ValueError("the replay loaded a different checkpoint or native A/B projection")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_context():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        records = score(cases, archived, fresh, infer, hook, raw_margins, exact_logits, native_context, "cuda",
                        same_value_cases=same_value_cases)

    result = {"study": STUDY, "phase": "canary" if args.canary else "full", "seed": args.seed,
              "job_id": os.environ.get("SLURM_JOB_ID"), "paired_components": len(cases), "worlds_per_case": WORLDS,
              "mirrors_per_world": MIRRORS, "layers": LAYERS, "band_arms": ARMS, "protocol_sha256": PROTOCOL_SHA256,
              "stock_logits_exact": True, "stock_margins_exact": True, "archived_global_margins_exact": True,
              "archived_parent_margins_exact": True, "all_reference_margins_verified_before_half_arms": True,
              "same_value_replay_exact": True, "all_head_flash_only": True, "held_worlds_accessed": False,
              "same_value_replay_components": same_value_cases, **pins}
    if args.canary:
        result |= {"outcomes_exported": False, "canary_widths": [case["width"] for case in cases]}
    else:
        result["records"] = records
    with TemporaryDirectory(prefix=".pending-half-band-", dir=args.stage) as temporary:
        staged = Path(temporary) / name
        write_json(staged, result)
        os.link(staged, output)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "layout-stage", "boundary-receipt", "protocol", "parent-protocol",
                 "development-receipt", "edge-development-receipt", "prior-all-layer-receipt", "held-confirmation",
                 "legacy-edge-reference", "parent-band-tape"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
