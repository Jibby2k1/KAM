"""Run the frozen eleven-arm WikiSQL Flash replay on the third blinded cohort."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import half_band as half
import held_band as parent


held = parent.held
STUDY = "kam-wikisql-held-half-confirmation-worker-v1"
PROTOCOL_SHA256 = "b544ee0dd5db0ff87fba6ddb0aef952dd6eaf94876e59ba9850cd07183abceef"
HALF_DEVELOPMENT_SHA256 = "672a59d6af94e4d9873ca368ac7fd8a59c7a7ed4844a7de78fa7520dc9bc88f5"
HELD_PARENT_CONFIRMATION_SHA256 = half.HELD_SHA256
PARENT_CODE = half.PARENT_CODE | {
    "held_band": "65b79c82f958ef78d67b9865b376d744b5bd188f06d17c8d5d1d16a15c41beb3",
    "half_band": "fffe5d7a49ad2b6d47db5a111e64dc4deb911ebf407659b1f25395bd62d505fd",
}
STOCK, SEEDS, LAYERS = parent.STOCK, parent.SEEDS, parent.LAYERS
PARENT_BAND, NOMINEE = (9, 16), (9, 12)
HALF_ARMS = (
    "9-12.cut_band",
    "9-12.rotated_band_cut",
    "9-12.retain_band",
    "9-12.rotated_band_add_back",
)
PHASES = {
    "stock": parent.PHASES["stock"],
    "all_layer": parent.PHASES["all_layer"],
    "parent_band": ("parent-band.private.json", parent.PHASES["band"][1]),
    "nominated_half": ("nominated-half.private.json", HALF_ARMS),
}


def replay(cases, clean, stock, infer, hook, margins, exact, device, *, same_value_cases):
    """Reuse the full parent replay before opening the half-only schedule."""
    reference = parent.replay(cases, clean, stock, infer, hook, margins, exact, device,
                              same_value_cases=same_value_cases)
    half_rows = []
    with hook.installed():
        for index, case in enumerate(cases):
            worlds = []
            for world_index in range(held.WORLDS):
                tokens, mask = held.mirror_batch(case, world_index, device)
                world = {"margins": {}, "audit": {}}
                for arm in HALF_ARMS:
                    _, raw, audit = half.read_arm(case, arm, tokens, mask, infer, hook, margins)
                    world["margins"][arm], world["audit"][arm] = raw, audit
                worlds.append(world)
            half_rows.append({"id": case["id"], "width": case["width"], "worlds": worlds})
            print(f"Replayed held half case {index + 1}/{len(cases)}", flush=True)
    return {"stock": reference["stock"], "all_layer": reference["all_layer"],
            "parent_band": reference["band"], "nominated_half": half_rows}


def output_path(stage, seed, canary):
    return stage / (f"held-half-canary-{seed}.safe.json" if canary else f"held-half-{seed}")


def seal_pages(stage, common, pages, write):
    """Release all four blinded pages atomically, linked by exact file digests."""
    target = output_path(stage, common["seed"], False)
    if target.exists() or target.is_symlink():
        raise ValueError("held half output already exists")
    if (set(pages) != set(PHASES) or common["paired_components"] != held.HELD_CASES
            or any(len(records) != held.HELD_CASES for records in pages.values())):
        raise ValueError("all four pages require the complete held roster")
    with TemporaryDirectory(prefix=".pending-held-half-", dir=stage) as temporary:
        scratch = Path(temporary)
        previous = None
        for phase, (filename, _) in PHASES.items():
            path = scratch / filename
            write(path, {"study": STUDY, "phase": phase, **common,
                         "prior_page_sha256": previous, "records": pages[phase]})
            previous = sha256(path.read_bytes()).hexdigest()
        scratch.rename(target)


def admit_authority(args):
    if args.protocol_sha256 != PROTOCOL_SHA256:
        raise ValueError("the held half prospect pin changed")
    held.pinned_bytes(args.protocol, PROTOCOL_SHA256)
    held.pinned_bytes(args.parent_prospect, parent.development.PROSPECT_SHA256)
    held.pinned_bytes(args.half_prospect, half.PROTOCOL_SHA256)
    source_checkpoint, tokenizer = parent.admit_development(args.development_receipt, args.seed)
    adapter = held.development_adapter(args.edge_development_receipt, args.seed)
    held.pinned_bytes(args.root / "model" / "tokenizer.json", tokenizer)

    dev = json.loads(held.pinned_bytes(args.half_development_receipt, HALF_DEVELOPMENT_SHA256))
    if (dev["study"] != "kam-wikisql-development-flash-half-band-owner-grade-v1"
            or dev["protocol_sha256"] != half.PROTOCOL_SHA256
            or dev["development_nomination_sha256"] != parent.DEVELOPMENT_SHA256
            or dev["held_confirmation_sha256"] != HELD_PARENT_CONFIRMATION_SHA256
            or dev["development_edge_receipt_sha256"] != held.DEVELOPMENT_SHA256
            or dev["tokenizer_sha256"] != tokenizer
            or dev["decision"] != "one_half_nominated" or dev["eligible_halves"] != ["9-12"]
            or dev["nominee"] != "9-12" or dev["parent_band"] != "9-16"
            or dev["halves"]["9-12"]["gate"]["passed"] is not True
            or dev["fidelity"]["held_worlds_used_in_selection"] is not False
            or tuple(dev["fixed_seeds"]) != SEEDS or dev["paired_families"] != held.HELD_CASES):
        raise ValueError("the frozen development receipt did not admit only blocks 9–12")

    prior = json.loads(held.pinned_bytes(args.held_parent_confirmation, HELD_PARENT_CONFIRMATION_SHA256))
    if (prior["study"] != "kam-wikisql-held-band-confirmation-owner-grade-v1"
            or prior["confirmation_protocol_sha256"] != parent.PROTOCOL_SHA256
            or prior["development_nomination_sha256"] != parent.DEVELOPMENT_SHA256
            or prior["decision"] != "held_band_pass" or prior["nominee"] != "9-16"
            or tuple(prior["fixed_seeds"]) != SEEDS or prior["paired_families"] != held.HELD_CASES):
        raise ValueError("the frozen prior held receipt did not confirm blocks 9–16")

    for name, digest in PARENT_CODE.items():
        held.pinned_bytes(Path(import_module(name).__file__), digest)
    if (half.HALVES["9-12"] != NOMINEE or parent.NOMINEE != PARENT_BAND
            or tuple(arm for _, arms in PHASES.values() for arm in arms) != half.REFERENCE_ARMS + HALF_ARMS
            or any(arm not in half.HALF_ARMS for arm in HALF_ARMS)):
        raise ValueError("the phase arms changed from the frozen native schedule")
    return adapter, source_checkpoint


def admit(args):
    from half_confirmation_source import MANIFEST, WORKER_GEOMETRY, WORKER_WIRE, load_worker
    from residual_patch import owner_directory

    owner_directory(args.stage)
    owner_directory(args.handoff)
    owner = args.handoff / "owner"
    if owner.exists() or owner.is_symlink():
        raise ValueError("the native held worker may receive only the blinded source substage")
    adapter, source_checkpoint = admit_authority(args)
    cases = load_worker(args.handoff, args.handoff_sha256, protocol_sha256=PROTOCOL_SHA256,
                        prefix_manifest_sha256=args.prefix_manifest_sha256)
    if len(cases) != held.HELD_CASES:
        raise ValueError("the native held half worker received a partial source roster")
    manifest = json.loads(held.pinned_bytes(args.handoff / MANIFEST, args.handoff_sha256))
    files = manifest["files_sha256"]
    return cases, {
        "source_capacity_sha256": manifest["source_qualification_sha256"],
        "prior_capacity_sha256": manifest["prior_capacity_sha256"],
        "prefix_manifest_sha256": manifest["prefix_manifest_sha256"], "handoff_sha256": args.handoff_sha256,
        "wire_sha256": files[WORKER_WIRE], "geometry_sha256": files[WORKER_GEOMETRY],
        "development_receipt_sha256": parent.DEVELOPMENT_SHA256,
        "half_development_receipt_sha256": HALF_DEVELOPMENT_SHA256,
        "held_parent_confirmation_sha256": HELD_PARENT_CONFIRMATION_SHA256,
        "protocol_sha256": PROTOCOL_SHA256, "adapter_sha256": adapter,
        "source_checkpoint_sha256": source_checkpoint,
    }


def run(args):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from eval_kam_pretrained import next_logits
    from kam_direct_route_supervision import RUNS, load_updated
    from kam_query_window_flash import WindowAttention
    from native_intervene import exact_logits, raw_margins
    from residual_patch import write_json

    os.umask(0o077)
    cases, pins = admit(args)
    array_index = SEEDS.index(args.seed)
    if os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, str(array_index)):
        raise ValueError("held half job array assignment and fit seed differ")
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise ValueError("held half requires its registered HPG RTX PRO 6000")
    target = output_path(args.stage, args.seed, args.canary)
    if target.exists() or target.is_symlink():
        raise ValueError("held half output already exists")
    if args.canary:
        cases = [min(cases, key=lambda row: row["width"]), max(cases, key=lambda row: row["width"])]
        if cases[0]["width"] == cases[1]["width"]:
            raise ValueError("native half canary requires two distinct sealed widths")
    verified_self = len(cases) if args.canary else 1
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            half.attention_type(WindowAttention), position_train=True)
        if adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]:
            raise ValueError("the held half reader differs from the frozen parent and endpoint checkpoints")
        if not exact_logits(projection, model.lm_head.weight[32:34]):
            raise ValueError("the held half reader changed the frozen native A/B projection rows")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_flash():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        clean, stock = held.clean_reference(cases, infer, raw_margins, native_flash, "cuda")
        pages = replay(cases, clean, stock, infer, hook, raw_margins, exact_logits, "cuda",
                       same_value_cases=verified_self)

    common = {"seed": args.seed, "array_index": array_index, "job_id": os.environ.get("SLURM_JOB_ID"),
              "paired_components": len(cases), **pins, "worlds_per_case": held.WORLDS, "mirrors_per_world": held.MIRRORS,
              "layers": LAYERS, "parent_band": PARENT_BAND, "nominee": NOMINEE, "stock_logits_exact": True,
              "stock_margins_exact": True, "same_value_replay_exact": True, "same_value_replay_components": verified_self}
    if args.canary:
        write_json(target, {"study": STUDY, "phase": "canary", **common, "outcomes_exported": False})
    else:
        seal_pages(args.stage, common, pages, write_json)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "handoff", "protocol", "parent-prospect", "half-prospect",
                 "development-receipt", "edge-development-receipt", "half-development-receipt",
                 "held-parent-confirmation"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("handoff-sha256", "prefix-manifest-sha256", "protocol-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
