"""Replay only the nominated WikiSQL Flash band on blind held source sheets."""

from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import band_flash as development
import held_flash as held


STUDY = "kam-wikisql-held-band-confirmation-worker-v1"
PROTOCOL_SHA256 = "8c669c52e9132d3966d2065a4ecddc861835b339d1bcadff83974b38a41247bb"
DEVELOPMENT_SHA256 = "41fd39c9610127383844bf697282f488dddb9868c52affc50ae792da9623eb4a"
BASE_CODE = {
    "held_flash": "975f254cc35bafd7dbe2e3db614f4e93bfb58de5ea5fa4143bb21de0b6e786fd",
    "band_flash": "a0a4b0bffe4e62f47946822c7cbc49955f6eb7de924348cc76e3372215a78f00",
}
NOMINEE = (9, 16)
STOCK = development.STOCK
PHASES = {
    "stock": ("stock.private.json", (STOCK,)),
    "all_layer": ("all-layer.private.json", ("all_layer_cut", "all_layer_rotated_removal")),
    "band": ("band.private.json", ("9-16.cut_band", "9-16.rotated_band_cut", "9-16.retain_band", "9-16.rotated_band_add_back")),
}
EDIT_PHASES = ("all_layer", "band")
SEEDS, LAYERS = held.SEEDS, held.LAYERS


def read_arm(case, arm, tokens, mask, infer, hook, margins):
    hook.set_run(case, arm)
    terminal = infer(tokens, mask).detach().to("cpu", copy=True)
    audits = development.check_schedule(hook, arm)
    result = margins(terminal)
    development.signed_margin_words(result)
    return terminal, result, audits


def replay(cases, clean, clean_stock, infer, hook, margins, exact, device, *, same_value_cases):
    """Verify the whole stock pass and disjoint same-value checks before edits."""
    if not 1 <= same_value_cases <= len(cases):
        raise ValueError("an exact same-value replay is required before outcome arms")
    pages = {phase: [] for phase in PHASES}
    with hook.installed():
        for index, (case, clean_worlds, stock) in enumerate(zip(cases, clean, clean_stock, strict=True)):
            if (case["id"] != stock["id"] or case["width"] != stock["width"]
                    or len(clean_worlds) != held.WORLDS or len(stock["worlds"]) != held.WORLDS):
                raise ValueError("independent stock changed the sealed case, width or world order")
            worlds = []
            for world_index, (unhooked, clean_margin) in enumerate(zip(clean_worlds, stock["worlds"], strict=True)):
                tokens, mask = held.mirror_batch(case, world_index, device)
                terminal, raw, audit = read_arm(case, STOCK, tokens, mask, infer, hook, margins)
                if not exact(terminal, unhooked) or development.signed_margin_words(raw) != development.signed_margin_words(clean_margin):
                    raise ValueError("hooked native stock changed independent terminal A/B words or margins")
                if index < same_value_cases:
                    same_value, same_margin, _ = read_arm(case, development.SELF, tokens, mask, infer, hook, margins)
                    if (not exact(same_value, unhooked)
                            or development.signed_margin_words(same_margin) != development.signed_margin_words(clean_margin)):
                        raise ValueError("native same-value replay changed independent terminal A/B words or margins")
                worlds.append({"margins": {STOCK: raw}, "audit": {STOCK: audit}})
            pages["stock"].append({"id": case["id"], "width": case["width"], "worlds": worlds})

        for index, case in enumerate(cases):
            outcome = {phase: {"id": case["id"], "width": case["width"], "worlds": []} for phase in EDIT_PHASES}
            for world_index in range(held.WORLDS):
                tokens, mask = held.mirror_batch(case, world_index, device)
                for phase, row in outcome.items():
                    world = {"margins": {}, "audit": {}}
                    for arm in PHASES[phase][1]:
                        _, world["margins"][arm], world["audit"][arm] = read_arm(case, arm, tokens, mask, infer, hook, margins)
                    row["worlds"].append(world)
            for phase, row in outcome.items():
                pages[phase].append(row)
            print(f"Replayed held band case {index + 1}/{len(cases)}", flush=True)
    return pages


def output_path(stage, seed, canary):
    return stage / (f"held-band-canary-{seed}.safe.json" if canary else f"held-band-{seed}")


def seal_pages(stage, common, pages, write):
    """Commit all three separate pages atomically after the seven arms finish."""
    target = output_path(stage, common["seed"], False)
    if target.exists() or target.is_symlink():
        raise ValueError("held band output already exists")
    if set(pages) != set(PHASES) or any(len(records) != held.HELD_CASES for records in pages.values()):
        raise ValueError("the complete held roster must appear in all three pages")
    with TemporaryDirectory(prefix=".pending-held-band-", dir=stage) as temporary:
        scratch = Path(temporary)
        previous = None
        for phase, (filename, _) in PHASES.items():
            path = scratch / filename
            write(path, {"study": STUDY, "phase": phase, **common, "prior_page_sha256": previous, "records": pages[phase]})
            previous = sha256(path.read_bytes()).hexdigest()
        scratch.rename(target)


def admit_development(path, seed):
    receipt = json.loads(held.pinned_bytes(path, DEVELOPMENT_SHA256))
    if (receipt["study"] != "kam-wikisql-development-flash-layer-band-owner-grade-v1"
            or receipt["decision"] != "one_band_nominated" or receipt["eligible_bands"] != ["9-16"]
            or receipt["nominee"] != "9-16" or receipt["bands"]["9-16"]["gate"]["passes"] is not True
            or tuple(receipt["fixed_seeds"]) != SEEDS or receipt["sources_paired"] != held.HELD_CASES
            or receipt["protocol_sha256"] != development.PROSPECT_SHA256
            or receipt["development_receipt_sha256"] != held.DEVELOPMENT_SHA256
            or receipt["public_held_gate_sha256"] != development.HELD_PUBLIC_SHA256
            or receipt["audit"]["held_worlds_used_in_selection"] is not False):
        raise ValueError("the frozen development result did not admit only blocks 9–16")
    source_checkpoint = receipt["worker_source_checkpoint_sha256_by_seed"][str(seed)]
    if not held.is_digest(source_checkpoint):
        raise ValueError("the development nominee must bind the exact endpoint parent")
    return source_checkpoint, receipt["tokenizer_sha256"]


def admit(args):
    from confirm_source import MANIFEST, WORKER_GEOMETRY, WORKER_WIRE, load_worker
    from residual_patch import owner_directory

    owner_directory(args.stage)
    owner = args.handoff / "owner"
    if owner.exists() or owner.is_symlink():
        raise ValueError("the native held worker may receive only the blinded source substage")
    if args.protocol_sha256 != PROTOCOL_SHA256:
        raise ValueError("the held confirmation prospect pin changed")
    held.pinned_bytes(args.protocol, PROTOCOL_SHA256)
    held.pinned_bytes(args.parent_prospect, development.PROSPECT_SHA256)
    parent, tokenizer = admit_development(args.development_receipt, args.seed)
    expected_adapter = held.development_adapter(args.edge_development_receipt, args.seed)
    held.pinned_bytes(args.root / "model" / "tokenizer.json", tokenizer)
    for name, digest in (development.PARENT_CODE | BASE_CODE).items():
        held.pinned_bytes(Path(import_module(name).__file__), digest)
    if (len(PHASES["band"][1]) != 4 or any(arm not in development.ARMS for _, arms in PHASES.values() for arm in arms)
            or any(development.ARMS[arm][1] != NOMINEE for arm in PHASES["band"][1])):
        raise ValueError("the worker arm list differs from the frozen band attention schedule")

    cases = load_worker(args.handoff, args.handoff_sha256, protocol_sha256=PROTOCOL_SHA256,
                        prefix_manifest_sha256=args.prefix_manifest_sha256)
    if len(cases) != held.HELD_CASES:
        raise ValueError("held native worker received a partial source roster")
    manifest = json.loads(held.pinned_bytes(args.handoff / MANIFEST, args.handoff_sha256))
    files = manifest["files_sha256"]
    pins = {"source_capacity_sha256": manifest["source_qualification_sha256"],
            "prior_capacity_sha256": manifest["prior_capacity_sha256"],
            "prefix_manifest_sha256": manifest["prefix_manifest_sha256"], "handoff_sha256": args.handoff_sha256,
            "wire_sha256": files[WORKER_WIRE], "geometry_sha256": files[WORKER_GEOMETRY],
            "development_receipt_sha256": DEVELOPMENT_SHA256, "protocol_sha256": PROTOCOL_SHA256,
            "adapter_sha256": expected_adapter, "source_checkpoint_sha256": parent}
    return cases, pins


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
        raise ValueError("held job array assignment and fit seed differ")
    if not torch.cuda.is_available() or "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise ValueError("held native Flash requires its registered HPG RTX PRO 6000")
    target = output_path(args.stage, args.seed, args.canary)
    if target.exists() or target.is_symlink():
        raise ValueError("held band output already exists")
    if args.canary:
        cases = [min(cases, key=lambda row: row["width"]), max(cases, key=lambda row: row["width"])]
        if cases[0]["width"] == cases[1]["width"]:
            raise ValueError("native canary requires two distinct sealed widths")
    verified_self = len(cases) if args.canary else 1
    with torch.inference_mode():
        _, identity, adapter, model, stack, projection, hook = load_updated(
            args.root, args.source, args.work, RUNS.index((args.seed, "endpoint")),
            development.attention_type(WindowAttention), position_train=True)
        if adapter != pins["adapter_sha256"] or identity["source_checkpoint_sha256"] != pins["source_checkpoint_sha256"]:
            raise ValueError("the loaded held reader differs from the frozen parent and endpoint checkpoints")
        if not exact_logits(projection, model.lm_head.weight[32:34]):
            raise ValueError("the model did not preserve the frozen native A/B projection rows")

        def infer(tokens, mask):
            return next_logits(model, stack, tokens, mask, projection=projection)[0]

        def native_flash():
            return sdpa_kernel(SDPBackend.FLASH_ATTENTION)

        clean, stock = held.clean_reference(cases, infer, raw_margins, native_flash, "cuda")
        pages = replay(cases, clean, stock, infer, hook, raw_margins, exact_logits, "cuda", same_value_cases=verified_self)

    common = {"seed": args.seed, "array_index": array_index, "job_id": os.environ.get("SLURM_JOB_ID"),
              "paired_components": len(cases), **pins, "worlds_per_case": held.WORLDS, "mirrors_per_world": held.MIRRORS,
              "layers": LAYERS, "nominee": NOMINEE, "stock_logits_exact": True, "stock_margins_exact": True,
              "same_value_replay_exact": True, "same_value_replay_components": verified_self}
    if args.canary:
        write_json(target, {"study": STUDY, "phase": "canary", **common, "outcomes_exported": False})
    else:
        seal_pages(args.stage, common, pages, write_json)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "source", "work", "stage", "handoff", "protocol", "parent-prospect", "development-receipt",
                 "edge-development-receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("handoff-sha256", "prefix-manifest-sha256", "protocol-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
